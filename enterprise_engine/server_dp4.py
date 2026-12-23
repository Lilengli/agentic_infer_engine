"""Topology-Aware DP=4 Zero-Communication Coordinator & Least-Loaded Request Router.

Spawns N independent TP=1 Hybrid-W8A8 EnterpriseReplicaWorker processes (default 4 on NPU 0,1,2,3),
completely eliminating cross-plane RoCE / SYS communication tax (e.g. NPU6 island on asymmetric nodes)
while providing true Continuous Batching + Chunked Prefill + DP-Optimal ACLGraph Bucketing per replica.
"""

from __future__ import annotations

import os
import queue
import statistics
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch.multiprocessing as mp

from .worker import EnterpriseReplicaWorker, EnterpriseRequest, RequestResult


def _percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    idx = (len(s) - 1) * (p / 100.0)
    lo = int(idx)
    hi = min(lo + 1, len(s) - 1)
    frac = idx - lo
    return s[lo] * (1.0 - frac) + s[hi] * frac


@dataclass
class ServingBenchmarkMetrics:
    concurrency: int
    num_prompts: int
    duration_s: float
    total_input_tokens: int
    total_output_tokens: int
    req_throughput: float
    output_tok_per_s: float
    total_tok_per_s: float
    mean_ttft_ms: float
    median_ttft_ms: float
    p99_ttft_ms: float
    mean_tpot_ms: float
    median_tpot_ms: float
    p99_tpot_ms: float
    mean_itl_ms: float
    median_itl_ms: float
    p99_itl_ms: float
    pad_waste_pct: float
    buckets: List[int]


def _worker_process_main(
    replica_id: int,
    device_id: int,
    cfg_dict: Dict[str, Any],
    in_queue: mp.Queue,
    out_queue: mp.Queue,
) -> None:
    """Dedicated OS process for one TP=1 W8A8 replica (zero HCCL, zero GIL contention)."""
    # Guarantee no unintended HCCL/RoCE initialization
    os.environ.pop("HCCL_INTRA_ROCE_ENABLE", None)

    try:
        worker = EnterpriseReplicaWorker.from_pretrained(
            model_dir=cfg_dict["model_dir"],
            replica_id=replica_id,
            device_id=device_id,
            quant=cfg_dict.get("quant", "w8a8"),
            max_slots=cfg_dict.get("max_slots", 48),
            max_graph_batch=cfg_dict.get("max_graph_batch", 32),
            max_seq_len=cfg_dict.get("max_seq_len", 1536),
            chunk_size=cfg_dict.get("chunk_size", 1024),
            prefill_token_budget=cfg_dict.get("prefill_token_budget", 2048),
            buckets=cfg_dict.get("buckets", None),
            max_buckets=cfg_dict.get("max_buckets", 7),
            bucket_anchors=cfg_dict.get("bucket_anchors", (1, 4, 8)),
            target_mean_local_b=cfg_dict.get("target_mean_local_b", 16.0),
            moe_crossover_t=cfg_dict.get("moe_crossover_t", 16),
            use_aclgraph=cfg_dict.get("use_aclgraph", True),
            manifest_path=cfg_dict.get("manifest_path", None),
            verbose=cfg_dict.get("verbose", True),
        )
        out_queue.put(
            (
                "READY",
                replica_id,
                {
                    "device_id": device_id,
                    "buckets": list(worker.buckets),
                    "max_slots": worker.max_slots,
                },
            )
        )
    except Exception as exc:
        import traceback

        out_queue.put(("ERROR", replica_id, f"{exc}\n{traceback.format_exc()}"))
        return

    while True:
        # Drain all immediately available commands/requests without blocking if work is active
        try:
            if worker.has_pending_work():
                while True:
                    msg = in_queue.get_nowait()
                    if msg[0] == "SHUTDOWN":
                        return
                    elif msg[0] == "RESET":
                        worker.reset_state()
                        worker.stats_decode_steps = 0
                        worker.stats_prefill_chunks = 0
                        worker.stats_total_padded_slots = 0
                        worker.stats_total_active_slots = 0
                        out_queue.put(("RESET_ACK", replica_id, None))
                    elif msg[0] == "STATS":
                        out_queue.put(
                            (
                                "STATS_ACK",
                                replica_id,
                                {
                                    "decode_steps": worker.stats_decode_steps,
                                    "prefill_chunks": worker.stats_prefill_chunks,
                                    "active_slots": worker.stats_total_active_slots,
                                    "padded_slots": worker.stats_total_padded_slots,
                                    "buckets": list(worker.buckets),
                                },
                            )
                        )
                    elif msg[0] == "REQ":
                        worker.add_request(msg[1])
            else:
                msg = in_queue.get(timeout=0.05)
                if msg[0] == "SHUTDOWN":
                    return
                elif msg[0] == "RESET":
                    worker.reset_state()
                    worker.stats_decode_steps = 0
                    worker.stats_prefill_chunks = 0
                    worker.stats_total_padded_slots = 0
                    worker.stats_total_active_slots = 0
                    out_queue.put(("RESET_ACK", replica_id, None))
                elif msg[0] == "STATS":
                    out_queue.put(
                        (
                            "STATS_ACK",
                            replica_id,
                            {
                                "decode_steps": worker.stats_decode_steps,
                                "prefill_chunks": worker.stats_prefill_chunks,
                                "active_slots": worker.stats_total_active_slots,
                                "padded_slots": worker.stats_total_padded_slots,
                                "buckets": list(worker.buckets),
                            },
                        )
                    )
                elif msg[0] == "REQ":
                    worker.add_request(msg[1])
                    # Drain any additional burst requests queued simultaneously
                    while True:
                        try:
                            m2 = in_queue.get_nowait()
                        except queue.Empty:
                            break
                        if m2[0] == "REQ":
                            worker.add_request(m2[1])
                        elif m2[0] == "SHUTDOWN":
                            return
        except queue.Empty:
            pass

        if worker.has_pending_work():
            finished = worker.step()
            for res in finished:
                out_queue.put(("RESULT", replica_id, res))


class DP4Coordinator:
    """Multi-NPU Data-Parallel Coordinator with Least-Loaded Request Routing."""

    def __init__(
        self,
        model_dir: str,
        device_ids: Sequence[int] = (0, 1, 2, 3),
        quant: str = "w8a8",
        max_slots_per_replica: int = 48,
        max_graph_batch: int = 32,
        max_seq_len: int = 1536,
        chunk_size: int = 1024,
        prefill_token_budget: int = 2048,
        buckets: Optional[Sequence[int]] = None,
        max_buckets: int = 7,
        bucket_anchors: Sequence[int] = (1, 4, 8),
        target_mean_local_b: float = 16.0,
        moe_crossover_t: int = 16,
        use_aclgraph: bool = True,
        manifest_path: Optional[str] = None,
        verbose: bool = True,
    ) -> None:
        self.device_ids = list(device_ids)
        self.num_replicas = len(self.device_ids)
        self.verbose = verbose

        self._mp_ctx = mp.get_context("spawn")
        self._in_queues: List[mp.Queue] = [self._mp_ctx.Queue() for _ in range(self.num_replicas)]
        self._out_queue: mp.Queue = self._mp_ctx.Queue()
        self._procs: List[mp.Process] = []
        self.buckets: List[int] = []

        cfg_dict = {
            "model_dir": str(model_dir),
            "quant": quant,
            "max_slots": max_slots_per_replica,
            "max_graph_batch": max_graph_batch,
            "max_seq_len": max_seq_len,
            "chunk_size": chunk_size,
            "prefill_token_budget": prefill_token_budget,
            "buckets": list(buckets) if buckets is not None else None,
            "max_buckets": max_buckets,
            "bucket_anchors": tuple(bucket_anchors),
            "target_mean_local_b": target_mean_local_b,
            "moe_crossover_t": moe_crossover_t,
            "use_aclgraph": use_aclgraph,
            "manifest_path": manifest_path,
            "verbose": verbose,
        }

        t0 = time.perf_counter()
        if verbose:
            print(
                f"[DP{self.num_replicas}] Launching {self.num_replicas} zero-RoCE TP=1 {quant.upper()} "
                f"replicas on devices {self.device_ids}...",
                flush=True,
            )

        for r_id, dev_id in enumerate(self.device_ids):
            p = self._mp_ctx.Process(
                target=_worker_process_main,
                args=(r_id, dev_id, cfg_dict, self._in_queues[r_id], self._out_queue),
            )
            p.start()
            self._procs.append(p)

        ready_count = 0
        while ready_count < self.num_replicas:
            tag, r_id, payload = self._out_queue.get()
            if tag == "ERROR":
                self.shutdown()
                raise RuntimeError(f"Replica DP{r_id} failed to initialize:\n{payload}")
            if tag == "READY":
                ready_count += 1
                if not self.buckets:
                    self.buckets = payload["buckets"]
                if verbose:
                    print(
                        f"[DP{r_id}] Ready on NPU:{payload['device_id']} "
                        f"(slots={payload['max_slots']}, buckets={payload['buckets']})",
                        flush=True,
                    )

        if verbose:
            print(
                f"[DP{self.num_replicas}] All {self.num_replicas} replicas ready in "
                f"{time.perf_counter() - t0:.1f}s! Total KV slot capacity = "
                f"{self.num_replicas * max_slots_per_replica}",
                flush=True,
            )

    def reset_all(self) -> None:
        for q in self._in_queues:
            q.put(("RESET", None))
        acks = 0
        while acks < self.num_replicas:
            tag, _, _ = self._out_queue.get()
            if tag == "RESET_ACK":
                acks += 1

    def collect_stats(self) -> Dict[str, Any]:
        for q in self._in_queues:
            q.put(("STATS", None))
        acks = 0
        total_active = 0
        total_padded = 0
        total_decode_steps = 0
        total_chunks = 0
        while acks < self.num_replicas:
            tag, _, payload = self._out_queue.get()
            if tag == "STATS_ACK":
                acks += 1
                total_active += payload["active_slots"]
                total_padded += payload["padded_slots"]
                total_decode_steps += payload["decode_steps"]
                total_chunks += payload["prefill_chunks"]
        pad_pct = (
            100.0 * total_padded / max(total_active + total_padded, 1)
        )
        return {
            "decode_steps": total_decode_steps,
            "prefill_chunks": total_chunks,
            "active_slots": total_active,
            "padded_slots": total_padded,
            "pad_waste_pct": pad_pct,
        }

    def run_closed_loop_benchmark(
        self,
        prompts: Sequence[List[int]],
        max_new_tokens: int,
        max_concurrency: int,
        ignore_eos: bool = True,
    ) -> tuple[ServingBenchmarkMetrics, List[RequestResult]]:
        """Closed-loop benchmark matching `vllm bench serve --max-concurrency C` apples-to-apples!

        Maintains exactly `max_concurrency` in-flight requests across all DP replicas using
        Least-Loaded Request Routing until all `len(prompts)` requests complete.
        """
        self.reset_all()
        num_prompts = len(prompts)
        in_flight_per_replica = [0] * self.num_replicas
        rr_cursor = 0

        next_req_idx = 0
        completed: List[RequestResult] = []

        def submit_one(now: float) -> None:
            nonlocal next_req_idx, rr_cursor
            # Least-Loaded routing with round-robin tie-breaker
            best_r = min(
                range(self.num_replicas),
                key=lambda r: (in_flight_per_replica[r], (r - rr_cursor) % self.num_replicas),
            )
            rr_cursor = (best_r + 1) % self.num_replicas
            req = EnterpriseRequest(
                req_id=next_req_idx,
                prompt_ids=list(prompts[next_req_idx]),
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                submit_time=now,
            )
            in_flight_per_replica[best_r] += 1
            self._in_queues[best_r].put(("REQ", req))
            next_req_idx += 1

        t_start = time.perf_counter()
        # Launch initial burst up to max_concurrency
        initial = min(max_concurrency, num_prompts)
        for _ in range(initial):
            submit_one(t_start)

        while len(completed) < num_prompts:
            tag, r_id, payload = self._out_queue.get()
            if tag == "RESULT":
                res: RequestResult = payload
                completed.append(res)
                in_flight_per_replica[r_id] -= 1
                if next_req_idx < num_prompts:
                    submit_one(time.perf_counter())

        duration_s = time.perf_counter() - t_start
        stats = self.collect_stats()

        completed.sort(key=lambda r: r.req_id)
        total_in = sum(r.prompt_len for r in completed)
        total_out = sum(r.output_len for r in completed)
        ttfts = [r.ttft_ms for r in completed]
        tpots = [r.tpot_ms for r in completed if r.output_len > 1]
        all_itls = [x for r in completed for x in r.itl_ms]

        metrics = ServingBenchmarkMetrics(
            concurrency=max_concurrency,
            num_prompts=num_prompts,
            duration_s=duration_s,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            req_throughput=num_prompts / max(duration_s, 1e-9),
            output_tok_per_s=total_out / max(duration_s, 1e-9),
            total_tok_per_s=(total_in + total_out) / max(duration_s, 1e-9),
            mean_ttft_ms=statistics.fmean(ttfts) if ttfts else 0.0,
            median_ttft_ms=statistics.median(ttfts) if ttfts else 0.0,
            p99_ttft_ms=_percentile(ttfts, 99.0),
            mean_tpot_ms=statistics.fmean(tpots) if tpots else 0.0,
            median_tpot_ms=statistics.median(tpots) if tpots else 0.0,
            p99_tpot_ms=_percentile(tpots, 99.0),
            mean_itl_ms=statistics.fmean(all_itls) if all_itls else 0.0,
            median_itl_ms=statistics.median(all_itls) if all_itls else 0.0,
            p99_itl_ms=_percentile(all_itls, 99.0),
            pad_waste_pct=stats["pad_waste_pct"],
            buckets=list(self.buckets),
        )
        return metrics, completed

    def shutdown(self) -> None:
        for q in self._in_queues:
            try:
                q.put(("SHUTDOWN", None))
            except Exception:
                pass
        for p in self._procs:
            p.join(timeout=10.0)
            if p.is_alive():
                p.terminate()
        self._procs.clear()
