"""Topology-Aware DP x TP Zero-Cross-Plane Coordinator & Least-Loaded Request Router.

Supports both:
  - Asymmetric 1+3 nodes: DP=4 x TP=1 (W8A8), device_groups=[(0,), (1,), (2,), (3,)], 0 comm.
  - Symmetric  2+2 nodes: DP=2 x TP=2 (BF16 or W8A8), device_groups=[(0,1), (2,3)], where each
    DP replica runs an isolated pure-HCCS TP=2 HCCL group (ZERO cross-plane SYS/PHB RoCE traffic!).
"""

from __future__ import annotations

import os
import queue
import statistics
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from musmith_npu.dist_utils import DistContext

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
class RLRolloutWaveMetrics:
    num_prompts: int
    group_size: int
    total_trajectories: int
    wave_time_s: float
    total_input_tokens: int
    total_output_tokens: int
    effective_out_tok_s: float
    total_tok_s: float
    mean_out_len: float
    p50_out_len: float
    p90_out_len: float
    max_out_len: float
    pad_waste_pct: float
    cloned_slots: int
    compacted_slots: int
    buckets: List[int]
    # Max-replica (critical-path) phase breakdown in ms
    prefill_ms: float
    kv_clone_ms: float
    compact_ms: float
    main_wave_ms: float      # active_slots > 8  (Regime II CompactGroupedCube)
    main_wave_steps: int
    mid_decay_ms: float      # 5 <= active_slots <= 8 (Regime II CompactGroupedCube)
    mid_decay_steps: int
    straggler_tail_ms: float # 1 <= active_slots <= 4 (Regime I IndexedCubeGemv!)
    straggler_tail_steps: int
    straggler_share_pct: float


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
    tp_rank: int,
    tp_size: int,
    local_device_id: int,
    master_port: int,
    cfg_dict: Dict[str, Any],
    in_queue: Optional[mp.Queue],
    out_queue: mp.Queue,
    tp_pipes: Any,
) -> None:
    """Dedicated OS process for one (dp_replica, tp_rank) worker (strictly inside its HCCS plane!)."""
    # Strictly forbid cross-plane RoCE: each DP replica only uses pure intra-plane HCCS!
    os.environ.pop("HCCL_INTRA_ROCE_ENABLE", None)

    try:
        try:
            import torch_npu  # noqa: F401
            has_npu = hasattr(torch, "npu") and torch.npu.is_available()
        except Exception:
            has_npu = False

        if has_npu:
            torch.npu.set_device(local_device_id)
            device = torch.device(f"npu:{local_device_id}")
            dist_backend = "hccl"
        else:
            device = torch.device("cpu")
            dist_backend = "gloo"

        if tp_size > 1:
            os.environ["MASTER_ADDR"] = "127.0.0.1"
            os.environ["MASTER_PORT"] = str(master_port)
            # Isolate each DP replica's HCCL listening port range to prevent EI0019 port-60000 collision!
            hccl_base = int(os.environ.get("HCCL_IF_BASE_PORT", "60000"))
            os.environ["HCCL_IF_BASE_PORT"] = str(hccl_base + replica_id * 100)
            dist.init_process_group(backend=dist_backend, rank=tp_rank, world_size=tp_size)

        ctx = DistContext(
            rank=tp_rank,
            local_rank=local_device_id,
            world_size=tp_size,
            device=device,
            is_npu=has_npu,
        )

        worker = EnterpriseReplicaWorker.from_pretrained(
            model_dir=cfg_dict["model_dir"],
            replica_id=replica_id,
            device_id=local_device_id,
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
            ctx=ctx,
            sampling_mode=cfg_dict.get("sampling_mode", "greedy"),
            top_k_cand=cfg_dict.get("top_k_cand", 64),
        )
        if tp_size > 1:
            dist.barrier()

        if tp_rank > 0:
            # Follower rank inside TP>1 replica: execute deterministic lockstep commands from tp_rank=0
            worker.run_tp_follower_loop(tp_pipes)
            if dist.is_initialized():
                dist.destroy_process_group()
            return

        # Leader rank (tp_rank == 0): attach follower pipes & signal READY to coordinator
        if tp_size > 1 and tp_pipes:
            worker.tp_follower_pipes = list(tp_pipes)

        out_queue.put(
            (
                "READY",
                replica_id,
                {
                    "devices": cfg_dict["replica_devices"][replica_id],
                    "tp_size": tp_size,
                    "buckets": list(worker.buckets),
                    "max_slots": worker.max_slots,
                },
            )
        )
    except Exception as exc:
        import traceback

        out_queue.put(("ERROR", replica_id, f"[DP{replica_id}-TP{tp_rank}] {exc}\n{traceback.format_exc()}"))
        if dist.is_initialized():
            try:
                dist.destroy_process_group()
            except Exception:
                pass
        return

    assert in_queue is not None

    def _handle_msg(msg) -> bool:
        """Process one coordinator command; returns False on SHUTDOWN."""
        tag = msg[0]
        if tag == "SHUTDOWN":
            if worker.tp_follower_pipes:
                worker._broadcast_tp_cmd(("SHUTDOWN",))
            return False
        elif tag == "RESET":
            worker.reset_state()
            worker.stats_decode_steps = 0
            worker.stats_overflow_steps = 0
            worker.stats_prefill_chunks = 0
            worker.stats_total_padded_slots = 0
            worker.stats_total_active_slots = 0
            out_queue.put(("RESET_ACK", replica_id, None))
        elif tag == "STATS":
            out_queue.put(
                (
                    "STATS_ACK",
                    replica_id,
                    {
                        "decode_steps": worker.stats_decode_steps,
                        "overflow_steps": worker.stats_overflow_steps,
                        "prefill_chunks": worker.stats_prefill_chunks,
                        "active_slots": worker.stats_total_active_slots,
                        "padded_slots": worker.stats_total_padded_slots,
                        "prefill_ms": worker.stats_prefill_ms,
                        "kv_clone_ms": worker.stats_kv_clone_ms,
                        "compact_ms": worker.stats_compact_ms,
                        "decode_ms": worker.stats_decode_ms,
                        "cloned_slots": worker.stats_cloned_slots,
                        "compacted_slots": worker.stats_compacted_slots,
                        "rl_step_trace": list(worker.rl_step_trace),
                        "buckets": list(worker.buckets),
                    },
                )
            )
        elif tag == "REQ":
            worker.add_request(msg[1])
        elif tag == "ROLLOUT_GROUP":
            worker.add_rollout_group(msg[1])
        elif tag == "REFIT_BENCH":
            res_refit = worker.benchmark_inplace_weight_refit(verify_zero_recapture=bool(msg[1]))
            out_queue.put(("REFIT_ACK", replica_id, res_refit))
        return True

    try:
        while True:
            try:
                if worker.has_pending_work():
                    while True:
                        msg = in_queue.get_nowait()
                        if not _handle_msg(msg):
                            return
                else:
                    msg = in_queue.get(timeout=0.05)
                    if not _handle_msg(msg):
                        return
                    while True:
                        try:
                            m2 = in_queue.get_nowait()
                        except queue.Empty:
                            break
                        if not _handle_msg(m2):
                            return
            except queue.Empty:
                pass

            if worker.has_pending_work():
                finished = worker.step()
                for res in finished:
                    out_queue.put(("RESULT", replica_id, res))
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class DP4Coordinator:
    """Multi-NPU Topology-Aware DP x TP Coordinator with Least-Loaded Request Routing.

    Backward compatible with `device_ids=(0,1,2,3)` (DP=4 x TP=1) and seamlessly supports
    `tp_size=2` / `device_groups=[(0,1), (2,3)]` (DP=2 x TP=2 pure intra-plane HCCS!).
    """

    def __init__(
        self,
        model_dir: str,
        device_ids: Sequence[int] = (0, 1, 2, 3),
        tp_size: int = 1,
        device_groups: Optional[Sequence[Sequence[int]]] = None,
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
        sampling_mode: str = "greedy",
        top_k_cand: int = 64,
    ) -> None:
        if device_groups is not None:
            self.device_groups = [list(g) for g in device_groups]
            self.tp_size = len(self.device_groups[0])
            assert all(len(g) == self.tp_size for g in self.device_groups)
        else:
            dev_list = list(device_ids)
            assert len(dev_list) % tp_size == 0, f"{len(dev_list)} devices not divisible by tp_size={tp_size}"
            self.tp_size = int(tp_size)
            self.device_groups = [
                dev_list[i : i + self.tp_size] for i in range(0, len(dev_list), self.tp_size)
            ]

        self.device_ids = [d for g in self.device_groups for d in g]
        if len(set(self.device_ids)) != len(self.device_ids):
            raise ValueError(f"Duplicate device IDs detected across device_groups={self.device_groups}")
        self.num_replicas = len(self.device_groups)
        self.verbose = verbose

        self._mp_ctx = mp.get_context("spawn")
        self._in_queues: List[mp.Queue] = [self._mp_ctx.Queue() for _ in range(self.num_replicas)]
        self._out_queue: mp.Queue = self._mp_ctx.Queue()
        self._procs: List[mp.Process] = []
        self.buckets: List[int] = []

        cfg_dict = {
            "model_dir": str(model_dir),
            "quant": quant,
            "replica_devices": self.device_groups,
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
            "sampling_mode": sampling_mode,
            "top_k_cand": top_k_cand,
        }

        t0 = time.perf_counter()
        if verbose:
            print(
                f"[DP{self.num_replicas}xTP{self.tp_size}] Launching {self.num_replicas} zero-RoCE "
                f"TP={self.tp_size} {quant.upper()} replicas on device groups {self.device_groups}...",
                flush=True,
            )

        orig_vis = os.environ.get("ASCEND_RT_VISIBLE_DEVICES")
        base_port = 29600 + (os.getpid() % 1000)

        try:
            for r_id, dev_grp in enumerate(self.device_groups):
                # Isolate each TP>1 replica to ONLY its intra-plane HCCS devices via ASCEND_RT_VISIBLE_DEVICES
                # so HCCL sees clean logical npu:0..tp_size-1 matching battle-tested 2-card TP=2!
                if self.tp_size > 1:
                    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(d) for d in dev_grp)
                    leader_pipes = []
                    follower_pipes = []
                    for _ in range(1, self.tp_size):
                        parent_conn, child_conn = self._mp_ctx.Pipe(duplex=False)
                        # Pipe(duplex=False) returns (recv_conn, send_conn)!
                        follower_pipes.append(parent_conn)
                        leader_pipes.append(child_conn)

                    for tp_r in range(self.tp_size):
                        p = self._mp_ctx.Process(
                            target=_worker_process_main,
                            args=(
                                r_id,
                                tp_r,
                                self.tp_size,
                                tp_r,  # local device 0..tp_size-1 inside visible group
                                base_port + r_id,
                                cfg_dict,
                                self._in_queues[r_id] if tp_r == 0 else None,
                                self._out_queue,
                                leader_pipes if tp_r == 0 else follower_pipes[tp_r - 1],
                            ),
                        )
                        p.start()
                        self._procs.append(p)
                else:
                    if orig_vis is None:
                        os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
                    else:
                        os.environ["ASCEND_RT_VISIBLE_DEVICES"] = orig_vis
                    p = self._mp_ctx.Process(
                        target=_worker_process_main,
                        args=(
                            r_id,
                            0,
                            1,
                            dev_grp[0],
                            base_port + r_id,
                            cfg_dict,
                            self._in_queues[r_id],
                            self._out_queue,
                            None,
                        ),
                    )
                    p.start()
                    self._procs.append(p)
        finally:
            if orig_vis is None:
                os.environ.pop("ASCEND_RT_VISIBLE_DEVICES", None)
            else:
                os.environ["ASCEND_RT_VISIBLE_DEVICES"] = orig_vis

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
                        f"[DP{r_id}] Ready on NPUs {payload['devices']} (TP={payload['tp_size']}, "
                        f"slots={payload['max_slots']}, buckets={payload['buckets']})",
                        flush=True,
                    )

        if verbose:
            print(
                f"[DP{self.num_replicas}xTP{self.tp_size}] All {self.num_replicas} replicas ready in "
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
        total_overflow_steps = 0
        total_chunks = 0
        per_replica: Dict[int, Dict[str, Any]] = {}
        while acks < self.num_replicas:
            tag, r_id, payload = self._out_queue.get()
            if tag == "STATS_ACK":
                acks += 1
                per_replica[r_id] = payload
                total_active += payload["active_slots"]
                total_padded += payload["padded_slots"]
                total_decode_steps += payload["decode_steps"]
                total_overflow_steps += payload.get("overflow_steps", 0)
                total_chunks += payload["prefill_chunks"]
        pad_pct = 100.0 * total_padded / max(total_active + total_padded, 1)
        return {
            "decode_steps": total_decode_steps,
            "overflow_steps": total_overflow_steps,
            "prefill_chunks": total_chunks,
            "active_slots": total_active,
            "padded_slots": total_padded,
            "pad_waste_pct": pad_pct,
            "per_replica": per_replica,
        }

    def benchmark_inplace_weight_refit(self, verify_zero_recapture: bool = True) -> Dict[str, Any]:
        """Measure parallel In-Place 48-Layer Weight Refit across all DP replicas (0 ACLGraph recaptures!)."""
        for q in self._in_queues:
            q.put(("REFIT_BENCH", verify_zero_recapture))
        acks = 0
        per_r: Dict[int, Dict[str, Any]] = {}
        while acks < self.num_replicas:
            tag, r_id, payload = self._out_queue.get()
            if tag == "REFIT_ACK":
                acks += 1
                per_r[r_id] = payload
        max_refit_ms = max(v["refit_ms"] for v in per_r.values())
        avg_bw = statistics.fmean(v["effective_bw_gb_s"] for v in per_r.values())
        all_verified = all(bool(v["zero_graph_recapture_verified"]) for v in per_r.values())
        return {
            "max_refit_ms": max_refit_ms,
            "avg_bw_gb_s": avg_bw,
            "total_weight_gb_per_rank": per_r[0]["total_weight_gb"],
            "zero_graph_recapture_verified": all_verified,
            "per_replica": per_r,
        }

    def run_rl_rollout_wave(
        self,
        prompt_ids_list: Sequence[List[int]],
        group_size: int = 8,
        max_new_tokens_per_traj: Optional[Sequence[int]] = None,
        default_max_new_tokens: int = 1024,
        temperature: float = 0.7,
        top_p: float = 0.95,
        top_k: int = 20,
        ignore_eos: bool = False,
        use_shared_prefix: bool = True,
        base_seed: int = 202600,
        routing_policy: str = "lpt",
    ) -> tuple[RLRolloutWaveMetrics, List[RequestResult]]:
        """Execute ONE synchronous GRPO/PPO RL Rollout Wave (M prompts x G trajectories) across all DP replicas.

        Features:
          - Shared-Prefix Prefill + O(1) KV Slot Cloning across each prompt's G trajectories (optional ablation toggle).
          - LPT (Longest Processing Time) group bin-packing (`routing_policy='lpt'`) using ONLY known
            pre-execution group cost (`prompt_len` + known `max_new_tokens` cap, zero future-length cheating!)
            while keeping each group co-located for Shared-Prefix KV Clone; supports `'round_robin'` for A/B.
          - Returns exact critical-path phase breakdown (Prefill / KV Clone / Main Wave / Mid Decay / Straggler Tail).
        """
        self.reset_all()
        num_prompts = len(prompt_ids_list)
        total_trajs = num_prompts * group_size
        if max_new_tokens_per_traj is not None:
            assert len(max_new_tokens_per_traj) == total_trajs

        t_start = time.perf_counter()
        # Build all groups first so LPT can sort by known pre-execution group cost without future info!
        groups_to_place: List[tuple[int, float, List[EnterpriseRequest]]] = []
        req_id = 0
        for g_idx, p_ids in enumerate(prompt_ids_list):
            grp_reqs: List[EnterpriseRequest] = []
            max_cap = 0
            for _k in range(group_size):
                max_tok = (
                    int(max_new_tokens_per_traj[req_id])
                    if max_new_tokens_per_traj is not None
                    else int(default_max_new_tokens)
                )
                max_cap = max(max_cap, max_tok)
                grp_reqs.append(
                    EnterpriseRequest(
                        req_id=req_id,
                        prompt_ids=list(p_ids),
                        max_new_tokens=max_tok,
                        ignore_eos=ignore_eos,
                        submit_time=t_start,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        seed=base_seed + req_id * 131 + 17,
                        group_id=g_idx,
                    )
                )
                req_id += 1
            # Known pre-execution work estimate: prompt tokens (prefill) + group_size * known cap (decode)
            est_cost = float(len(p_ids)) + 0.25 * float(group_size * max_cap)
            groups_to_place.append((g_idx, est_cost, grp_reqs))

        if routing_policy == "lpt":
            replica_load = [0.0] * self.num_replicas
            order = sorted(groups_to_place, key=lambda x: (-x[1], x[0]))
            assignments: List[tuple[int, List[EnterpriseRequest]]] = []
            for _g_idx, est_cost, grp_reqs in order:
                target_r = min(range(self.num_replicas), key=lambda r: (replica_load[r], r))
                replica_load[target_r] += est_cost
                assignments.append((target_r, grp_reqs))
        else:
            assignments = [(g_idx % self.num_replicas, grp_reqs) for g_idx, _c, grp_reqs in groups_to_place]

        for target_r, grp_reqs in assignments:
            if use_shared_prefix and group_size > 1:
                self._in_queues[target_r].put(("ROLLOUT_GROUP", grp_reqs))
            else:
                for req in grp_reqs:
                    self._in_queues[target_r].put(("REQ", req))

        completed: List[RequestResult] = []
        while len(completed) < total_trajs:
            tag, _, payload = self._out_queue.get()
            if tag == "RESULT":
                completed.append(payload)

        wave_time_s = time.perf_counter() - t_start
        stats = self.collect_stats()
        completed.sort(key=lambda r: r.req_id)

        total_in = sum(r.prompt_len for r in completed)
        total_out = sum(r.output_len for r in completed)
        out_lens = [float(r.output_len) for r in completed]

        # Find critical-path (slowest) replica for accurate wall-clock stage breakdown
        per_r = stats["per_replica"]
        crit_r = max(
            per_r.values(),
            key=lambda d: d.get("prefill_ms", 0.0) + d.get("kv_clone_ms", 0.0) + d.get("decode_ms", 0.0),
        )
        main_ms = mid_ms = tail_ms = 0.0
        main_steps = mid_steps = tail_steps = 0
        for act_cnt, _b_run, s_ms in crit_r.get("rl_step_trace", []):
            if act_cnt > 8:
                main_ms += s_ms
                main_steps += 1
            elif act_cnt >= 5:
                mid_ms += s_ms
                mid_steps += 1
            else:
                tail_ms += s_ms
                tail_steps += 1

        crit_total_ms = max(
            crit_r.get("prefill_ms", 0.0) + crit_r.get("kv_clone_ms", 0.0) + main_ms + mid_ms + tail_ms,
            1e-6,
        )
        total_cloned = sum(int(d.get("cloned_slots", 0)) for d in per_r.values())
        total_compacted = sum(int(d.get("compacted_slots", 0)) for d in per_r.values())

        metrics = RLRolloutWaveMetrics(
            num_prompts=num_prompts,
            group_size=group_size,
            total_trajectories=total_trajs,
            wave_time_s=wave_time_s,
            total_input_tokens=total_in,
            total_output_tokens=total_out,
            effective_out_tok_s=total_out / max(wave_time_s, 1e-9),
            total_tok_s=(total_in + total_out) / max(wave_time_s, 1e-9),
            mean_out_len=statistics.fmean(out_lens) if out_lens else 0.0,
            p50_out_len=_percentile(out_lens, 50.0),
            p90_out_len=_percentile(out_lens, 90.0),
            max_out_len=max(out_lens) if out_lens else 0.0,
            pad_waste_pct=stats["pad_waste_pct"],
            cloned_slots=total_cloned,
            compacted_slots=total_compacted,
            buckets=list(self.buckets),
            prefill_ms=float(crit_r.get("prefill_ms", 0.0)),
            kv_clone_ms=float(crit_r.get("kv_clone_ms", 0.0)),
            compact_ms=float(crit_r.get("compact_ms", 0.0)),
            main_wave_ms=main_ms,
            main_wave_steps=main_steps,
            mid_decay_ms=mid_ms,
            mid_decay_steps=mid_steps,
            straggler_tail_ms=tail_ms,
            straggler_tail_steps=tail_steps,
            straggler_share_pct=100.0 * tail_ms / crit_total_ms,
        )
        return metrics, completed

    def run_closed_loop_benchmark(
        self,
        prompts: Sequence[List[int]],
        max_new_tokens: int,
        max_concurrency: int,
        ignore_eos: bool = True,
        routing_policy: str = "load_aware",
    ) -> tuple[ServingBenchmarkMetrics, List[RequestResult]]:
        """Closed-loop benchmark matching `vllm bench serve --max-concurrency C` apples-to-apples!

        Supports `routing_policy='load_aware'` (balances known remaining prompt tokens + active decode
        slots without peeking at future output length) vs `'in_flight'` (simple request-count baseline).
        """
        self.reset_all()
        num_prompts = len(prompts)
        in_flight_per_replica = [0] * self.num_replicas
        in_flight_prompt_toks = [0] * self.num_replicas
        req_prompt_len_map: Dict[int, int] = {}
        rr_cursor = 0

        next_req_idx = 0
        completed: List[RequestResult] = []

        def submit_one(now: float) -> None:
            nonlocal next_req_idx, rr_cursor
            if routing_policy == "load_aware":
                best_r = min(
                    range(self.num_replicas),
                    key=lambda r: (
                        in_flight_prompt_toks[r] + 256 * in_flight_per_replica[r],
                        in_flight_per_replica[r],
                        (r - rr_cursor) % self.num_replicas,
                    ),
                )
            else:
                best_r = min(
                    range(self.num_replicas),
                    key=lambda r: (in_flight_per_replica[r], (r - rr_cursor) % self.num_replicas),
                )
            rr_cursor = (best_r + 1) % self.num_replicas
            p_len = len(prompts[next_req_idx])
            req = EnterpriseRequest(
                req_id=next_req_idx,
                prompt_ids=list(prompts[next_req_idx]),
                max_new_tokens=max_new_tokens,
                ignore_eos=ignore_eos,
                submit_time=now,
            )
            in_flight_per_replica[best_r] += 1
            in_flight_prompt_toks[best_r] += p_len
            req_prompt_len_map[next_req_idx] = p_len
            self._in_queues[best_r].put(("REQ", req))
            next_req_idx += 1

        t_start = time.perf_counter()
        initial = min(max_concurrency, num_prompts)
        for _ in range(initial):
            submit_one(t_start)

        while len(completed) < num_prompts:
            tag, r_id, payload = self._out_queue.get()
            if tag == "RESULT":
                res: RequestResult = payload
                completed.append(res)
                in_flight_per_replica[r_id] -= 1
                in_flight_prompt_toks[r_id] = max(0, in_flight_prompt_toks[r_id] - req_prompt_len_map.pop(res.req_id, 0))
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
            p.join(timeout=15.0)
            if p.is_alive():
                p.terminate()
        self._procs.clear()
