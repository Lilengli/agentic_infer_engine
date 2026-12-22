"""µSmith-style Minimal Specialized Serving Engine for Scenario 1 (B=1..4) on 4× Ascend 910B2C."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .config import Qwen3MoEConfig
from .dist_utils import DistContext, barrier, synchronize
from .kernels import load_custom_kernels
from .kv_cache import StaticKVCache
from .model import Qwen3MoEModel
from .weights import load_qwen3_moe_weights


@dataclass
class EngineConfig:
    model_dir: str
    max_batch_size: int = 4
    max_seq_len: int = 4096
    dtype: torch.dtype = torch.bfloat16
    use_aclgraph: bool = True
    attn_backend: str = "auto"         # "auto" | "fia" | "sdpa"
    moe_decode_impl: str = "cube_gmm"
    quant: str = "bf16"                # "bf16" | "w8a8"


@dataclass
class GenerationResult:
    output_ids: torch.Tensor           # [B, max_new_tokens] on CPU
    prompt_len: int
    generated_tokens: int
    batch_size: int
    ttft_ms: float
    tpot_ms: float
    total_decode_ms: float
    output_tok_per_sec: float


class _DecodeGraphSlot:
    """Holds one captured ACLGraph and its static device buffers for an exact batch size B."""

    def __init__(self, bsz: int, max_seq_len: int, device: torch.device) -> None:
        self.bsz = bsz
        self.device = device
        self.token_ids = torch.zeros((bsz, 1), dtype=torch.int64, device=device)
        self.pos_index = torch.zeros((1,), dtype=torch.int64, device=device)
        self.kv_bool_mask = torch.ones((1, 1, 1, max_seq_len), dtype=torch.bool, device=device)
        self.kv_mask = torch.full((1, 1, 1, max_seq_len), -1e4, dtype=torch.float32, device=device)
        self.next_token: Optional[torch.Tensor] = None
        self.graph = None


class SpecializedEngine:
    """Zero-framework-tax inference engine for Qwen3-30B-A3B Scenario 1 (B=1..4)."""

    def __init__(
        self,
        engine_cfg: EngineConfig,
        ctx: DistContext,
        model_cfg: Optional[Qwen3MoEConfig] = None,
        load_weights: bool = True,
        verbose: bool = True,
    ) -> None:
        self.engine_cfg = engine_cfg
        self.ctx = ctx
        self.cfg = model_cfg or Qwen3MoEConfig.from_pretrained(engine_cfg.model_dir)
        self.verbose = verbose
        load_custom_kernels(verbose=(verbose and ctx.is_main))

        if verbose and ctx.is_main:
            print(
                f"[engine] Building Qwen3-30B-A3B (L={self.cfg.num_hidden_layers}, "
                f"H={self.cfg.hidden_size}, E={self.cfg.num_experts}, K={self.cfg.num_experts_per_tok}, "
                f"TP={ctx.world_size}, quant={engine_cfg.quant}, max_B={engine_cfg.max_batch_size}, "
                f"max_S={engine_cfg.max_seq_len}, aclgraph={engine_cfg.use_aclgraph}, attn={engine_cfg.attn_backend})",
                flush=True,
            )

        self.model = Qwen3MoEModel(
            cfg=self.cfg,
            ctx=ctx,
            max_seq_len=engine_cfg.max_seq_len,
            dtype=engine_cfg.dtype,
            attn_backend=engine_cfg.attn_backend,
            moe_decode_impl=engine_cfg.moe_decode_impl,
            quant=engine_cfg.quant,
        )

        if load_weights:
            load_qwen3_moe_weights(
                self.model,
                engine_cfg.model_dir,
                self.cfg,
                ctx,
                dtype=engine_cfg.dtype,
                quant=engine_cfg.quant,
                verbose=verbose,
            )

        local_kv_heads = self.cfg.num_key_value_heads // ctx.world_size
        self.kv_cache = StaticKVCache(
            num_layers=self.cfg.num_hidden_layers,
            max_batch=engine_cfg.max_batch_size,
            local_kv_heads=local_kv_heads,
            max_seq_len=engine_cfg.max_seq_len,
            head_dim=self.cfg.head_dim,
            dtype=engine_cfg.dtype,
            device=ctx.device,
        )

        # Exact-(batch, kv_window) ACLGraph cache: avoids scanning full 4096 KV cache when seq <= 1280/2048!
        self._graph_slots: Dict[tuple[int, int], _DecodeGraphSlot] = {}
        self._eager_slots: Dict[tuple[int, int], _DecodeGraphSlot] = {}
        self._aclgraph_active = bool(engine_cfg.use_aclgraph and ctx.is_npu and hasattr(torch.npu, "NPUGraph"))

        barrier(ctx)

    def _select_kv_window(self, needed_seq: int) -> int:
        for bkt in (512, 1280, 2048, 4096, 8192):
            if needed_seq <= bkt and bkt <= self.engine_cfg.max_seq_len:
                return bkt
        return self.engine_cfg.max_seq_len

    def _get_or_create_slot(self, bsz: int, kv_window: int, for_graph: bool) -> _DecodeGraphSlot:
        key = (bsz, kv_window)
        store = self._graph_slots if for_graph else self._eager_slots
        if key not in store:
            store[key] = _DecodeGraphSlot(bsz, self.engine_cfg.max_seq_len, self.ctx.device)
        return store[key]

    def _init_kv_mask_for_prefill(self, slot: _DecodeGraphSlot, prompt_len: int) -> None:
        slot.kv_bool_mask.fill_(True)
        slot.kv_bool_mask[:, :, :, :prompt_len].fill_(False)
        slot.kv_mask.fill_(-1e4)
        slot.kv_mask[:, :, :, :prompt_len].zero_()

    def capture_decode_graph(self, bsz: int, kv_window: int) -> bool:
        """Capture ONE static ACLGraph for exact (batch_size, kv_window) (zero padding + tight KV scan)."""
        if not self._aclgraph_active:
            return False
        key = (bsz, kv_window)
        if key in self._graph_slots and self._graph_slots[key].graph is not None:
            return True

        slot = self._get_or_create_slot(bsz, kv_window, for_graph=True)
        slot.token_ids.fill_(1)
        slot.pos_index.fill_(1)
        slot.kv_bool_mask.fill_(True)
        slot.kv_bool_mask[:, :, :, :2].fill_(False)
        slot.kv_mask.fill_(-1e4)
        slot.kv_mask[:, :, :, :2].zero_()

        # Warmup eager runs before capture (required for HCCL + CANN operator init)
        synchronize(self.ctx)
        for _ in range(3):
            _ = self.model.forward_decode(
                slot.token_ids,
                self.kv_cache,
                pos_index=slot.pos_index,
                kv_bool_mask_static=slot.kv_bool_mask,
                kv_mask_static=slot.kv_mask,
                kv_window=kv_window,
            )
        synchronize(self.ctx)
        barrier(self.ctx)

        try:
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                slot.next_token = self.model.forward_decode(
                    slot.token_ids,
                    self.kv_cache,
                    pos_index=slot.pos_index,
                    kv_bool_mask_static=slot.kv_bool_mask,
                    kv_mask_static=slot.kv_mask,
                    kv_window=kv_window,
                )
            synchronize(self.ctx)
            slot.graph = g
            if self.verbose and self.ctx.is_main:
                print(
                    f"[engine] Captured exact ACLGraph for B={bsz}, kv_window={kv_window} (zero padding!)",
                    flush=True,
                )
            return True
        except Exception as e:
            if self.ctx.is_main:
                print(
                    f"[engine][WARN] ACLGraph capture failed for B={bsz}, kv_window={kv_window} "
                    f"({type(e).__name__}: {e}). Falling back to Eager decode.",
                    flush=True,
                )
            self._aclgraph_active = False
            return False

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int = 128,
        stop_on_eos: bool = False,
    ) -> GenerationResult:
        """Run Prefill + Decode for a batch of identical-length prompts [B, L_prompt]."""
        if prompt_ids.dim() == 1:
            prompt_ids = prompt_ids.unsqueeze(0)
        bsz, prompt_len = prompt_ids.shape
        if bsz > self.engine_cfg.max_batch_size:
            raise ValueError(f"batch_size={bsz} > max_batch_size={self.engine_cfg.max_batch_size}")
        if prompt_len + max_new_tokens > self.engine_cfg.max_seq_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"> max_seq_len ({self.engine_cfg.max_seq_len})"
            )

        # Select tight KV window bucket (e.g. 1280 for 1024+128 instead of scanning full 4096!)
        kv_window = self._select_kv_window(prompt_len + max_new_tokens)

        # Ensure graph is captured before timed run
        use_graph = self._aclgraph_active and self.capture_decode_graph(bsz, kv_window)
        slot = self._get_or_create_slot(bsz, kv_window, for_graph=use_graph)

        prompt_dev = prompt_ids.to(device=self.ctx.device, dtype=torch.int64, non_blocking=True)
        self.kv_cache.reset()

        # ---- Phase 1: Prefill (TTFT) ----
        barrier(self.ctx)
        synchronize(self.ctx)
        t_prefill_start = time.perf_counter()

        next_tok = self.model.forward_prefill(prompt_dev, self.kv_cache, start_pos=0)

        synchronize(self.ctx)
        ttft_ms = (time.perf_counter() - t_prefill_start) * 1000.0

        generated: List[torch.Tensor] = [next_tok.cpu()]
        if max_new_tokens <= 1:
            out_ids = torch.stack(generated, dim=1)
            return GenerationResult(
                output_ids=out_ids,
                prompt_len=prompt_len,
                generated_tokens=1,
                batch_size=bsz,
                ttft_ms=ttft_ms,
                tpot_ms=0.0,
                total_decode_ms=0.0,
                output_tok_per_sec=bsz * 1000.0 / max(ttft_ms, 1e-6),
            )

        # Initialize static mask once after prefill
        self._init_kv_mask_for_prefill(slot, prompt_len)

        # ---- Phase 2: Decode Loop (TPOT) ----
        # Pre-allocate device output buffer when stop_on_eos=False to avoid per-step D2H sync bubbles!
        out_dev = torch.empty((bsz, max_new_tokens), dtype=torch.int64, device=self.ctx.device)
        out_dev[:, 0].copy_(next_tok)

        barrier(self.ctx)
        synchronize(self.ctx)
        t_decode_start = time.perf_counter()

        cur_pos = prompt_len
        actual_steps = 0
        for step in range(1, max_new_tokens):
            slot.token_ids[:, 0].copy_(next_tok)
            slot.pos_index.fill_(cur_pos)
            # Unmask newly written KV position in O(1) (pure device-side)
            slot.kv_bool_mask[:, :, :, cur_pos].fill_(False)
            slot.kv_mask[:, :, :, cur_pos].zero_()

            if use_graph:
                slot.graph.replay()
                next_tok = slot.next_token
            else:
                next_tok = self.model.forward_decode(
                    slot.token_ids,
                    self.kv_cache,
                    pos_index=slot.pos_index,
                    kv_bool_mask_static=slot.kv_bool_mask,
                    kv_mask_static=slot.kv_mask,
                    kv_window=kv_window,
                )

            out_dev[:, step].copy_(next_tok)
            cur_pos += 1
            actual_steps += 1

            if stop_on_eos and bsz == 1 and int(next_tok.item()) == self.cfg.eos_token_id:
                break

        synchronize(self.ctx)
        total_decode_ms = (time.perf_counter() - t_decode_start) * 1000.0

        tpot_ms = total_decode_ms / max(actual_steps, 1)
        out_tok_s = (bsz * actual_steps) / max(total_decode_ms / 1000.0, 1e-9)

        return GenerationResult(
            output_ids=out_dev[:, : actual_steps + 1].cpu(),
            prompt_len=prompt_len,
            generated_tokens=actual_steps + 1,
            batch_size=bsz,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_decode_ms=total_decode_ms,
            output_tok_per_sec=out_tok_s,
        )
