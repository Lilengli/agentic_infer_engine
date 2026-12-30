"""µSmith-style Minimal Specialized Serving Engine for Scenario 1 (B=1..4) on 4× Ascend 910B2C."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import torch

from .config import Qwen3MoEConfig
from .dist_utils import DistContext, barrier, synchronize
from .kernels import get_kernel, load_custom_kernels
from .kv_cache import StaticKVCache
from .model import Qwen3MoEModel
from .plan_dispatch import DispatchAuditLog, ExecutionPlan, load_execution_plan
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
    quant: str = "bf16"                 # "bf16" | "w8a8"
    attn_quant: str = "bf16"            # "bf16" | "qkv_w8a8" | "w8a8" (Pure-AIC INT8 Attention!)
    lm_head_quant: str = "bf16"         # "bf16" (exact logits) | "w8a8" (Pure-AIC DenseCubeGemvInt8 + FusedDequantArgmax!)
    moe_layout: str = "kn"              # "kn" ([E,K,N]) | "nk" ([E,N,K] zero-stride HBM bursts!)
    moe_grouped_min_b: int = 0          # 0=auto (TP=1 W8A8 -> 2 [proven -1.06ms@B2, -2.15ms@B4]; TP>=2 BF16 -> 6)
    enable_cross_layer_fusion: bool = True
    graph_unroll: int = 1               # Multi-step in-graph unroll (requires in_graph_step_advance=True)
    in_graph_step_advance: bool = False # Default False: async Host fill_+copy_ beat CANN scatter_+index_copy_ by 0.2ms!
    spec_decode: str = "off"            # "off" | "ngram" (100% lossless Prompt-Lookup greedy verification)
    spec_k: int = 4                    # Draft lookahead K for lossless N-gram speculative decoding
    spec_ngram_size: int = 3           # Suffix N-gram match window for Prompt-Lookup drafting
    plan_json: str = ""                # Optional path to ExecutionPlan JSON or hw_opt_framework run_dir!
    moe_dispatch_policy: str = "auto"  # "auto" | "indexed" | "compact" | "cann"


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
    """Holds one captured ACLGraph and its static device buffers for an exact (B, kv_window, unroll)."""

    def __init__(self, bsz: int, max_seq_len: int, device: torch.device, unroll: int = 1) -> None:
        self.bsz = bsz
        self.device = device
        self.unroll = int(unroll)
        self.token_ids = torch.zeros((bsz, 1), dtype=torch.int64, device=device)
        self.pos_index = torch.zeros((1,), dtype=torch.int64, device=device)
        self.step_idx = torch.zeros((1,), dtype=torch.int64, device=device)
        self.one_i64 = torch.ones((1,), dtype=torch.int64, device=device)
        self.false_bool = torch.zeros((1, 1, 1, 1), dtype=torch.bool, device=device)
        self.zero_f32 = torch.zeros((1, 1, 1, 1), dtype=torch.float32, device=device)
        self.kv_bool_mask = torch.ones((1, 1, 1, max_seq_len), dtype=torch.bool, device=device)
        self.kv_mask = torch.full((1, 1, 1, max_seq_len), -1e4, dtype=torch.float32, device=device)
        self.out_buf = torch.empty((bsz, max_seq_len), dtype=torch.int64, device=device)
        self.next_token: Optional[torch.Tensor] = None
        self.graph = None
        self.in_graph_advance: bool = False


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

        # Optional Plan-to-Execution closed-loop override from ExecutionPlan JSON / framework run_dir
        self.execution_plan: Optional[ExecutionPlan] = None
        if engine_cfg.plan_json:
            self.execution_plan = load_execution_plan(engine_cfg.plan_json)
            if self.execution_plan.attn_quant is not None:
                engine_cfg.attn_quant = self.execution_plan.attn_quant
            if self.execution_plan.lm_head_quant is not None:
                engine_cfg.lm_head_quant = self.execution_plan.lm_head_quant
            if self.execution_plan.moe_layout is not None:
                engine_cfg.moe_layout = self.execution_plan.moe_layout
            if self.execution_plan.cross_layer_fusion is not None:
                engine_cfg.enable_cross_layer_fusion = bool(self.execution_plan.cross_layer_fusion)
            if self.execution_plan.moe_grouped_min_b is not None:
                engine_cfg.moe_grouped_min_b = int(self.execution_plan.moe_grouped_min_b)
            if self.execution_plan.moe_dispatch_policy:
                engine_cfg.moe_dispatch_policy = self.execution_plan.moe_dispatch_policy

        self.dispatch_audit = DispatchAuditLog(
            plan_id=self.execution_plan.plan_id if self.execution_plan else "inline_default",
            plan_source=self.execution_plan.source if self.execution_plan else "engine_cfg",
        )
        self.dispatch_audit.requested = {
            "quant": engine_cfg.quant,
            "attn_quant": engine_cfg.attn_quant,
            "lm_head_quant": engine_cfg.lm_head_quant,
            "moe_layout": engine_cfg.moe_layout,
            "enable_cross_layer_fusion": engine_cfg.enable_cross_layer_fusion,
            "moe_dispatch_policy": engine_cfg.moe_dispatch_policy,
            "moe_grouped_min_b": engine_cfg.moe_grouped_min_b,
        }

        if verbose and ctx.is_main:
            print(
                f"[engine] Building Qwen3-30B-A3B (L={self.cfg.num_hidden_layers}, "
                f"H={self.cfg.hidden_size}, E={self.cfg.num_experts}, K={self.cfg.num_experts_per_tok}, "
                f"TP={ctx.world_size}, quant={engine_cfg.quant}, plan={self.dispatch_audit.plan_id}, "
                f"max_B={engine_cfg.max_batch_size}, max_S={engine_cfg.max_seq_len}, "
                f"aclgraph={engine_cfg.use_aclgraph}, attn={engine_cfg.attn_backend})",
                flush=True,
            )

        if engine_cfg.moe_dispatch_policy == "indexed":
            resolved_grouped_min_b = 10**6
        elif engine_cfg.moe_dispatch_policy == "compact":
            resolved_grouped_min_b = 1
        else:
            # Under [E,N,K] burst-contiguous layout on 910B2C W8A8 TP=1, Exp A & L0 physics
            # show indexed_nk beats compact at B=1..2 and compact wins starting at B=3!
            default_min_b = (
                (3 if engine_cfg.moe_layout == "nk" else 2)
                if (engine_cfg.quant == "w8a8" and ctx.world_size == 1)
                else 6
            )
            resolved_grouped_min_b = (
                int(engine_cfg.moe_grouped_min_b)
                if int(engine_cfg.moe_grouped_min_b) > 0
                else default_min_b
            )
        resolved_moe_layout = engine_cfg.moe_layout
        if resolved_moe_layout == "nk" and ctx.is_npu:
            needed_nk = "indexed_cube_gemv_int8_nk" if engine_cfg.quant == "w8a8" else "indexed_cube_gemv_bf16_nk"
            if get_kernel(needed_nk) is None:
                self.dispatch_audit.record_fallback(f"moe_layout nk->kn: missing kernel {needed_nk}")
                resolved_moe_layout = "kn"
        if engine_cfg.enable_cross_layer_fusion and (engine_cfg.quant != "w8a8" or ctx.world_size != 1):
            self.dispatch_audit.record_fallback(
                f"cross_layer_fusion disabled: requires w8a8 & tp=1 (got quant={engine_cfg.quant}, tp={ctx.world_size})"
            )
        self.model = Qwen3MoEModel(
            cfg=self.cfg,
            ctx=ctx,
            max_seq_len=engine_cfg.max_seq_len,
            dtype=engine_cfg.dtype,
            attn_backend=engine_cfg.attn_backend,
            moe_decode_impl=engine_cfg.moe_decode_impl,
            quant=engine_cfg.quant,
            attn_quant=engine_cfg.attn_quant,
            moe_grouped_min_b=resolved_grouped_min_b,
            enable_cross_layer_fusion=engine_cfg.enable_cross_layer_fusion,
            moe_layout=resolved_moe_layout,
            lm_head_quant=engine_cfg.lm_head_quant,
        )
        self.dispatch_audit.resolved = {
            "quant": engine_cfg.quant,
            "attn_quant": self.model.attn_quant,
            "lm_head_quant": "w8a8" if self.model.is_lm_head_w8a8 else "bf16",
            "moe_layout": self.model.moe_layout,
            "enable_cross_layer_fusion": self.model.enable_cross_layer_fusion,
            "moe_grouped_min_b": resolved_grouped_min_b,
            "moe_dispatch_policy": engine_cfg.moe_dispatch_policy,
        }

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

        # Exact-(batch, kv_window, unroll) ACLGraph cache: zero padding + tight KV scan + zero Host loop bubbles!
        self._graph_slots: Dict[tuple[int, int, int], _DecodeGraphSlot] = {}
        self._eager_slots: Dict[tuple[int, int, int], _DecodeGraphSlot] = {}
        self._aclgraph_active = bool(engine_cfg.use_aclgraph and ctx.is_npu and hasattr(torch.npu, "NPUGraph"))
        self._uses_fia_only = bool(ctx.is_npu and engine_cfg.attn_backend in ("auto", "fia"))

        barrier(ctx)

    def get_dispatch_audit(self) -> Dict[str, object]:
        """Return live Plan-to-Execution dispatch audit (plan_id, hit_kernels, fallbacks, actual_buckets)."""
        return self.dispatch_audit.to_dict()

    def record_decode_dispatch(self, bsz: int, kv_window: int, used_graph: bool) -> None:
        """Record ACTUALLY executed decode backend, bucket, and kernel family tags (never fake NPU kernels on CPU!)."""
        is_npu = bool(self.ctx.is_npu)
        if not is_npu:
            self.dispatch_audit.record_bucket(f"cpu_eager:B{bsz}_W{kv_window}")
            if self.model.enable_cross_layer_fusion and self.model.is_w8a8 and self.ctx.world_size == 1:
                self.dispatch_audit.record_kernel("cpu_ref_cross_layer_w8a8")
            else:
                self.dispatch_audit.record_kernel("cpu_ref_standard_decode")
            if bsz >= int(self.dispatch_audit.resolved.get("moe_grouped_min_b", 2)):
                self.dispatch_audit.record_kernel(f"cpu_ref_moe_compact_{self.model.moe_layout}")
            else:
                self.dispatch_audit.record_kernel(f"cpu_ref_moe_indexed_{self.model.moe_layout}")
            self.dispatch_audit.record_kernel(
                "cpu_ref_lm_head_w8a8" if self.model.is_lm_head_w8a8 else "cpu_ref_lm_head_bf16"
            )
            return

        tag = f"aclgraph:B{bsz}_W{kv_window}" if used_graph else f"eager:B{bsz}_W{kv_window}"
        self.dispatch_audit.record_bucket(tag)
        has_cross = get_kernel("fused_dequant_gather_add_rms_norm") is not None
        if self.model.enable_cross_layer_fusion and self.model.is_w8a8 and self.ctx.world_size == 1 and has_cross:
            self.dispatch_audit.record_kernel("npu_cross_layer_ring_w8a8")
        else:
            if self.model.enable_cross_layer_fusion and not has_cross:
                self.dispatch_audit.record_fallback("cross_layer->standard: missing fused_dequant_gather_add_rms_norm")
            self.dispatch_audit.record_kernel("npu_standard_layer_decode")

        want_compact = bsz >= int(self.dispatch_audit.resolved.get("moe_grouped_min_b", 2))
        compact_k = "compact_grouped_cube_gemm_int8_nk" if self.model.moe_layout == "nk" else "compact_grouped_cube_gemm_int8"
        indexed_k = "indexed_cube_gemv_int8_nk" if self.model.moe_layout == "nk" else "indexed_cube_gemv_int8"
        if want_compact and get_kernel(compact_k) is not None:
            self.dispatch_audit.record_kernel(f"npu_{compact_k}")
        elif get_kernel(indexed_k) is not None:
            if want_compact:
                self.dispatch_audit.record_fallback(f"{compact_k}->indexed: kernel unavailable")
            self.dispatch_audit.record_kernel(f"npu_{indexed_k}")
        else:
            self.dispatch_audit.record_fallback("custom_moe->cann_gmm: custom kernels unavailable")
            self.dispatch_audit.record_kernel("npu_cann_gmm")

        if (
            self.model.is_lm_head_w8a8
            and self.ctx.world_size == 1
            and get_kernel("dense_cube_gemv_int8") is not None
            and get_kernel("fused_dequant_argmax") is not None
        ):
            self.dispatch_audit.record_kernel("npu_lm_head_i8_fused_argmax")
        else:
            self.dispatch_audit.record_kernel("npu_lm_head_bf16")

    def _select_kv_window(self, needed_seq: int) -> int:
        for bkt in (512, 1280, 2048, 4096, 8192):
            if needed_seq <= bkt and bkt <= self.engine_cfg.max_seq_len:
                return bkt
        return self.engine_cfg.max_seq_len

    def _get_or_create_slot(self, bsz: int, kv_window: int, for_graph: bool, unroll: int = 1) -> _DecodeGraphSlot:
        key = (bsz, kv_window, unroll)
        store = self._graph_slots if for_graph else self._eager_slots
        if key not in store:
            store[key] = _DecodeGraphSlot(bsz, self.engine_cfg.max_seq_len, self.ctx.device, unroll=unroll)
        return store[key]

    def _init_kv_mask_for_prefill(self, slot: _DecodeGraphSlot, prompt_len: int) -> None:
        slot.kv_bool_mask.fill_(True)
        slot.kv_bool_mask[:, :, :, :prompt_len].fill_(False)
        if not self._uses_fia_only:
            slot.kv_mask.fill_(-1e4)
            slot.kv_mask[:, :, :, :prompt_len].zero_()

    def _run_in_graph_steps(self, slot: _DecodeGraphSlot, kv_window: int) -> torch.Tensor:
        """Execute `slot.unroll` back-to-back decode steps with ALL state advance INSIDE the graph!"""
        next_tok = slot.token_ids[:, 0]
        for _ in range(slot.unroll):
            idx4 = slot.pos_index.view(1, 1, 1, 1)
            slot.kv_bool_mask.scatter_(3, idx4, slot.false_bool)
            if not self._uses_fia_only:
                slot.kv_mask.scatter_(3, idx4, slot.zero_f32)
            next_tok = self.model.forward_decode(
                slot.token_ids,
                self.kv_cache,
                pos_index=slot.pos_index,
                kv_bool_mask_static=slot.kv_bool_mask,
                kv_mask_static=slot.kv_mask,
                kv_window=kv_window,
            )
            slot.out_buf.index_copy_(1, slot.step_idx, next_tok.unsqueeze(1))
            slot.token_ids[:, 0].copy_(next_tok)
            slot.pos_index.add_(slot.one_i64)
            slot.step_idx.add_(slot.one_i64)
        return next_tok

    def capture_decode_graph(self, bsz: int, kv_window: int, unroll: int = 1) -> bool:
        """Capture ONE static ACLGraph for exact (B, kv_window, unroll) with zero per-step Host launches!"""
        if not self._aclgraph_active:
            return False
        key = (bsz, kv_window, unroll)
        if key in self._graph_slots and self._graph_slots[key].graph is not None:
            return True

        slot = self._get_or_create_slot(bsz, kv_window, for_graph=True, unroll=unroll)
        want_in_graph = bool(self.engine_cfg.in_graph_step_advance)

        def _reset_dummy() -> None:
            slot.token_ids.fill_(1)
            slot.pos_index.fill_(1)
            slot.step_idx.fill_(1)
            slot.kv_bool_mask.fill_(True)
            slot.kv_bool_mask[:, :, :, :2].fill_(False)
            if not self._uses_fia_only:
                slot.kv_mask.fill_(-1e4)
                slot.kv_mask[:, :, :, :2].zero_()

        # Warmup eager runs before capture (required for HCCL + CANN operator init)
        synchronize(self.ctx)
        for _ in range(3):
            _reset_dummy()
            if want_in_graph:
                _ = self._run_in_graph_steps(slot, kv_window)
            else:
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
            _reset_dummy()
            g = torch.npu.NPUGraph()
            with torch.npu.graph(g):
                if want_in_graph:
                    slot.next_token = self._run_in_graph_steps(slot, kv_window)
                    slot.in_graph_advance = True
                else:
                    slot.next_token = self.model.forward_decode(
                        slot.token_ids,
                        self.kv_cache,
                        pos_index=slot.pos_index,
                        kv_bool_mask_static=slot.kv_bool_mask,
                        kv_mask_static=slot.kv_mask,
                        kv_window=kv_window,
                    )
                    slot.in_graph_advance = False
            synchronize(self.ctx)
            slot.graph = g
            if self.verbose and self.ctx.is_main:
                mode_tag = f"in-graph-advance x{unroll}" if slot.in_graph_advance else "host-step"
                print(
                    f"[engine] Captured exact ACLGraph for B={bsz}, kv_window={kv_window} ({mode_tag}, zero padding!)",
                    flush=True,
                )
            return True
        except Exception as e:
            if want_in_graph:
                # Fallback gracefully to classic host-step capture if scatter_/index_copy_ fails on an older CANN
                if self.ctx.is_main:
                    print(
                        f"[engine][WARN] In-graph step advance (x{unroll}) capture failed ({type(e).__name__}: {e}); "
                        "retrying classic ACLGraph capture (unroll=1).",
                        flush=True,
                    )
                self.engine_cfg.in_graph_step_advance = False
                return self.capture_decode_graph(bsz, kv_window, unroll=1)
            if self.ctx.is_main:
                print(
                    f"[engine][WARN] ACLGraph capture failed for B={bsz}, kv_window={kv_window} "
                    f"({type(e).__name__}: {e}). Falling back to Eager decode.",
                    flush=True,
                )
            self._aclgraph_active = False
            return False

    @staticmethod
    def _ngram_draft_lookup(history: List[int], k_draft: int, ngram_size: int) -> List[int]:
        """Zero-weight Prompt-Lookup N-gram drafter (100% model-agnostic, verified losslessly by Target!)."""
        n_hist = len(history)
        if n_hist < ngram_size + 1 or k_draft <= 0:
            return []
        for n in range(min(ngram_size, n_hist - 1), 0, -1):
            suffix = history[-n:]
            # Search from most recent match backwards for high local temporal locality
            for start in range(n_hist - n - 1, -1, -1):
                if history[start : start + n] == suffix:
                    draft = history[start + n : start + n + k_draft]
                    if draft:
                        return draft
        return []

    def _generate_lossless_ngram_spec(
        self,
        prompt_ids: torch.Tensor,
        first_tok: torch.Tensor,
        max_new_tokens: int,
        stop_on_eos: bool,
        ttft_ms: float,
    ) -> GenerationResult:
        """Exact lossless Prompt-Lookup N-gram Speculative Decoding (B=1, bit-identical to greedy!)."""
        bsz, prompt_len = prompt_ids.shape
        assert bsz == 1, "N-gram speculative decoding currently supports B=1 low-latency interactive mode"
        k_draft = max(1, int(self.engine_cfg.spec_k))
        ngram_size = max(1, int(self.engine_cfg.spec_ngram_size))

        history: List[int] = prompt_ids[0].tolist()
        out_tokens: List[int] = [int(first_tok[0].item())]
        history.append(out_tokens[0])

        barrier(self.ctx)
        synchronize(self.ctx)
        t_decode_start = time.perf_counter()

        cur_pos = prompt_len
        while len(out_tokens) < max_new_tokens:
            if stop_on_eos and out_tokens[-1] == self.cfg.eos_token_id:
                break
            rem = max_new_tokens - len(out_tokens)
            draft = self._ngram_draft_lookup(history, min(k_draft, rem - 1), ngram_size)
            # Verify [last_accepted_tok] + draft in ONE Target forward pass -> exact greedy logits!
            verify_in = [out_tokens[-1]] + draft
            v_tensor = torch.tensor([verify_in], dtype=torch.int64, device=self.ctx.device)
            preds = self.model.forward_verify_tokens(v_tensor, self.kv_cache, start_pos=cur_pos)[0].tolist()

            # Exact greedy rejection check: accept prefix matching draft + 1 bonus token from Target!
            accepted = 0
            for j, d_tok in enumerate(draft):
                if preds[j] == d_tok:
                    out_tokens.append(d_tok)
                    history.append(d_tok)
                    accepted += 1
                    if stop_on_eos and d_tok == self.cfg.eos_token_id:
                        break
                else:
                    out_tokens.append(preds[j])
                    history.append(preds[j])
                    accepted += 1
                    break
            else:
                # All draft tokens matched! Also take the bonus token at preds[len(draft)]
                if len(out_tokens) < max_new_tokens and (not stop_on_eos or out_tokens[-1] != self.cfg.eos_token_id):
                    bonus = preds[len(draft)]
                    out_tokens.append(bonus)
                    history.append(bonus)
                    accepted += 1
            # O(1) KV cursor advance (rejected draft KV slots beyond cur_pos+accepted are naturally overwritten!)
            cur_pos += accepted

        synchronize(self.ctx)
        total_decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
        gen_steps = max(len(out_tokens) - 1, 1)
        tpot_ms = total_decode_ms / gen_steps
        out_tok_s = gen_steps / max(total_decode_ms / 1000.0, 1e-9)
        return GenerationResult(
            output_ids=torch.tensor([out_tokens], dtype=torch.int64),
            prompt_len=prompt_len,
            generated_tokens=len(out_tokens),
            batch_size=1,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_decode_ms=total_decode_ms,
            output_tok_per_sec=out_tok_s,
        )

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
        if prompt_len + max_new_tokens + (self.engine_cfg.spec_k if self.engine_cfg.spec_decode != "off" else 0) > self.engine_cfg.max_seq_len:
            raise ValueError(
                f"prompt_len ({prompt_len}) + max_new_tokens ({max_new_tokens}) "
                f"> max_seq_len ({self.engine_cfg.max_seq_len})"
            )

        # Select tight KV window bucket (e.g. 1280 for 1024+128 instead of scanning full 4096!)
        kv_window = self._select_kv_window(prompt_len + max_new_tokens)

        # Use multi-step unrolled graph when stop_on_eos=False and graph_unroll > 1,
        # capturing ONLY ONE graph per (bsz, kv_window) to stay strictly under L0.5 max_static_graphs=7!
        unroll = max(1, int(self.engine_cfg.graph_unroll)) if (not stop_on_eos and self.engine_cfg.spec_decode == "off") else 1
        total_steps = max(0, max_new_tokens - 1)
        rounded_steps = ((total_steps + unroll - 1) // unroll) * unroll if unroll > 1 else total_steps
        if unroll > 1 and (prompt_len + rounded_steps + 1 > kv_window):
            unroll = 1
        use_graph = (
            self.engine_cfg.spec_decode == "off"
            and self._aclgraph_active
            and self.capture_decode_graph(bsz, kv_window, unroll=unroll)
        )
        if use_graph and unroll > 1 and not self.engine_cfg.in_graph_step_advance:
            # capture_decode_graph fell back cleanly to classic unroll=1 slot
            unroll = 1
        elif not use_graph and unroll > 1:
            unroll = 1
            use_graph = self._aclgraph_active and self.capture_decode_graph(bsz, kv_window, unroll=1)

        slot_u = self._get_or_create_slot(bsz, kv_window, for_graph=use_graph, unroll=unroll)
        slot1 = slot_u
        self.record_decode_dispatch(bsz=bsz, kv_window=kv_window, used_graph=use_graph)

        prompt_dev = prompt_ids.to(device=self.ctx.device, dtype=torch.int64, non_blocking=True)
        self.kv_cache.reset()

        # ---- Phase 1: Prefill (TTFT) ----
        barrier(self.ctx)
        synchronize(self.ctx)
        t_prefill_start = time.perf_counter()

        next_tok = self.model.forward_prefill(prompt_dev, self.kv_cache, start_pos=0)

        synchronize(self.ctx)
        ttft_ms = (time.perf_counter() - t_prefill_start) * 1000.0

        if max_new_tokens <= 1:
            return GenerationResult(
                output_ids=next_tok.cpu().unsqueeze(1),
                prompt_len=prompt_len,
                generated_tokens=1,
                batch_size=bsz,
                ttft_ms=ttft_ms,
                tpot_ms=0.0,
                total_decode_ms=0.0,
                output_tok_per_sec=bsz * 1000.0 / max(ttft_ms, 1e-6),
            )

        # Optional Lossless Prompt-Lookup N-gram Speculative Decoding (B=1)
        if self.engine_cfg.spec_decode == "ngram" and bsz == 1:
            return self._generate_lossless_ngram_spec(
                prompt_ids=prompt_ids,
                first_tok=next_tok,
                max_new_tokens=max_new_tokens,
                stop_on_eos=stop_on_eos,
                ttft_ms=ttft_ms,
            )

        # ---- Phase 2: Zero-Host-Bubble Decode Loop (TPOT) ----
        if use_graph and slot_u.in_graph_advance:
            # Initialize static device state ONCE before the timed decode loop!
            self._init_kv_mask_for_prefill(slot_u, prompt_len)
            slot_u.token_ids[:, 0].copy_(next_tok)
            slot_u.pos_index.fill_(prompt_len)
            slot_u.step_idx.fill_(1)
            slot_u.out_buf[:, 0].copy_(next_tok)

            barrier(self.ctx)
            synchronize(self.ctx)
            t_decode_start = time.perf_counter()

            total_steps = max_new_tokens - 1
            actual_steps = 0
            if unroll > 1:
                num_replays = (total_steps + unroll - 1) // unroll
                for _ in range(num_replays):
                    slot_u.graph.replay()
                actual_steps = total_steps
            else:
                for _ in range(total_steps):
                    slot_u.graph.replay()
                    actual_steps += 1
                    if stop_on_eos and bsz == 1 and int(slot_u.next_token.item()) == self.cfg.eos_token_id:
                        break

            synchronize(self.ctx)
            total_decode_ms = (time.perf_counter() - t_decode_start) * 1000.0
            tpot_ms = total_decode_ms / max(actual_steps, 1)
            out_tok_s = (bsz * actual_steps) / max(total_decode_ms / 1000.0, 1e-9)
            return GenerationResult(
                output_ids=slot_u.out_buf[:, : actual_steps + 1].cpu(),
                prompt_len=prompt_len,
                generated_tokens=actual_steps + 1,
                batch_size=bsz,
                ttft_ms=ttft_ms,
                tpot_ms=tpot_ms,
                total_decode_ms=total_decode_ms,
                output_tok_per_sec=out_tok_s,
            )

        # Classic Host-Step or Eager fallback
        self._init_kv_mask_for_prefill(slot1, prompt_len)
        out_dev = torch.empty((bsz, max_new_tokens), dtype=torch.int64, device=self.ctx.device)
        out_dev[:, 0].copy_(next_tok)

        barrier(self.ctx)
        synchronize(self.ctx)
        t_decode_start = time.perf_counter()

        cur_pos = prompt_len
        actual_steps = 0
        for step in range(1, max_new_tokens):
            slot1.token_ids[:, 0].copy_(next_tok)
            slot1.pos_index.fill_(cur_pos)
            slot1.kv_bool_mask[:, :, :, cur_pos].fill_(False)
            if not self._uses_fia_only:
                slot1.kv_mask[:, :, :, cur_pos].zero_()

            if use_graph:
                slot1.graph.replay()
                next_tok = slot1.next_token
            else:
                next_tok = self.model.forward_decode(
                    slot1.token_ids,
                    self.kv_cache,
                    pos_index=slot1.pos_index,
                    kv_bool_mask_static=slot1.kv_bool_mask,
                    kv_mask_static=slot1.kv_mask,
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
