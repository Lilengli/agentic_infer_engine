"""CPU Parity, Causality, SpecDecode Losslessness & Ascend C Static Hygiene Tests for Scenario-1 V2."""

from __future__ import annotations

import re
import sys
import unittest
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from musmith_npu.config import Qwen3MoEConfig
from musmith_npu.dist_utils import DistContext
from musmith_npu.engine import EngineConfig, SpecializedEngine
from musmith_npu.kv_cache import StaticKVCache
from musmith_npu.model import Qwen3MoEModel
from musmith_npu.weights import _quantize_nk_to_nk_int8


def _make_tiny_cfg() -> Qwen3MoEConfig:
    return Qwen3MoEConfig(
        hidden_size=128,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        moe_intermediate_size=64,
        num_experts=8,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        vocab_size=256,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        eos_token_id=255,
    )


def _init_random_model_weights(model: Qwen3MoEModel, seed: int = 1234) -> None:
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weight" in name and "norm" in name:
                p.fill_(1.0)
            else:
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float32).to(p.dtype) * 0.05)
        for name, b in model.named_buffers():
            if b.dtype == torch.int8:
                b.copy_(torch.randint(-64, 64, b.shape, generator=g, dtype=torch.int8))
            elif "scale" in name:
                b.copy_(torch.rand(b.shape, generator=g, dtype=torch.float32) * 0.01 + 0.002)


def _clone_w8a8_model_state(src: Qwen3MoEModel, dst: Qwen3MoEModel) -> None:
    with torch.no_grad():
        src_sd = src.state_dict()
        dst_sd = dst.state_dict()
        for k, v in dst_sd.items():
            if k in src_sd and src_sd[k].shape == v.shape and src_sd[k].dtype == v.dtype:
                v.copy_(src_sd[k])
        # Handle bf16 -> w8a8 attention weight conversion cleanly when testing attn_quant modes
        for l_src, l_dst in zip(src.layers, dst.layers):
            if (not l_src.is_qkv_w8a8) and l_dst.is_qkv_w8a8:
                q_i8, q_sc = _quantize_nk_to_nk_int8(l_src.wqkv)
                l_dst.wqkv_i8.copy_(q_i8)
                l_dst.wqkv_scale.copy_(q_sc)
            if (not l_src.is_o_w8a8) and l_dst.is_o_w8a8:
                o_i8, o_sc = _quantize_nk_to_nk_int8(l_src.wo)
                l_dst.wo_i8.copy_(o_i8)
                l_dst.wo_scale.copy_(o_sc)


class TestScenario1V2Parity(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = _make_tiny_cfg()
        self.ctx = DistContext(rank=0, world_size=1, local_rank=0, device=torch.device("cpu"), is_npu=False)

    def test_cross_layer_fusion_exact_parity_w8a8(self):
        m_ref = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", enable_cross_layer_fusion=False,
        )
        m_fus = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", enable_cross_layer_fusion=True,
        )
        _init_random_model_weights(m_ref, seed=42)
        _clone_w8a8_model_state(m_ref, m_fus)

        for bsz in (1, 2, 4):
            prompt = torch.randint(1, 200, (bsz, 16), dtype=torch.int64)
            kv_ref = StaticKVCache(self.cfg.num_hidden_layers, bsz, 2, 128, 32, torch.float32, torch.device("cpu"))
            kv_fus = StaticKVCache(self.cfg.num_hidden_layers, bsz, 2, 128, 32, torch.float32, torch.device("cpu"))

            t0_ref = m_ref.forward_prefill(prompt, kv_ref, start_pos=0)
            t0_fus = m_fus.forward_prefill(prompt, kv_fus, start_pos=0)
            self.assertTrue(torch.equal(t0_ref, t0_fus))

            mask_bool = torch.ones((1, 1, 1, 128), dtype=torch.bool)
            mask_bool[:, :, :, :16].fill_(False)
            mask_f32 = torch.full((1, 1, 1, 128), -1e4, dtype=torch.float32)
            mask_f32[:, :, :, :16].zero_()

            tok = t0_ref.unsqueeze(1)
            for step in range(6):
                pos = 16 + step
                mask_bool[:, :, :, pos].fill_(False)
                mask_f32[:, :, :, pos].zero_()
                pos_t = torch.tensor([pos], dtype=torch.int64)
                lg_ref = m_ref.forward_decode(tok, kv_ref, pos_t, mask_bool, mask_f32, return_logits=True)
                lg_fus = m_fus.forward_decode(tok, kv_fus, pos_t, mask_bool, mask_f32, return_logits=True)
                max_err = (lg_ref - lg_fus).abs().max().item()
                self.assertLess(max_err, 1e-4, f"Cross-layer fusion logit drift at B={bsz} step={step}: {max_err}")
                tok = lg_ref.argmax(dim=-1, keepdim=True)

    def test_attn_quant_modes_qkv_w8a8_and_full_w8a8_fidelity(self):
        m_bf = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", attn_quant="bf16", enable_cross_layer_fusion=True,
        )
        m_qkv = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", attn_quant="qkv_w8a8", enable_cross_layer_fusion=True,
        )
        m_all = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", attn_quant="w8a8", enable_cross_layer_fusion=True,
        )
        _init_random_model_weights(m_bf, seed=77)
        _clone_w8a8_model_state(m_bf, m_qkv)
        _clone_w8a8_model_state(m_bf, m_all)

        torch.manual_seed(777)
        prompt = torch.randint(1, 200, (2, 12), dtype=torch.int64)
        for name, m_cand in (("qkv_w8a8", m_qkv), ("w8a8", m_all)):
            kv_ref = StaticKVCache(self.cfg.num_hidden_layers, 2, 2, 128, 32, torch.float32, torch.device("cpu"))
            kv_c = StaticKVCache(self.cfg.num_hidden_layers, 2, 2, 128, 32, torch.float32, torch.device("cpu"))
            lg_ref = m_bf.forward_prefill(prompt, kv_ref, start_pos=0, return_logits=True)
            lg_c = m_cand.forward_prefill(prompt, kv_c, start_pos=0, return_logits=True)
            cos = torch.nn.functional.cosine_similarity(lg_ref.flatten(), lg_c.flatten(), dim=0).item()
            self.assertGreater(cos, 0.99, f"Prefill CosSim too low for attn_quant={name}: {cos}")

            mask_b = torch.ones((1, 1, 1, 128), dtype=torch.bool)
            mask_b[:, :, :, :13].fill_(False)
            mask_f = torch.full((1, 1, 1, 128), -1e4, dtype=torch.float32)
            mask_f[:, :, :, :13].zero_()
            pos_t = torch.tensor([12], dtype=torch.int64)
            tok = lg_ref.argmax(dim=-1, keepdim=True)
            d_ref = m_bf.forward_decode(tok, kv_ref, pos_t, mask_b, mask_f, return_logits=True)
            d_c = m_cand.forward_decode(tok, kv_c, pos_t, mask_b, mask_f, return_logits=True)
            cos_d = torch.nn.functional.cosine_similarity(d_ref.flatten(), d_c.flatten(), dim=0).item()
            self.assertGreater(cos_d, 0.99, f"Decode CosSim too low for attn_quant={name}: {cos_d}")

    def test_in_graph_step_advance_and_unroll_exact_parity(self):
        eng_cfg = EngineConfig(
            model_dir="mock", max_batch_size=2, max_seq_len=128,
            dtype=torch.float32, use_aclgraph=False, quant="w8a8",
            enable_cross_layer_fusion=True,
        )
        eng = SpecializedEngine(eng_cfg, self.ctx, model_cfg=self.cfg, load_weights=False, verbose=False)
        _init_random_model_weights(eng.model, seed=99)

        prompt = torch.randint(1, 200, (2, 16), dtype=torch.int64)
        res_classic = eng.generate(prompt, max_new_tokens=13, stop_on_eos=False)

        # Simulate in-graph unroll=4 path directly on CPU and verify BIT-EXACT token sequence!
        eng.kv_cache.reset()
        first_tok = eng.model.forward_prefill(prompt, eng.kv_cache, start_pos=0)
        slot = eng._get_or_create_slot(2, 128, for_graph=False, unroll=4)
        eng._init_kv_mask_for_prefill(slot, 16)
        slot.token_ids[:, 0].copy_(first_tok)
        slot.pos_index.fill_(16)
        slot.step_idx.fill_(1)
        slot.out_buf[:, 0].copy_(first_tok)
        for _ in range(3):  # 3 * 4 = 12 steps -> 13 total tokens
            _ = eng._run_in_graph_steps(slot, kv_window=128)
        self.assertTrue(torch.equal(res_classic.output_ids, slot.out_buf[:, :13]))
        self.assertEqual(int(slot.pos_index.item()), 16 + 12)
        self.assertEqual(int(slot.step_idx.item()), 1 + 12)

    def test_lossless_ngram_speculative_decoding_bit_identical_to_greedy(self):
        """N-gram Speculative Decoding MUST match standard greedy decode 100% bit-for-bit!"""
        cfg_base = EngineConfig(
            model_dir="mock", max_batch_size=1, max_seq_len=128,
            dtype=torch.float32, use_aclgraph=False, quant="bf16", spec_decode="off",
        )
        cfg_spec = EngineConfig(
            model_dir="mock", max_batch_size=1, max_seq_len=128,
            dtype=torch.float32, use_aclgraph=False, quant="bf16", spec_decode="ngram", spec_k=4,
        )
        eng_base = SpecializedEngine(cfg_base, self.ctx, model_cfg=self.cfg, load_weights=False, verbose=False)
        eng_spec = SpecializedEngine(cfg_spec, self.ctx, model_cfg=self.cfg, load_weights=False, verbose=False)
        _init_random_model_weights(eng_base.model, seed=555)
        eng_spec.model.load_state_dict(eng_base.model.state_dict())

        # Repetitive prompt that triggers multiple N-gram draft matches + partial/full rejections!
        pattern = [10, 20, 30, 40, 50, 10, 20, 30, 40, 50, 11, 22, 33, 10, 20, 30]
        prompt = torch.tensor([pattern], dtype=torch.int64)
        res_base = eng_base.generate(prompt, max_new_tokens=20, stop_on_eos=False)
        res_spec = eng_spec.generate(prompt, max_new_tokens=20, stop_on_eos=False)
        self.assertTrue(
            torch.equal(res_base.output_ids, res_spec.output_ids),
            f"Speculative decode diverged from exact greedy!\nbase={res_base.output_ids}\nspec={res_spec.output_ids}",
        )

    def test_moe_layout_nk_exact_parity_bf16_and_w8a8(self):
        """Zero-stride [E,N,K] MoE layout must match [E,K,N] 100% identically in both BF16 and W8A8!"""
        for quant in ("bf16", "w8a8"):
            m_kn = Qwen3MoEModel(
                self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
                quant=quant, moe_layout="kn", enable_cross_layer_fusion=(quant == "w8a8"),
            )
            m_nk = Qwen3MoEModel(
                self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
                quant=quant, moe_layout="nk", enable_cross_layer_fusion=(quant == "w8a8"),
            )
            _init_random_model_weights(m_kn, seed=901 if quant == "bf16" else 902)
            with torch.no_grad():
                _clone_w8a8_model_state(m_kn, m_nk)
                for l_kn, l_nk in zip(m_kn.layers, m_nk.layers):
                    if quant == "w8a8":
                        l_nk.moe.w_gate_up_i8.copy_(l_kn.moe.w_gate_up_i8.transpose(1, 2).contiguous())
                        l_nk.moe.w_down_i8.copy_(l_kn.moe.w_down_i8.transpose(1, 2).contiguous())
                    else:
                        l_nk.moe.w_gate_up.copy_(l_kn.moe.w_gate_up.transpose(1, 2).contiguous())
                        l_nk.moe.w_down.copy_(l_kn.moe.w_down.transpose(1, 2).contiguous())

            torch.manual_seed(909)
            prompt = torch.randint(1, 200, (2, 12), dtype=torch.int64)
            kv_kn = StaticKVCache(self.cfg.num_hidden_layers, 2, 2, 128, 32, torch.float32, torch.device("cpu"))
            kv_nk = StaticKVCache(self.cfg.num_hidden_layers, 2, 2, 128, 32, torch.float32, torch.device("cpu"))
            lg_p_kn = m_kn.forward_prefill(prompt, kv_kn, start_pos=0, return_logits=True)
            lg_p_nk = m_nk.forward_prefill(prompt, kv_nk, start_pos=0, return_logits=True)
            self.assertLess((lg_p_kn - lg_p_nk).abs().max().item(), 1e-4, f"NK prefill mismatch ({quant})")

            mask_bool = torch.ones((1, 1, 1, 128), dtype=torch.bool)
            mask_bool[:, :, :, :13].fill_(False)
            mask_f32 = torch.full((1, 1, 1, 128), -1e4, dtype=torch.float32)
            mask_f32[:, :, :, :13].zero_()
            tok = lg_p_kn.argmax(dim=-1, keepdim=True)
            pos_t = torch.tensor([12], dtype=torch.int64)
            lg_d_kn = m_kn.forward_decode(tok, kv_kn, pos_t, mask_bool, mask_f32, return_logits=True)
            lg_d_nk = m_nk.forward_decode(tok, kv_nk, pos_t, mask_bool, mask_f32, return_logits=True)
            self.assertLess((lg_d_kn - lg_d_nk).abs().max().item(), 1e-4, f"NK decode mismatch ({quant})")

    def test_lm_head_w8a8_fidelity(self):
        """W8A8 LM Head must preserve >0.999 logit CosSim and exact top-1 on clear winners."""
        m_bf = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", moe_layout="nk", lm_head_quant="bf16", enable_cross_layer_fusion=True,
        )
        m_lm = Qwen3MoEModel(
            self.cfg, self.ctx, max_seq_len=128, dtype=torch.float32,
            quant="w8a8", moe_layout="nk", lm_head_quant="w8a8", enable_cross_layer_fusion=True,
        )
        _init_random_model_weights(m_bf, seed=1010)
        with torch.no_grad():
            _clone_w8a8_model_state(m_bf, m_lm)
            lm_i8, lm_sc = _quantize_nk_to_nk_int8(m_bf.lm_head_weight)
            m_lm.lm_head_i8.copy_(lm_i8)
            m_lm.lm_head_scale.copy_(lm_sc)
        h = torch.randn((2, self.cfg.hidden_size), dtype=torch.float32)
        lg_bf = m_bf._lm_head_full_logits(h)
        lg_i8 = m_lm._lm_head_full_logits(h)
        cos = torch.nn.functional.cosine_similarity(lg_bf, lg_i8, dim=-1).min().item()
        self.assertGreater(cos, 0.999, f"W8A8 LM Head CosSim too low: {cos}")
        self.assertTrue(torch.equal(m_bf._lm_head_greedy(h), m_lm._lm_head_greedy(h)))

    def test_static_ascend_c_syntax_and_sync_hygiene_audit(self):
        """Static audit of all Scenario-1 V2 Ascend C kernels: balanced braces, SetFlag/WaitFlag, zero __host__ lambdas, 24-op exports."""
        kernel_files = [
            ROOT / "csrc/FusedAddRmsNormDynQuant/question/op_kernel/fused_add_rms_norm_dyn_quant.cpp",
            ROOT / "csrc/FusedDequantGatherAddRmsNorm/question/op_kernel/fused_dequant_gather_add_rms_norm.cpp",
            ROOT / "csrc/FusedQkNormRopeKvScatter/question/op_kernel/fused_qk_norm_rope_kv_scatter.cpp",
            ROOT / "csrc/DenseCubeGemvInt8/question/op_kernel/dense_cube_gemv_int8.cpp",
            ROOT / "csrc/FusedDequantQkNormRopeKvScatter/question/op_kernel/fused_dequant_qk_norm_rope_kv_scatter.cpp",
            ROOT / "csrc/FusedDequantAddRmsNormDynQuant/question/op_kernel/fused_dequant_add_rms_norm_dyn_quant.cpp",
            ROOT / "csrc/IndexedCubeGemvInt8Nk/question/op_kernel/indexed_cube_gemv_int8_nk.cpp",
            ROOT / "csrc/CompactGroupedCubeGemmInt8Nk/question/op_kernel/compact_grouped_cube_gemm_int8_nk.cpp",
            ROOT / "csrc/IndexedCubeGemvBf16Nk/question/op_kernel/indexed_cube_gemv_bf16_nk.cpp",
            ROOT / "csrc/FusedRouterGemvTopk/question/op_kernel/fused_router_gemv_topk.cpp",
            ROOT / "csrc/FusedDequantArgmax/question/op_kernel/fused_dequant_argmax.cpp",
            ROOT / "csrc/IndexedCubeGemvInt8/question/op_host/indexed_cube_gemv_int8.cpp",
            ROOT / "csrc/IndexedCubeGemv/question/op_host/indexed_cube_gemv.cpp",
            ROOT / "csrc/FusedAddRmsNormDynQuant/question/op_host/fused_add_rms_norm_dyn_quant.cpp",
            ROOT / "csrc/FusedDequantGatherAddRmsNorm/question/op_host/fused_dequant_gather_add_rms_norm.cpp",
            ROOT / "csrc/DenseCubeGemvInt8/question/op_host/dense_cube_gemv_int8.cpp",
            ROOT / "csrc/FusedDequantQkNormRopeKvScatter/question/op_host/fused_dequant_qk_norm_rope_kv_scatter.cpp",
            ROOT / "csrc/FusedDequantAddRmsNormDynQuant/question/op_host/fused_dequant_add_rms_norm_dyn_quant.cpp",
            ROOT / "csrc/IndexedCubeGemvInt8Nk/question/op_host/indexed_cube_gemv_int8_nk.cpp",
            ROOT / "csrc/CompactGroupedCubeGemmInt8Nk/question/op_host/compact_grouped_cube_gemm_int8_nk.cpp",
            ROOT / "csrc/IndexedCubeGemvBf16Nk/question/op_host/indexed_cube_gemv_bf16_nk.cpp",
            ROOT / "csrc/FusedRouterGemvTopk/question/op_host/fused_router_gemv_topk.cpp",
            ROOT / "csrc/FusedDequantArgmax/question/op_host/fused_dequant_argmax.cpp",
        ]
        for path in kernel_files:
            src = path.read_text(encoding="utf-8")
            self.assertEqual(src.count("{"), src.count("}"), f"Unbalanced braces in {path}")
            self.assertEqual(src.count("("), src.count(")"), f"Unbalanced parens in {path}")
            if "op_kernel" in str(path):
                self.assertIn("KERNEL_TASK_TYPE_DEFAULT", src, f"Missing KERNEL_TASK_TYPE_DEFAULT in {path}")
                # bisheng defaults C++ lambdas inside __aicore__ to __host__ -> strictly forbid!
                self.assertIsNone(
                    re.search(r"\[[&=,\s]*\]\s*\(", src),
                    f"Forbidden C++ lambda in __aicore__ kernel {path}!",
                )
                # Every SetFlag<HardEvent::X>(ev) must have matching WaitFlag<HardEvent::X>(ev)
                sets = re.findall(r"SetFlag<HardEvent::(\w+)>\((\w+)\)", src)
                waits = re.findall(r"WaitFlag<HardEvent::(\w+)>\((\w+)\)", src)
                self.assertEqual(sorted(sets), sorted(waits), f"Unpaired SetFlag/WaitFlag in {path}")
                # Multi-iteration MTE3 hygiene check on AIV fused norm kernels
                if "AddRmsNorm" in str(path):
                    self.assertIn("HardEvent::MTE3_V", src)
                    self.assertIn("HardEvent::MTE3_S", src)
                    self.assertIn("HardEvent::V_MTE2", src)
            else:
                self.assertIn("OP_ADD(", src, f"Missing OP_ADD in {path}")
                self.assertIn("REGISTER_TILING_DATA_CLASS(", src, f"Missing REGISTER_TILING_DATA_CLASS in {path}")

        # Combined pybind.cpp on op #24 must export ALL 24 ops
        pybind24 = (ROOT / "csrc/FusedDequantArgmax/validation/pybind.cpp").read_text(encoding="utf-8")
        exported = re.findall(r'm\.def\("(\w+)"', pybind24)
        self.assertEqual(len(exported), 24, f"Expected 24 exported ops, found {len(exported)}: {exported}")
        for req in (
            "fused_add_rms_norm_dyn_quant",
            "fused_dequant_gather_add_rms_norm",
            "dense_cube_gemv_int8",
            "fused_dequant_qk_norm_rope_kv_scatter",
            "fused_dequant_add_rms_norm_dyn_quant",
            "indexed_cube_gemv_int8_nk",
            "compact_grouped_cube_gemm_int8_nk",
            "indexed_cube_gemv_bf16_nk",
            "fused_router_gemv_topk",
            "fused_dequant_argmax",
        ):
            self.assertIn(req, exported)


if __name__ == "__main__":
    unittest.main()
