"""Comprehensive unit & end-to-end tests for hw_opt_framework (L0-L5 + S0-S7 + G0-G6)."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path

from hw_opt_framework.cli import main as cli_main
from hw_opt_framework.gate_validator import diagnose_bottleneck, validate_gate
from hw_opt_framework.l0_modeler import (
    MODEL_PRESETS,
    TOPO_PRESET_TEXTS,
    comm_time_us,
    compute_capacity_roofline,
    compute_op_timing,
    parse_npu_smi_topo,
    run_l0_probe,
)
from hw_opt_framework.l1_l5_planner import (
    PRECISION_PRESETS,
    build_precision_ring_dag_s2,
    check_vendor_quant_shape_cliffs,
    plan_parallelism_s1,
    run_s1_s2_planning,
)
from hw_opt_framework.l3_fusion_search import (
    _check_and_cost_subgraph,
    is_convex_subgraph,
    run_l3_search,
    search_periodic_ring_fusion,
)
from hw_opt_framework.l4_bucketing import (
    build_scenario_distribution,
    run_l4_planning,
)
from hw_opt_framework.kv_cache_planner import (
    KVCacheWorkloadConfig,
    evaluate_kv_cache_and_radix_tree,
)
from hw_opt_framework.schemas import HardwareSpec, PrecisionSpec, load_json, save_json
from hw_opt_framework.spec_decode import SpecDecodeConfig, evaluate_speculative_decoding
from hw_opt_framework.technique_registry import (
    DEFAULT_REGISTRY,
    TechniqueCard,
    TechniqueRegistry,
    run_technique_matrix_planning,
)


class TestL0Modeler(unittest.TestCase):
    def test_l0_1_three_stage_tile_pipeline_limits(self):
        hw = HardwareSpec(hbm_bw_gbs=1000.0, cube_bf16_tflops=100.0, vec_fp32_tflops=10.0)
        # Choose inputs giving exact T_mem=10us, T_cube=20us, T_vec=5us
        q_bytes = 10 * 1000 * 1000  # 10 MB @ 1000 GB/s = 10 us
        cube_flops = 20 * 100 * 1e6  # 20 us @ 100 TFLOPS
        vec_flops = 5 * 10 * 1e6  # 5 us @ 10 TFLOPS

        # K_tile = 1 -> exact serial sum = 35 us
        t1, tm, tc, tv, bound = compute_op_timing(q_bytes, cube_flops, vec_flops, k_tile=1, hw=hw)
        self.assertAlmostEqual(tm, 10.0, places=5)
        self.assertAlmostEqual(tc, 20.0, places=5)
        self.assertAlmostEqual(tv, 5.0, places=5)
        self.assertAlmostEqual(t1, 35.0, places=5)
        self.assertEqual(bound, "cube")

        # K_tile = 5 -> max(20) + (10 + 5) / 5 = 23 us
        t5, *_ = compute_op_timing(q_bytes, cube_flops, vec_flops, k_tile=5, hw=hw)
        self.assertAlmostEqual(t5, 23.0, places=5)

        # Large K_tile -> converges to max(T_mem, T_cube, T_vec) = 20 us
        t_inf, *_ = compute_op_timing(q_bytes, cube_flops, vec_flops, k_tile=100000, hw=hw)
        self.assertAlmostEqual(t_inf, 20.0, places=3)

    def test_l0_4_parse_real_npu_smi_topo_2x2_and_3x1(self):
        topo_2x2 = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_4card_2x2"])
        self.assertEqual(topo_2x2.num_devices, 4)
        self.assertEqual(topo_2x2.hccs_islands, [["NPU3", "NPU5"], ["NPU12", "NPU14"]])
        self.assertFalse(topo_2x2.is_asymmetric)
        self.assertEqual(topo_2x2.link_matrix["NPU3"]["NPU12"], "SYS")
        self.assertEqual(topo_2x2.link_matrix["NPU5"]["NPU12"], "PHB")

        topo_3x1 = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_4card_3x1"])
        self.assertEqual(topo_3x1.hccs_islands, [["NPU1", "NPU2", "NPU5"], ["NPU14"]])
        self.assertTrue(topo_3x1.is_asymmetric)

    def test_l0_4_comm_zero_when_group_size_1(self):
        hw = HardwareSpec()
        self.assertEqual(comm_time_us(1024 * 1024, "allreduce", 1, "HCCS", hw), 0.0)
        t_hccs = comm_time_us(65536, "allreduce", 2, "HCCS", hw)
        t_sys = comm_time_us(65536, "allreduce", 2, "SYS", hw)
        self.assertGreater(t_sys, t_hccs * 5.0)

    def test_l0_3_capacity_qwen3_30b_bf16_vs_w8a8(self):
        hw = HardwareSpec()
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        cap_bf16_tp1 = compute_capacity_roofline(model, PRECISION_PRESETS["bf16"], hw, tp=1)
        cap_w8a8_tp1 = compute_capacity_roofline(model, PRECISION_PRESETS["w8a8"], hw, tp=1)
        cap_bf16_tp2 = compute_capacity_roofline(model, PRECISION_PRESETS["bf16"], hw, tp=2)

        # BF16 TP=1 (~58 GB weights) cannot fit safely on 60.96 GB 910B2C; W8A8 TP=1 and BF16 TP=2 fit!
        self.assertGreater(cap_bf16_tp1["weight_hbm_fraction"], 0.92)
        self.assertLess(cap_w8a8_tp1["weight_hbm_fraction"], 0.65)
        self.assertLess(cap_bf16_tp2["weight_hbm_fraction"], 0.65)


class TestS1S2S3S4Pipeline(unittest.TestCase):
    def test_s1_prefers_dp4_w8a8_and_dp2_tp2_bf16_and_flags_3x1(self):
        hw = HardwareSpec()
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        topo_2x2 = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_4card_2x2"])
        topo_3x1 = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_4card_3x1"])

        # W8A8 on 2+2 -> DP=4 x TP=1 (DP-first zero comm!)
        plan_w8a8 = plan_parallelism_s1(hw, topo_2x2, model, PRECISION_PRESETS["w8a8"])
        self.assertEqual((plan_w8a8.dp, plan_w8a8.tp, plan_w8a8.pp), (4, 1, 1))
        self.assertFalse(plan_w8a8.crosses_slow_link)
        self.assertEqual(plan_w8a8.hccl_base_ports, [60000, 60100, 60200, 60300])

        # BF16 on 2+2 -> DP=2 x TP=2 strictly inside HCCS islands!
        plan_bf16 = plan_parallelism_s1(hw, topo_2x2, model, PRECISION_PRESETS["bf16"])
        self.assertEqual((plan_bf16.dp, plan_bf16.tp, plan_bf16.pp), (2, 2, 1))
        self.assertFalse(plan_bf16.crosses_slow_link)
        self.assertEqual(plan_bf16.intra_group_worst_link, "HCCS")

        # BF16 on 3+1 asymmetric topo -> forcing DP=2xTP=2 MUST flag slow-link crossing!
        plan_3x1_forced = plan_parallelism_s1(
            hw, topo_3x1, model, PRECISION_PRESETS["bf16"], force_dp=2, force_tp=2
        )
        self.assertTrue(plan_3x1_forced.crosses_slow_link)
        self.assertTrue(any("slow link" in w.lower() for w in plan_3x1_forced.warnings))

    def test_l1_3_vendor_shape_cliff_detection(self):
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        bad_prec = PrecisionSpec(name="bad_lm_int8", lm_head_bits=8, router_norm_bits=8)
        cliffs = check_vendor_quant_shape_cliffs(model, bad_prec, tp=1)
        self.assertTrue(any("65535" in c for c in cliffs))
        self.assertTrue(any("router" in c.lower() for c in cliffs))

    def test_l3_periodic_ring_cross_layer_fusion_w8a8_and_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Case 1: W8A8 DP=4 (TP=1) -> must discover cross-layer fusion across Tail -> Head!
            d_w8 = Path(tmp) / "w8a8"
            run_l0_probe(d_w8, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d_w8, precision_name="w8a8", batch_local=16, seq_len=1280)
            res_w8 = run_l3_search(d_w8)

            st = res_w8["search_stats"]
            m = res_w8["metrics"]
            # Candidate pool stays compact (~dozens to ~hundreds)
            self.assertGreaterEqual(st["legal_pruned_subgraphs"], 20)
            self.assertLessEqual(st["legal_pruned_subgraphs"], 150)
            # Must fuse across layer boundary (moe_weighted_sum -> residual_add_1 -> input_rmsnorm -> ...)
            self.assertGreaterEqual(len(st["cross_layer_boundary_fusions"]), 1)
            # Must strictly save DRAM traffic & reduce kernel launches
            self.assertGreater(m["layer_dram_saved_bytes"], 0)
            self.assertLess(st["fused_kernel_launches_per_layer"], st["unfused_kernel_launches_per_layer"])
            self.assertTrue(validate_gate(d_w8, "G0").passed)
            self.assertTrue(validate_gate(d_w8, "G1").passed)
            self.assertTrue(validate_gate(d_w8, "G2").passed)

            # Case 2: BF16 DP=2 x TP=2 -> AllReduce barrier separates tail, still reduces DRAM & passes G2
            d_bf16 = Path(tmp) / "bf16"
            run_l0_probe(d_bf16, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d_bf16, precision_name="bf16", batch_local=16, seq_len=1024)
            res_bf16 = run_l3_search(d_bf16)
            self.assertGreater(res_bf16["metrics"]["layer_dram_saved_bytes"], 0)
            self.assertTrue(validate_gate(d_bf16, "G1").passed)
            self.assertTrue(validate_gate(d_bf16, "G2").passed)

    def test_l3_true_dag_convexity_nsplit_pruning_and_latency_first_dp(self):
        hw = HardwareSpec()
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_1card"])
        prec = PrecisionSpec(
            name="w8a8",
            attn_weight_bits=8,
            attn_act_bits=8,
            moe_weight_bits=8,
            moe_act_bits=8,
            lm_head_bits=8,
        )
        par = plan_parallelism_s1(hw, topo, model, prec, force_dp=1, force_tp=1)
        nodes_b1, _ = build_precision_ring_dag_s2(
            model, prec, par, hw, batch_local=1, seq_len=1088, phase="decode"
        )
        idx = {n.name: n.op_id for n in nodes_b1}

        # 1) True multi-branch DAG convexity: non-convex bypass shortcuts MUST be rejected!
        self.assertFalse(is_convex_subgraph([idx["qk_norm"], idx["kv_scatter"]], nodes_b1))
        self.assertFalse(is_convex_subgraph([idx["qkv_dequant"], idx["kv_scatter"]], nodes_b1))
        self.assertFalse(is_convex_subgraph([idx["residual_add_1"], idx["residual_add_2"]], nodes_b1))
        # While valid branched subgraphs (#18 QKV+QKNorm+RoPE+KVScatter, #19 ODeq+Add2+PostNorm+MoeQuant) pass:
        self.assertTrue(
            is_convex_subgraph(
                [idx["qkv_dequant"], idx["qk_norm"], idx["rope"], idx["kv_scatter"]], nodes_b1
            )
        )
        self.assertTrue(
            is_convex_subgraph(
                [
                    idx["o_dequant"],
                    idx["residual_add_2"],
                    idx["post_attn_rmsnorm"],
                    idx["moe_in_dyn_quant"],
                ],
                nodes_b1,
            )
        )

        # 2) 910B2C N-split GEMM -> full-row reduction (RMSNorm / Per-Token DynQuant) MUST be pruned!
        bad_o_norm = _check_and_cost_subgraph(
            [idx["o_proj"], idx["o_dequant"], idx["residual_add_2"], idx["post_attn_rmsnorm"]],
            nodes_b1,
            hw,
            tp=1,
            comm_link="X",
            allow_cv_mix_epilogue=True,
        )
        self.assertIsNone(bad_o_norm)
        bad_gu_quant = _check_and_cost_subgraph(
            [
                idx["moe_gate_up_proj"],
                idx["moe_dequant_gate_up"],
                idx["moe_swiglu"],
                idx["moe_mid_dyn_quant"],
            ],
            nodes_b1,
            hw,
            tp=1,
            comm_link="X",
            allow_cv_mix_epilogue=True,
        )
        self.assertIsNone(bad_gu_quant)

        # Whereas N-split GEMM -> head-wise epilogue (QKV + #18) IS physically legal via L2 workspace:
        legal_qkv_cv = _check_and_cost_subgraph(
            [idx["qkv_proj"], idx["qkv_dequant"], idx["qk_norm"], idx["rope"], idx["kv_scatter"]],
            nodes_b1,
            hw,
            tp=1,
            comm_link="X",
            allow_cv_mix_epilogue=True,
        )
        self.assertIsNotNone(legal_qkv_cv)
        self.assertEqual(legal_qkv_cv.sram_kind, "L1+UB_via_L2")
        self.assertGreater(legal_qkv_cv.cv_mix_sync_us, 0.0)

        # 3) Latency-first Order-Ideal DP at B=1 discovers dual-output #19 AND rejects tiny-byte CV_MIX
        # because 910B2C FFTS+ L2 sync (1.5us) > 1.2us launch + 40KiB HBM saved, while adopting CV_MIX at B=32!
        res_b1 = search_periodic_ring_fusion(nodes_b1, hw, tp=1, allow_cv_mix_epilogue=True)
        multi_b1 = res_b1["search_stats"]["multi_op_fusions"]
        self.assertIn(
            ["o_dequant", "residual_add_2", "post_attn_rmsnorm", "moe_in_dyn_quant"],
            multi_b1,
        )
        self.assertFalse(
            any(g["unit"] == "CV_MIX" for g in res_b1["selected_fused_subgraphs"])
        )

        nodes_b32, _ = build_precision_ring_dag_s2(
            model, prec, par, hw, batch_local=32, seq_len=1088, phase="decode"
        )
        res_b32 = search_periodic_ring_fusion(nodes_b32, hw, tp=1, allow_cv_mix_epilogue=True)
        self.assertTrue(
            any(g["unit"] == "CV_MIX" for g in res_b32["selected_fused_subgraphs"])
        )

    def test_l4_2_varlen_regret_and_joint_dp_buckets(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "rl"
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="bf16", batch_local=16, seq_len=1024)
            run_l3_search(d)
            cfg = run_l4_planning(d, scenario="rl_rollout", max_batch=32, max_variants=2)

            bp = cfg["bucketing_plan"]
            self.assertLessEqual(len(bp["optimal_buckets"]), 7)
            self.assertEqual(bp["optimal_buckets"][-1], 32)
            self.assertLess(bp["expected_pad_waste_pct"], 15.0)
            self.assertTrue(validate_gate(d, "G4").passed)

            # Long-context scenario must pick SplitKV_FlashDecoding as dominant attention variant
            samples_lc = build_scenario_distribution("long_context", max_batch=16)
            self.assertAlmostEqual(sum(s.prob for s in samples_lc), 1.0, places=6)
            cfg_lc = run_l4_planning(d, scenario="long_context", max_batch=16, max_variants=2)
            attn_mass = cfg_lc["varlen_variant_selection"]["decode_attention"]["winner_probability_mass"]
            self.assertGreater(attn_mass.get("SplitKV_FlashDecoding", 0.0), 0.7)


class TestGatesAndDiagnosisRouter(unittest.TestCase):
    def test_all_diagnosis_branches_and_g3_g5_gates(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp) / "diag"
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=16, seq_len=1280)
            p3 = run_l3_search(d)
            q_ref = p3["metrics"]["full_model_dram_gb_fused_ref"]

            # G3 fail -> pass
            save_json(
                d / "04_kernel_bench.json",
                {
                    "kernels": [
                        {
                            "name": "FusedDequantSwigluDynQuant",
                            "cossim": 0.999,
                            "boundary_multi_iter_stress_pass": False,
                            "zero_d2h_sync": True,
                            "speedup_vs_vendor": 1.8,
                        }
                    ]
                },
            )
            g3_fail = validate_gate(d, "G3")
            self.assertFalse(g3_fail.passed)
            self.assertEqual(g3_fail.rollback_target, "S5")

            save_json(
                d / "04_kernel_bench.json",
                {
                    "kernels": [
                        {
                            "name": "FusedDequantSwigluDynQuant",
                            "cossim": 0.999,
                            "boundary_multi_iter_stress_pass": True,
                            "zero_d2h_sync": True,
                            "speedup_vs_vendor": 1.8,
                        }
                    ]
                },
            )
            self.assertTrue(validate_gate(d, "G3").passed)

            # Helper to write 06_e2e_audit_report.json and test every branch of G6 Diagnosis Router
            def run_case(tel_overrides, mc_overrides=None, sla_overrides=None):
                rep = {
                    "fairness_audit": {
                        "both_engines_real_weights": True,
                        "same_workload_and_protocol": True,
                    },
                    "multi_card_metrics": {
                        "replica_load_imbalance_pct": 4.0,
                        "zero_cross_dp_lockstep": True,
                        **(mc_overrides or {}),
                    },
                    "sla_check": {
                        "ttft_met": True,
                        "tpot_met": True,
                        **(sla_overrides or {}),
                    },
                    "telemetry": {
                        "comm_and_replica_idle_pct": 2.0,
                        "host_bubble_pct": 4.0,
                        "pad_waste_pct": 5.0,
                        "straggler_tail_pct": 3.0,
                        "msprof_actual_dram_gb_per_step": q_ref * 1.04,
                        "effective_hbm_bw_util_pct": 82.0,
                        "effective_compute_util_pct": 70.0,
                        "is_compute_bound": False,
                        **tel_overrides,
                    },
                }
                save_json(d / "06_e2e_audit_report.json", rep)
                return diagnose_bottleneck(d)

            # Branch 1a: L5.1/L5.2 comm overhead
            r1 = run_case({"comm_and_replica_idle_pct": 24.0})
            self.assertFalse(r1.converged)
            self.assertEqual(r1.rollback_node, "S1")

            # Branch 1b: L5.3 replica imbalance
            r1b = run_case({}, mc_overrides={"replica_load_imbalance_pct": 22.0})
            self.assertFalse(r1b.converged)
            self.assertEqual(r1b.rollback_node, "S7")

            # Branch 2: L4 PadWaste / Host bubble
            r2 = run_case({"pad_waste_pct": 28.0})
            self.assertEqual(r2.rollback_node, "S6")

            # Branch 3: L3 excess DRAM traffic
            r3 = run_case({"msprof_actual_dram_gb_per_step": q_ref * 1.35})
            self.assertEqual(r3.rollback_node, "S3")

            # Branch 4: L2 low HBM BW util
            r4 = run_case({"effective_hbm_bw_util_pct": 52.0})
            self.assertEqual(r4.rollback_node, "S5")

            # Branch 5: Near SOL yet SLA unmet -> L1 / MTP
            r5 = run_case({}, sla_overrides={"tpot_met": False})
            self.assertEqual(r5.rollback_node, "S2")

            # Branch 6: Converged!
            r6 = run_case({})
            self.assertTrue(r6.converged)
            self.assertTrue(validate_gate(d, "G5").passed)
            self.assertTrue(validate_gate(d, "G6").passed)

    def test_cli_run_demo_exit_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            rc = cli_main(
                [
                    "run-demo",
                    "--out-dir",
                    tmp,
                    "--model-preset",
                    "qwen3-30b-a3b",
                    "--topo-preset",
                    "910b2c_4card_2x2",
                    "--precision",
                    "w8a8",
                    "--batch-local",
                    "16",
                    "--seq-len",
                    "1280",
                    "--scenario",
                    "enterprise",
                ]
            )
            self.assertEqual(rc, 0)


class TestSpeculativeDecodingSwitch(unittest.TestCase):
    def test_dense_low_batch_auto_enables_and_replicates_draft(self):
        hw = HardwareSpec()
        model = MODEL_PRESETS["llama3-70b-dense"]
        topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_8card_full"])
        prec = PRECISION_PRESETS["w8a8"]
        plan = plan_parallelism_s1(hw, topo, model, prec, target_batch_local=2)
        self.assertGreaterEqual(plan.tp, 2)

        sd = evaluate_speculative_decoding(
            hw=hw,
            model=model,
            precision=prec,
            parallel=plan,
            batch_local=2,
            seq_len=2048,
            cfg=SpecDecodeConfig(
                mode="auto", draft_source="draft_model", accept_rate=0.75, draft_params_b=1.0
            ),
        )
        self.assertTrue(sd["should_enable"])
        self.assertTrue(sd["active"])
        self.assertGreater(sd["predicted_speedup"], 1.5)
        self.assertGreater(sd["optimal_k"], 0)
        reopt = sd["deployment_reoptimization_plan"]
        self.assertEqual(
            reopt["L5_multi_card_deployment"]["draft_placement"]["placement"],
            "replicated_tp1_zero_comm",
        )

    def test_sparse_moe_low_accept_chat_auto_disables_and_forced_on_fails_g4(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=1, seq_len=1024)
            run_l3_search(d)

            # Auto mode with open-chat draft_model (alpha=0.55) on sparse MoE B=1 -> auto OFF due to expert expansion!
            cfg_auto = run_l4_planning(
                d,
                scenario="low_batch",
                max_batch=8,
                spec_cfg=SpecDecodeConfig(
                    mode="auto", draft_source="draft_model", accept_rate=0.55, draft_params_b=0.6
                ),
            )
            sd_auto = cfg_auto["speculative_decoding"]
            self.assertFalse(sd_auto["should_enable"])
            self.assertFalse(sd_auto["active"])
            self.assertIn("MoE Expert Expansion", sd_auto["decision_reason"])
            self.assertTrue(validate_gate(d, "G4").passed)

            # Forcing mode="on" in a negative-speedup regime (speedup < 1.0) MUST fail G4!
            cfg_forced = run_l4_planning(
                d,
                scenario="low_batch",
                max_batch=8,
                spec_cfg=SpecDecodeConfig(
                    mode="on", draft_source="draft_model", accept_rate=0.45, draft_params_b=1.5
                ),
            )
            self.assertTrue(cfg_forced["speculative_decoding"]["active"])
            self.assertLess(cfg_forced["speculative_decoding"]["predicted_speedup"], 1.0)
            g4 = validate_gate(d, "G4")
            self.assertFalse(g4.passed)
            self.assertEqual(g4.rollback_target, "S6")

    def test_sparse_moe_high_accept_code_enables_with_bucket_promotion_and_bypass(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=4, seq_len=2048)
            run_l3_search(d)

            cfg = run_l4_planning(
                d,
                scenario="enterprise",
                max_batch=32,
                spec_cfg=SpecDecodeConfig(
                    mode="auto", draft_source="ngram_lookup", accept_rate=0.85
                ),
            )
            sd = cfg["speculative_decoding"]
            self.assertTrue(sd["should_enable"])
            self.assertTrue(sd["active"])
            self.assertGreater(sd["predicted_speedup"], 1.3)
            self.assertTrue(validate_gate(d, "G4").passed)

            bindings = cfg["bucketing_plan"]["bucket_bindings"]
            # Small bucket B=1 uses SD & upgrades Attention to MultiQuery_Verify_Attn + promotes MoE kernel
            b1 = next(b for b in bindings if b["bucket_batch"] == 1)
            self.assertTrue(b1["spec_decode_active"])
            self.assertIn("MultiQuery_Verify_Attn", b1["bound_attn_variant"])
            self.assertGreater(b1["effective_tokens_per_step"], 1)


class TestKVCacheAndTechniqueRegistry(unittest.TestCase):
    def test_exact_architecture_invariant_blocks_architecture_mutation(self):
        reg = TechniqueRegistry()
        with self.assertRaises(ValueError):
            reg.register(
                TechniqueCard(
                    tech_id="sparse_attention_approx",
                    name="Approximate Sparse Attention",
                    axis="Q_kv",
                    semantics="exact_lossless",
                    modifies_model_architecture=True,
                )
            )

    def test_paged_attention_contiguous_vs_radix_and_thrashing_guard(self):
        hw = HardwareSpec()
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_4card_2x2"])
        prec = PRECISION_PRESETS["w8a8"]
        plan = plan_parallelism_s1(hw, topo, model, prec, target_batch_local=2)

        # Case 1: Low-batch fixed-length, no prefix sharing -> Contiguous KV wins
        ev_contig = evaluate_kv_cache_and_radix_tree(
            hw, model, prec, plan, batch_local=2,
            cfg=KVCacheWorkloadConfig(mean_seq_len=1024, max_seq_len=1024, prefix_hit_ratio=0.0),
        )
        self.assertFalse(ev_contig["use_paged_attention"])
        self.assertEqual(ev_contig["prefix_reuse_mode"], "off")

        # Case 2: High cross-request prefix hit (65%) -> Radix Tree + PagedAttention (910B2C block_size>=64)
        ev_radix = evaluate_kv_cache_and_radix_tree(
            hw, model, prec, plan, batch_local=16,
            cfg=KVCacheWorkloadConfig(mean_seq_len=2048, max_seq_len=4096, prefix_hit_ratio=0.65),
        )
        self.assertTrue(ev_radix["use_paged_attention"])
        self.assertIn(ev_radix["optimal_block_size"], (64, 128))
        self.assertEqual(ev_radix["prefix_reuse_mode"], "radix_tree")
        self.assertGreater(ev_radix["predicted_prefill_ttft_speedup"], 2.0)
        self.assertIn("L5_dp_routing", ev_radix["cascade_reoptimization"])

        # Case 3: Huge prefix working set exceeding 60% KV HBM -> Thrashing Guard disables Radix Tree
        ev_thrash = evaluate_kv_cache_and_radix_tree(
            hw, model, prec, plan, batch_local=16,
            cfg=KVCacheWorkloadConfig(
                mean_seq_len=2048,
                max_seq_len=4096,
                prefix_hit_ratio=0.65,
                prefix_working_set_tokens=500_000,
            ),
        )
        self.assertFalse(ev_thrash["fits_no_thrash"])
        self.assertEqual(ev_thrash["prefix_reuse_mode"], "off")
        self.assertIn("Thrashing", ev_thrash["prefix_reason"])

    def test_full_25_technique_matrix_across_scenarios_and_plugin_extensibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Scenario A: Enterprise multi-turn high prefix hit -> RadixTree + Paged + RadixAware DP Routing
            d_ent = Path(tmp) / "ent"
            run_l0_probe(d_ent, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d_ent, precision_name="w8a8", batch_local=16, seq_len=2048, max_seq_len=4096)
            tm_ent = run_technique_matrix_planning(
                d_ent,
                scenario="enterprise",
                kv_cfg=KVCacheWorkloadConfig(mean_seq_len=2048, max_seq_len=4096, prefix_hit_ratio=0.65),
            )
            self.assertEqual(tm_ent["total_registered_techniques"], 25)
            self.assertEqual(len(tm_ent["unresolved_violations"]), 0)
            self.assertIn("prefill_radix_tree", tm_ent["adopted_ids"])
            self.assertIn("paged_attention", tm_ent["adopted_ids"])
            self.assertIn("radix_aware_dp_routing", tm_ent["adopted_ids"])
            self.assertNotIn("contiguous_kv_layout", tm_ent["adopted_ids"])
            self.assertNotIn("shared_prefix_kv_clone", tm_ent["adopted_ids"])
            self.assertTrue(validate_gate(d_ent, "G1").passed)

            # Scenario B: RL Rollout -> static shared_prefix_kv_clone + in_place_weight_refit + lossless_only blocks quant
            d_rl = Path(tmp) / "rl"
            run_l0_probe(d_rl, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d_rl, precision_name="bf16", batch_local=16, seq_len=1024, max_seq_len=2048)
            tm_rl = run_technique_matrix_planning(
                d_rl,
                scenario="rl_rollout",
                lossless_only=True,
            )
            self.assertIn("shared_prefix_kv_clone", tm_rl["adopted_ids"])
            self.assertIn("in_place_weight_refit", tm_rl["adopted_ids"])
            self.assertIn("standard_weight_act_quant", tm_rl["blocked_ids"])
            self.assertTrue(validate_gate(d_rl, "G1").passed)

            # Scenario C: 8-card Ultra-Long Context -> CP + PD Disaggregation + KV-C8 + KV Offload
            d_lc = Path(tmp) / "lc"
            run_l0_probe(
                d_lc, model_preset="qwen3-30b-a3b", topo_preset="910b2c_8card_full", target_max_seq_len=32768
            )
            run_s1_s2_planning(d_lc, precision_name="w8a8_kvc8", batch_local=8, seq_len=16384, max_seq_len=32768)
            tm_lc = run_technique_matrix_planning(
                d_lc,
                scenario="long_context",
                kv_cfg=KVCacheWorkloadConfig(mean_seq_len=16384, max_seq_len=32768, prefix_hit_ratio=0.30),
            )
            self.assertIn("context_parallelism_ring_ulysses", tm_lc["adopted_ids"])
            self.assertIn("pd_disaggregation", tm_lc["adopted_ids"])
            self.assertIn("kv_cache_quant_c8", tm_lc["adopted_ids"])
            self.assertIn("kv_offload_swap", tm_lc["adopted_ids"])
            self.assertTrue(validate_gate(d_lc, "G1").passed)

            # Extensibility: Plug in a newly verified exact system technique without touching core solver
            custom_reg = TechniqueRegistry()
            for c in DEFAULT_REGISTRY.all_cards():
                custom_reg.register(c)
            custom_reg.register(
                TechniqueCard(
                    tech_id="verified_zero_copy_shm_ipc",
                    name="Verified Zero-Copy Shared-Memory IPC",
                    axis="Util_dispatch",
                    semantics="exact_lossless",
                    modifies_model_architecture=False,
                    cascade_layers=["L5"],
                    evaluator=lambda _ctx: ("ADOPTED", "Cuts IPC serialization 5x", "Verified plug-in.", ["Enable SHM ring."]),
                )
            )
            tm_ext = run_technique_matrix_planning(d_ent, scenario="enterprise", registry=custom_reg)
            self.assertEqual(tm_ext["total_registered_techniques"], 26)
            self.assertIn("verified_zero_copy_shm_ipc", tm_ext["adopted_ids"])

    def test_dp_audit_regression_counterexamples(self):
        """Regression tests for all L3 & L4.2 DP counterexamples surfaced by independent audit."""
        from enterprise_engine.bucket_planner import (
            make_enterprise_concurrency_profile,
            solve_anchored_optimal_buckets,
            solve_optimal_buckets,
        )
        from hw_opt_framework import l3_fusion_search as l3
        from hw_opt_framework.l4_bucketing import WorkloadSample, solve_joint_dp_buckets
        from hw_opt_framework.schemas import OpNode

        # 1. Multi-GEMM pruning must NOT bypass MIX/n_split/full_row_reduce rules
        g_multi = [
            OpNode(0, "g1", "ffn", "AIC", False, 1024, 128, 128, successors=[1], is_gemm=True,
                   parallel_split="n_split", reduction_kind="elementwise"),
            OpNode(1, "g2", "ffn", "AIC", False, 1024, 128, 128, successors=[2], is_gemm=True,
                   parallel_split="n_split", reduction_kind="elementwise"),
            OpNode(2, "norm", "ffn", "AIV", False, 0, 128, 128, successors=[], is_gemm=False,
                   parallel_split="m_split", reduction_kind="full_row_reduce"),
        ]
        self.assertIsNone(
            l3._check_and_cost_subgraph([0, 1, 2], g_multi, HardwareSpec(), 1, "HCCS", allow_cv_mix_epilogue=False)
        )
        self.assertIsNone(
            l3._check_and_cost_subgraph([0, 1, 2], g_multi, HardwareSpec(), 1, "HCCS", allow_cv_mix_epilogue=True)
        )

        # 2. Zero-barrier periodic ring A->B->C->next(A) must be able to fuse C with next-layer A
        g_ring = [
            OpNode(0, "A", "s", "AIV", False, 0, 65536, 4096, successors=[1],
                   produced_tensors=[{"name": "t_ab", "bytes": 4096, "persisted": False, "consumers": [{"dst": 1, "wrap": False}]}]),
            OpNode(1, "B", "s", "AIV", False, 0, 4096, 4096, successors=[2],
                   produced_tensors=[{"name": "t_bc", "bytes": 4096, "persisted": False, "consumers": [{"dst": 2, "wrap": False}]}]),
            OpNode(2, "C", "s", "AIV", False, 0, 4096, 65536, successors=[0], is_wrap_edge_out=True,
                   produced_tensors=[{"name": "t_ca", "bytes": 65536, "persisted": False, "consumers": [{"dst": 0, "wrap": True}]}]),
        ]
        r_ring = l3.search_periodic_ring_fusion(g_ring, HardwareSpec(), max_group_len=2)
        self.assertIn(["C", "A"], [g["op_names"] for g in r_ring["selected_fused_subgraphs"]])

        # 3. Runtime bucket DP: oversized budget must NOT backtrack into -1
        self.assertEqual(solve_optimal_buckets({1: 1, 2: 1, 3: 1, 4: 1}, 7, 4), [1, 2, 3, 4])

        # 4. Runtime bucket DP: mandatory anchor enforced inside DP preserves exact optimality ([1,2,5] cost 26 < 40)
        self.assertEqual(solve_optimal_buckets({1: 13, 2: 17, 3: 6, 4: 14, 5: 16}, 3, 5, (1,)), [1, 2, 5])

        # 5. Runtime anchored DP: free buckets can land BETWEEN anchors (zero waste for B=2!)
        self.assertEqual(solve_anchored_optimal_buckets({2: 1.0}, 5, 10, (1, 4, 8)), [1, 2, 4, 8, 10])

        # 6. Normalized enterprise mixture sums cleanly to 1.0
        prof = make_enterprise_concurrency_profile()
        self.assertAlmostEqual(sum(prof.values()), 1.0, places=6)
        self.assertEqual(solve_anchored_optimal_buckets(prof), [1, 4, 8, 13, 18, 23, 32])

        # 7. Offline joint DP: user mandatory bucket beats auto crossover & non-monotone picks k < max_k
        samples = [WorkloadSample(b, 4096, p) for b, p in [(1, 0.01), (2, 0.98), (10, 0.01)]]
        p1 = solve_joint_dp_buckets(
            samples,
            {"a": lambda b, s: b, "b": lambda b, s: b + (1 if b == 1 else -0.1)},
            {"zero": lambda b, s: 0.0},
            max_graphs=2,
            mandatory_buckets=[2],
        )
        self.assertEqual(p1["optimal_buckets"], [2, 10])
        self.assertAlmostEqual(p1["expected_layer_us"], 1.98, places=3)

        p2 = solve_joint_dp_buckets(
            [WorkloadSample(1, 4096, 0.01), WorkloadSample(2, 4096, 0.99)],
            {"a": lambda b, s: 10.0 if b == 1 else 1.0},
            {"zero": lambda b, s: 0.0},
            max_graphs=2,
        )
        self.assertEqual(p2["optimal_buckets"], [2])
        self.assertAlmostEqual(p2["expected_layer_us"], 1.0, places=3)

    def test_plan_to_execution_minimal_closed_loop_dispatch_and_audit(self):
        """Proves editing plan.json directly changes live runtime dispatch & audit telemetry."""
        import torch
        from enterprise_engine.worker import EnterpriseReplicaWorker
        from musmith_npu.config import Qwen3MoEConfig
        from musmith_npu.dist_utils import DistContext
        from musmith_npu.engine import EngineConfig, SpecializedEngine
        from musmith_npu.model import Qwen3MoEModel
        from musmith_npu.plan_dispatch import ExecutionPlan, load_execution_plan

        tiny_cfg = Qwen3MoEConfig(
            num_hidden_layers=2,
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            vocab_size=128,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
        )
        ctx = DistContext(rank=0, local_rank=0, world_size=1, device=torch.device("cpu"), is_npu=False)

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Compile ExecutionPlan directly from hw_opt_framework run_dir (`03_fusion_plan.json` + `05_runtime_config.json`)
            fw_dir = Path(tmp) / "fw_run"
            run_l0_probe(fw_dir, model_preset="qwen3-30b-a3b", topo_preset="910b2c_1card")
            run_s1_s2_planning(fw_dir, precision_name="w8a8", batch_local=1, seq_len=1024, max_seq_len=2048, force_dp=1, force_tp=1)
            run_l3_search(fw_dir)
            run_l4_planning(fw_dir, scenario="enterprise", max_batch=32)

            fw_plan = load_execution_plan(fw_dir)
            self.assertTrue(fw_plan.plan_id.startswith("fw_"))
            self.assertTrue(fw_plan.cross_layer_fusion)
            self.assertIsNotNone(fw_plan.buckets)

            # 2. Prove SpecializedEngine honors two contrasting plan.json files & records distinct hit_kernels
            p_cross = ExecutionPlan(
                plan_id="plan_cross_on",
                cross_layer_fusion=True,
                attn_quant="w8a8",
                lm_head_quant="w8a8",
                moe_layout="nk",
                moe_dispatch_policy="indexed",
            ).save(Path(tmp) / "p_cross.json")
            p_nocross = ExecutionPlan(
                plan_id="plan_cross_off",
                cross_layer_fusion=False,
                attn_quant="bf16",
                lm_head_quant="bf16",
                moe_layout="kn",
                moe_dispatch_policy="compact",
            ).save(Path(tmp) / "p_nocross.json")

            eng_a = SpecializedEngine(
                EngineConfig(model_dir="", max_batch_size=2, max_seq_len=64, use_aclgraph=False, quant="w8a8", plan_json=str(p_cross)),
                ctx, model_cfg=tiny_cfg, load_weights=False, verbose=False,
            )
            eng_b = SpecializedEngine(
                EngineConfig(model_dir="", max_batch_size=2, max_seq_len=64, use_aclgraph=False, quant="w8a8", plan_json=str(p_nocross)),
                ctx, model_cfg=tiny_cfg, load_weights=False, verbose=False,
            )
            prompt = torch.tensor([[1, 2, 3, 4]], dtype=torch.int64)
            _ = eng_a.generate(prompt, max_new_tokens=3)
            _ = eng_b.generate(prompt, max_new_tokens=3)

            aud_a = eng_a.get_dispatch_audit()
            aud_b = eng_b.get_dispatch_audit()
            self.assertEqual(aud_a["plan_id"], "plan_cross_on")
            self.assertEqual(aud_b["plan_id"], "plan_cross_off")
            # On CPU mock, audit MUST honestly record `cpu_ref_*` (never falsely claim NPU fused kernels!)
            self.assertIn("cpu_ref_cross_layer_w8a8", aud_a["hit_kernels"])
            self.assertIn("cpu_ref_lm_head_w8a8", aud_a["hit_kernels"])
            self.assertIn("cpu_ref_moe_indexed_nk", aud_a["hit_kernels"])
            self.assertIn("cpu_ref_standard_decode", aud_b["hit_kernels"])
            self.assertIn("cpu_ref_lm_head_bf16", aud_b["hit_kernels"])
            self.assertIn("cpu_ref_moe_compact_kn", aud_b["hit_kernels"])

            # 3. Prove per-bucket override on two plans with IDENTICAL buckets & thresholds changes ONLY target bucket!
            p_w1 = ExecutionPlan(
                plan_id="worker_bkt_indexed",
                buckets=[1, 4, 8],
                moe_dispatch_policy="auto",
                moe_crossover_t=8,
                bucket_variants={"4": "indexed", "8": "indexed"},
            ).save(Path(tmp) / "p_w1.json")
            p_w2 = ExecutionPlan(
                plan_id="worker_bkt_compact",
                buckets=[1, 4, 8],
                moe_dispatch_policy="auto",
                moe_crossover_t=8,
                bucket_variants={"4": "indexed", "8": "compact"},
            ).save(Path(tmp) / "p_w2.json")
            tiny_model = Qwen3MoEModel(tiny_cfg, ctx, max_seq_len=64, dtype=torch.bfloat16, quant="w8a8")
            w1 = EnterpriseReplicaWorker(
                tiny_model, tiny_cfg, max_slots=8, max_graph_batch=8, max_seq_len=64,
                use_aclgraph=False, plan_json=str(p_w1),
            )
            w2 = EnterpriseReplicaWorker(
                tiny_model, tiny_cfg, max_slots=8, max_graph_batch=8, max_seq_len=64,
                use_aclgraph=False, plan_json=str(p_w2),
            )
            # Execute B=4 and B=8 decode steps on both workers and confirm ONLY B=8 dispatch changed!
            w1.execute_decode_batch(4, False, [1, 2, 3, 4], [1, 1, 1, 1])
            w1.execute_decode_batch(8, False, [1] * 8, [1] * 8)
            w2.execute_decode_batch(4, False, [1, 2, 3, 4], [1, 1, 1, 1])
            w2.execute_decode_batch(8, False, [1] * 8, [1] * 8)
            h1 = w1.get_dispatch_audit()["hit_kernels"]
            h2 = w2.get_dispatch_audit()["hit_kernels"]
            self.assertIn("B4:moe_cpu_ref_w8a8[indexed]", h1)
            self.assertIn("B4:moe_cpu_ref_w8a8[indexed]", h2)
            self.assertIn("B8:moe_cpu_ref_w8a8[indexed]", h1)
            self.assertIn("B8:moe_cpu_ref_w8a8[compact]", h2)

    def test_p0_gate_strictness_constraints_capacity_and_pmu_scope_reconciliation(self):
        """Regression tests for all 4 P0 framework audit counterexamples (live G0, lossless, capacity, empty G6, PMU scope)."""
        with tempfile.TemporaryDirectory() as tmp:
            # 1. --live-npu without live NPU MUST fail G0 (never silently pass on preset!)
            d_live = Path(tmp) / "live_fail"
            run_l0_probe(d_live, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2", live_npu=True)
            g0_live = validate_gate(d_live, "G0")
            self.assertFalse(g0_live.passed)
            self.assertTrue(any(c.name == "live_npu_probe_verified" and not c.passed for c in g0_live.checks))

            # 2. --lossless-only auto-selects BF16 when precision omitted, and raises ValueError if explicit w8a8!
            d_ll = Path(tmp) / "lossless"
            run_l0_probe(d_ll, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            with self.assertRaises(ValueError):
                run_s1_s2_planning(d_ll, precision_name="w8a8", lossless_only=True, precision_explicit=True)
            _, p2_ll = run_s1_s2_planning(d_ll, precision_name="w8a8", lossless_only=True, precision_explicit=False)
            self.assertEqual(p2_ll["precision"]["name"], "bf16")

            # 3. Target capacity overflow (B=16 @ 32768 on TP=1 W8A8 -> max_B=7 < 16) MUST fail G1!
            d_cap = Path(tmp) / "cap_fail"
            run_l0_probe(d_cap, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2", target_max_seq_len=32768)
            run_s1_s2_planning(
                d_cap, precision_name="w8a8", batch_local=16, seq_len=16384, max_seq_len=32768, force_tp=1, force_dp=4
            )
            g1_cap = validate_gate(d_cap, "G1")
            self.assertFalse(g1_cap.passed)
            self.assertTrue(any(c.name == "target_batch_fits_kv_capacity" and not c.passed for c in g1_cap.checks))

            # 4. Empty 06 report MUST fail BOTH G5 and G6; throughput_met=False MUST fail G5 & G6;
            #    strict_live=True MUST fail offline G1/G4 with PENDING_LIVE_RUN!
            d_ok = Path(tmp) / "strict_and_pmu"
            run_l0_probe(d_ok, model_preset="qwen3-30b-a3b", topo_preset="910b2c_1card")
            run_s1_s2_planning(d_ok, precision_name="w8a8", batch_local=1, seq_len=1135, max_seq_len=2048, force_tp=1, force_dp=1)
            run_l3_search(d_ok)
            run_l4_planning(d_ok, scenario="low_batch", max_batch=4)

            self.assertFalse(validate_gate(d_ok, "G1", strict_live=True).passed)
            self.assertFalse(validate_gate(d_ok, "G4", strict_live=True).passed)

            save_json(d_ok / "06_e2e_audit_report.json", {})
            self.assertFalse(validate_gate(d_ok, "G5").passed)
            self.assertFalse(validate_gate(d_ok, "G6").passed)

            # throughput_met=False -> G5 & G6 MUST FAIL
            save_json(
                d_ok / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 2.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True, "throughput_met": False},
                    "telemetry": {
                        "comm_and_replica_idle_pct": 1.0,
                        "host_bubble_pct": 2.0,
                        "pad_waste_pct": 2.0,
                        "straggler_tail_pct": 1.0,
                        "dram_scope": "full_step",
                        "msprof_actual_dram_gb_per_step": 3.503,
                        "effective_hbm_bw_util_pct": 85.0,
                    },
                },
            )
            self.assertFalse(validate_gate(d_ok, "G5").passed)
            self.assertFalse(validate_gate(d_ok, "G6").passed)

            # 5. Exact scope-matched PMU reconciliation: full_step 3.503 GB vs 48L (2.880) + LMHead (0.623) = 1.00x (NO false S3 rollback!)
            save_json(
                d_ok / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 2.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True, "throughput_met": True},
                    "telemetry": {
                        "comm_and_replica_idle_pct": 1.0,
                        "host_bubble_pct": 2.0,
                        "pad_waste_pct": 2.0,
                        "straggler_tail_pct": 1.0,
                        "dram_scope": "full_step",
                        "msprof_actual_dram_gb_per_step": 3.503,
                        "effective_hbm_bw_util_pct": 85.0,
                    },
                },
            )
            diag_full = diagnose_bottleneck(d_ok)
            self.assertTrue(diag_full.converged, f"False rollback on full_step PMU: {diag_full}")
            self.assertAlmostEqual(diag_full.evidence["dram_actual_over_ref"], 1.000, places=2)
            self.assertTrue(validate_gate(d_ok, "G5").passed)
            self.assertTrue(validate_gate(d_ok, "G6").passed)

    def test_exp_a_b_empirical_upgrades_layout_dispatch_and_lat_pad_tax(self):
        """Regression tests for Ascend 910B2C Exp A (NK/KN + Indexed/Compact) & Exp B (LatPadTax vs PadWaste)."""
        from enterprise_engine.bucket_planner import (
            expected_latency_pad_tax,
            expected_pad_ratio,
            make_enterprise_concurrency_profile,
            solve_anchored_optimal_buckets,
            solve_latency_optimal_buckets,
        )
        from scripts.verify_dp_heldout_910b import EXECUTABLE_PLANS, predict_plan_latency_ms

        # 1. Exp A: L0/L1/L3 layout burst efficiency (NK < KN with identical Q_DRAM) & MoE crossover (B<=2 indexed, B>=3 compact)
        hw = HardwareSpec()
        model = MODEL_PRESETS["qwen3-30b-a3b"]
        topo = parse_npu_smi_topo(TOPO_PRESET_TEXTS["910b2c_1card"])
        p_kn = PrecisionSpec(name="kn", moe_layout="kn", moe_dispatch_policy="indexed")
        p_nk = PrecisionSpec(name="nk", moe_layout="nk", moe_dispatch_policy="indexed")
        par = plan_parallelism_s1(hw, topo, model, p_nk, force_dp=1, force_tp=1)
        n_kn, _ = build_precision_ring_dag_s2(model, p_kn, par, hw, batch_local=1, seq_len=1024)
        n_nk, _ = build_precision_ring_dag_s2(model, p_nk, par, hw, batch_local=1, seq_len=1024)
        r_kn = search_periodic_ring_fusion(n_kn, hw, tp=1)
        r_nk = search_periodic_ring_fusion(n_nk, hw, tp=1)
        # Exact same DRAM traffic (matching PMU R3=3.501GB vs R4=3.503GB!), strictly faster latency for NK!
        self.assertEqual(r_kn["metrics"]["layer_dram_bytes_fused_ref"], r_nk["metrics"]["layer_dram_bytes_fused_ref"])
        self.assertLess(r_nk["metrics"]["full_model_t_fused_with_launch_ms"], r_kn["metrics"]["full_model_t_fused_with_launch_ms"])

        # Held-out Exp A predictions pick P5/P6 at B=1..2 and strictly P6_auto over P5_indexed at B=3 and B=5!
        p5 = next(p for p in EXECUTABLE_PLANS if p["plan_id"] == "P5_full_w8_nk_cross_indexed")
        p6 = next(p for p in EXECUTABLE_PLANS if p["plan_id"] == "P6_full_w8_nk_cross_auto")
        self.assertAlmostEqual(predict_plan_latency_ms(p5, 2, 544), predict_plan_latency_ms(p6, 2, 544), places=4)
        self.assertLess(predict_plan_latency_ms(p6, 3, 1056), predict_plan_latency_ms(p5, 3, 1056))
        self.assertLess(predict_plan_latency_ms(p6, 5, 1056), predict_plan_latency_ms(p5, 5, 1056))

        # 2. Exp B: Concave/plateau hardware latency L(B) -> Latency-DP intentionally over-pads flat plateau,
        #    yielding HIGHER Token PadWaste (>15%) yet STRICTLY LOWER LatPadTax & real latency than Padding-DP,
        #    AND passes G4 & G6 under LatPadTax<=10% without false rejection!
        prof = make_enterprise_concurrency_profile(target_mean_local_b=16.0, max_local_b=32, std=5.0)
        lat_curve = {}
        for b in range(1, 33):
            if b <= 3:
                lat_curve[b] = 7.0 + 1.5 * (b - 1)
            elif b <= 19:
                lat_curve[b] = 15.0 + 0.05 * (b - 4)  # flat plateau!
            else:
                lat_curve[b] = 15.8 + 0.65 * (b - 19)  # steep high-B slope!

        pad_bkts = solve_anchored_optimal_buckets(prof, max_buckets=7, max_batch=32, anchors=(1, 4, 8))
        lat_bkts = solve_latency_optimal_buckets(prof, lat_curve, max_buckets=7, max_batch=32, sla_anchors=(1,))
        pad_tax_of_pad_dp = expected_latency_pad_tax(prof, pad_bkts, lat_curve)
        pad_tax_of_lat_dp = expected_latency_pad_tax(prof, lat_bkts, lat_curve)
        tok_waste_of_lat_dp = expected_pad_ratio(prof, lat_bkts)

        self.assertLess(pad_tax_of_lat_dp, pad_tax_of_pad_dp)
        self.assertGreater(tok_waste_of_lat_dp, 0.15)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=16, seq_len=1024, max_seq_len=2048)
            run_l3_search(d)
            cal_us = {b: v * 1000.0 for b, v in lat_curve.items()}
            cfg_s2 = run_l4_planning(d, scenario="enterprise", max_batch=32, measured_step_latency_us=cal_us)
            self.assertEqual(cfg_s2["bucketing_plan"]["bucketing_stage"], "stage2_silicon_calibrated")
            self.assertLess(cfg_s2["bucketing_plan"]["expected_latency_pad_tax_pct"], 5.0)
            # Even if Token PadWaste > 15%, G4 MUST PASS because LatPadTax <= 10%!
            cfg_s2["runtime_verification"]["pad_waste_pct"] = 26.5
            cfg_s2["runtime_verification"]["latency_pad_tax_pct"] = 3.2
            save_json(d / "05_runtime_config.json", cfg_s2)
            self.assertTrue(validate_gate(d, "G4").passed)

            # And G6 diagnose_bottleneck must NOT falsely roll back to S6 when PadWaste=26.5% & LatPadTax=3.2%!
            save_json(
                d / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 2.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True, "throughput_met": True},
                    "telemetry": {
                        "comm_and_replica_idle_pct": 1.0,
                        "host_bubble_pct": 2.0,
                        "latency_pad_tax_pct": 3.2,
                        "pad_waste_pct": 26.5,
                        "straggler_tail_pct": 1.0,
                        "dram_scope": "transformer_layers_only",
                        "msprof_actual_dram_gb_per_step": load_json(d / "03_fusion_plan.json")["metrics"]["full_model_layers_dram_bytes_fused_ref"] / 1e9,
                        "effective_hbm_bw_util_pct": 85.0,
                    },
                },
            )
            self.assertTrue(diagnose_bottleneck(d).converged)
            self.assertTrue(validate_gate(d, "G6").passed)

    def test_l05_dual_resource_constrained_dp_streams_and_hbm(self):
        """Verify L0.5 runtime resource budget (Streams + HBM) upgrades L4.2 DP beyond hardcoded <=7."""
        from enterprise_engine.bucket_planner import (
            make_enterprise_concurrency_profile,
            solve_latency_optimal_buckets,
        )
        from hw_opt_framework.l4_bucketing import WorkloadSample, solve_joint_dp_buckets

        # 1. Exact Pareto-frontier DP under tight HBM constraint vs ample Streams (S_avail=16, M_avail=450MB):
        #    Each bucket b consumes 1 stream and (100 + 5 * b) MB HBM; max_b=32 alone eats 260 MB,
        #    mandatory b=1 eats 105 MB -> remaining 85 MB cannot fit a 3rd graph (min 110 MB),
        #    whereas with M_avail=650 MB it can pack 3+ graphs and strictly lower expected latency!
        prof = make_enterprise_concurrency_profile(target_mean_local_b=16.0, max_local_b=32, std=5.0)
        lat_curve = {b: 8.0 + 0.4 * b for b in range(1, 33)}
        samples = [WorkloadSample(batch=b, seq_kv=512, prob=p) for b, p in prof.items()]

        res_tight_hbm = solve_joint_dp_buckets(
            samples=samples,
            moe_catalog={"L": lambda b, _s: lat_curve[b] * 1000.0},
            attn_catalog={"Z": lambda _b, _s: 0.0},
            max_graphs=None,
            mandatory_buckets=[1],
            streams_available=16,
            streams_per_graph_fn=lambda _b: 1,
            graph_mem_available_mb=450.0,
            graph_mem_mb_fn=lambda b: 100.0 + 5.0 * b,
            budget_source="live_probed_l05",
        )
        self.assertEqual(res_tight_hbm["optimal_buckets"], [1, 32])
        self.assertLessEqual(res_tight_hbm["resource_constraints"]["graph_mem_used_mb"], 450.0)
        self.assertEqual(res_tight_hbm["resource_constraints"]["streams_used"], 2)

        # 2. Ample Streams (16) + ample HBM -> unlocks >7 graphs cleanly (no artificial <=7 ceiling!)
        res_16 = solve_joint_dp_buckets(
            samples=samples,
            moe_catalog={"L": lambda b, _s: lat_curve[b] * 1000.0},
            attn_catalog={"Z": lambda _b, _s: 0.0},
            max_graphs=None,
            mandatory_buckets=[1],
            streams_available=16,
            streams_per_graph_fn=lambda _b: 1,
            graph_mem_available_mb=8000.0,
            graph_mem_mb_fn=lambda b: 100.0 + 5.0 * b,
            budget_source="live_probed_l05",
        )
        self.assertEqual(len(res_16["optimal_buckets"]), 16)
        self.assertLess(res_16["expected_layer_us"], res_tight_hbm["expected_layer_us"])
        self.assertLessEqual(res_16["resource_constraints"]["streams_used"], 16)
        self.assertLessEqual(res_16["resource_constraints"]["graph_mem_used_mb"], 8000.0)

        # 3. Runtime bucket_planner wrapper honors dual resource constraints identically
        bkts_wrap = solve_latency_optimal_buckets(
            prof,
            lat_curve,
            max_buckets=None,
            max_batch=32,
            sla_anchors=(1,),
            streams_available=16,
            streams_per_graph=1,
            graph_mem_available_mb=450.0,
            graph_mem_mb_fn=lambda b: 100.0 + 5.0 * b,
        )
        self.assertEqual(bkts_wrap, [1, 32])

        # 4. Ingesting live-probed L0.5 capacity JSON into run_l0_probe -> run_l4_planning -> G4 PASS,
        #    and exceeding streams_available or graph_mem_available_mb MUST FAIL G4!
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cap_json = d / "l05_budget.json"
            save_json(
                cap_json,
                {
                    "streams_available": 16,
                    "streams_per_graph": 1,
                    "graph_hbm_available_mb": 4096.0,
                    "graph_hbm_base_mb_per_graph": 80.0,
                    "graph_hbm_per_slot_mb": 2.0,
                    "max_verified_graphs": 16,
                },
            )
            prof_blob = run_l0_probe(
                d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2", graph_capacity_json=str(cap_json)
            )
            self.assertEqual(prof_blob["l05_graph_resource_budget"]["budget_source"], "live_probed_l05")
            self.assertEqual(prof_blob["hardware"]["max_static_graphs"], 16)
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=16, seq_len=1024, max_seq_len=2048)
            run_l3_search(d)
            cfg16 = run_l4_planning(d, scenario="enterprise", max_batch=32)
            self.assertGreater(len(cfg16["bucketing_plan"]["optimal_buckets"]), 7)
            self.assertTrue(validate_gate(d, "G4").passed)

            # Artificially violate HBM budget -> G4 MUST FAIL!
            cfg16["runtime_verification"]["resource_constraints"]["graph_mem_used_mb"] = 9999.0
            save_json(d / "05_runtime_config.json", cfg16)
            self.assertFalse(validate_gate(d, "G4").passed)

    def test_l5_audit_fixes_allgather_strict_g5_g6_and_multi_alerts(self):
        """Regression tests for all GPT L5 audit findings (allgather, strict-live G5/G6 holes, 10% align, multi-alerts)."""
        hw = HardwareSpec()
        # 1. L0.4 allgather modeling
        self.assertEqual(comm_time_us(607744, "allgather", 1, "HCCS", hw), 0.0)
        t_ag_hccs = comm_time_us(607744, "allgather", 2, "HCCS", hw)
        t_ag_phb = comm_time_us(607744, "allgather", 2, "PHB", hw)
        self.assertGreater(t_ag_phb, t_ag_hccs * 4.0)

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            run_l0_probe(d, model_preset="qwen3-30b-a3b", topo_preset="910b2c_4card_2x2")
            run_s1_s2_planning(d, precision_name="w8a8", batch_local=16, seq_len=1024, max_seq_len=2048)
            run_l3_search(d)

            # 2. GPT counterexample A: partial 06 report omitting throughput_met & raw telemetry MUST FAIL strict-live G5 & G6!
            save_json(
                d / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 2.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True},
                    "telemetry": {"host_bubble_pct": 2.0},
                },
            )
            self.assertFalse(validate_gate(d, "G5", strict_live=True).passed)
            self.assertFalse(validate_gate(d, "G6", strict_live=True).passed)
            self.assertEqual(diagnose_bottleneck(d, strict_live=True).layer_tag, "UNVERIFIED")

            # 3. GPT counterexample B: 12% imbalance MUST fail G5 AND trigger L5.3 in diagnose_bottleneck (no 10% vs 15% dead zone!)
            save_json(
                d / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 12.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True, "throughput_met": True},
                    "telemetry": {
                        "comm_and_replica_idle_pct": 1.0,
                        "host_bubble_pct": 2.0,
                        "latency_pad_tax_pct": 3.0,
                        "straggler_tail_pct": 1.0,
                        "dram_scope": "transformer_layers_only",
                        "msprof_actual_dram_gb_per_step": load_json(d / "03_fusion_plan.json")["metrics"]["full_model_layers_dram_bytes_fused_ref"] / 1e9,
                        "effective_hbm_bw_util_pct": 85.0,
                    },
                },
            )
            self.assertFalse(validate_gate(d, "G5", strict_live=True).passed)
            diag12 = diagnose_bottleneck(d, strict_live=True)
            self.assertFalse(diag12.converged)
            self.assertEqual(diag12.layer_tag, "L5.3")

            # 4. GPT Q8: Coupled L4 + L2 bottleneck must surface BOTH alerts simultaneously in `evidence["all_alerts"]`!
            save_json(
                d / "06_e2e_audit_report.json",
                {
                    "fairness_audit": {"both_engines_real_weights": True, "same_workload_and_protocol": True},
                    "multi_card_metrics": {"replica_load_imbalance_pct": 2.0, "zero_cross_dp_lockstep": True},
                    "sla_check": {"ttft_met": True, "tpot_met": True, "throughput_met": True},
                    "telemetry": {
                        "comm_and_replica_idle_pct": 1.0,
                        "host_bubble_pct": 14.0,
                        "latency_pad_tax_pct": 3.0,
                        "straggler_tail_pct": 1.0,
                        "dram_scope": "transformer_layers_only",
                        "msprof_actual_dram_gb_per_step": load_json(d / "03_fusion_plan.json")["metrics"]["full_model_layers_dram_bytes_fused_ref"] / 1e9,
                        "effective_hbm_bw_util_pct": 55.0,
                    },
                },
            )
            diag_coupled = diagnose_bottleneck(d, strict_live=True)
            alerts = diag_coupled.evidence["all_alerts"]
            self.assertTrue(any(a.startswith("L4:") for a in alerts))
            self.assertTrue(any(a.startswith("L2:") for a in alerts))


if __name__ == "__main__":
    unittest.main()
