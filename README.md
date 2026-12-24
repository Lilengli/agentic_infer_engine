# µSmith-Ascend: Multi-Regime Hardware-Specialized LLM Serving Suite for Qwen3-30B-A3B (4× Ascend 910B2C)

A clean-slate, µSmith-inspired ("From Generality to Specialization") LLM inference suite on **4× Ascend 910B2C** for **`Qwen3-30B-A3B`**, specialized across hardware Roofline regimes and real cloud interconnect topologies with **14 verified custom Ascend C kernels** and strict apples-to-apples benchmarks against official `vllm-ascend`.

---

## Verified Hardware Results Archive

| Regime / Scenario | Topology & Config | Engine Directory | Headline Verified Result (vs Official `vllm-ascend`) | Full Report |
| :--- | :---: | :--- | :--- | :---: |
| **Regime I (Scenario 1)**: Low-Concurrency `B = 1..4` | 1-Card W8A8 & 2-Card Pure-HCCS BF16 | `musmith_npu/` | **1-Card W8A8: `7.54 ms / 132.6 tok/s`** (**`1.78×`** TPOT / **`1.93×`** tok/s vs 1-card `vllm-ascend`; **`10.46×`** perf/NPU vs naive 4-card `vllm`); **2-Card BF16: `8.28 ms`** (**`1.42×`**) | [BENCHMARK_SCENARIO1.md](BENCHMARK_SCENARIO1.md) |
| **Regime II-A**: Enterprise `Conc = 16..65` *(incl. OOD `19, 27, 38, 53`)* | `1+3` Asymmetric Node → **`DP=4 × TP=1` W8A8** | `enterprise_engine/` | **Peak `2,215.95 tok/s` (`25.85 ms` TPOT, zero cliff!)**; **8-point geomean `1.84×` tok/s & `1.94×` TPOT** (`1.57×–2.28×`) vs `vllm-ascend DP=4` (`2.13×` vs `vllm-TP4` @ 65) | [BENCHMARK_REGIME2.md](BENCHMARK_REGIME2.md) |
| **Regime II-B**: Enterprise Lossless BF16 `Conc = 16..65` | `2+2` Dual-HCCS Node → **`DP=2 × TP=2` BF16** | `enterprise_engine/` | **Peak `1,973.40 tok/s` (`29.68 ms` TPOT; `100%` 48L Top-1 & `10/10` cross-framework parity vs `vllm`!)**; **4-point geomean `1.65×` tok/s, `1.66×` TPOT & `1.79×` TTFT** vs Full-Opt `vllm-ascend` (`1.89×` vs `vllm-TP4` @ 65) | [BENCHMARK_REGIME2.md](BENCHMARK_REGIME2.md) |
| **Regime II-RL**: Post-Training GRPO/PPO Rollout (`8×8`, `16×8`, `math`) | `2+2` Dual-HCCS Node → **`DP=2 × TP=2` Lossless BF16** *(Zero HTTP/RoCE/`--dp`)* | `enterprise_engine/` | **Beats `2× Independent vLLM.LLM(tp=2)` (`verl` mode, Prefix Caching ON, same 7 buckets) by `1.17×` (`8×8`), `1.86×` (`16×8`: `2,134 vs 1,150 tok/s`!), & `1.10×` (`math` real EOS, `Pass@1 = 87.5%`, `Pass@8 = 100%`)**; **48L In-Place Weight Refit: `49.57 ms` (`0` graph recapture)** | [BENCHMARK_RL_ROLLOUT.md](BENCHMARK_RL_ROLLOUT.md) |

---

## Architecture: 3-Tier Roofline Kernel & Parallelism Specialization

| Dimension | Generic `vllm-ascend` | **µSmith-Ascend Regime I (`musmith_npu/`)** | **µSmith-Ascend Regime II (`enterprise_engine/`)** |
| :--- | :--- | :--- | :--- |
| **Topology & Parallelism** | `TP=4, EP=4` or MoE `--dp 4` (triggers 96 cross-plane RoCE collectives/step!) | **1-Card W8A8 (`TP=1`)** or **2-Card Pure HCCS (`TP=2`)** | **`DP=4 × TP=1` W8A8** (`1+3` node) or **`DP=2 × TP=2` Pure-HCCS BF16** (`2+2` node), zero cross-plane RoCE |
| **Attention Pre-Processing** | 10+ unfused QK-Norm/RoPE/KV ops | `FusedQkNormRopeKvScatter` (`10.6×–11.9×`) | **`FusedQkNormRopeKvScatterVarPos`** (heterogeneous `positions[B]`, 48-core contiguous `(b,h)` RoPE caching) |
| **MoE Execution (`E=128, K=8`)** | CANN `npu_grouped_matmul(E=128)` (empty-expert cliff + 12 glue ops) | **`IndexedCubeGemv[Int8]`** (`4.64×` @ `B=1`, `2.78×` @ `B=4`) | **`CompactGroupedCubeGemm[Int8|Bf16]`** (strips empty experts + packs `M<=16` collisions into 1 Cube pass: **`-10.3 ms`** W8A8, **`-12.95 ms`** BF16!) |
| **Prefill Engine** | Ragged batched chunked prefill | Exact static prefill | **Batched `sparse_mode=2` PFA + Ragged Chunked Prefill + CANN fused `npu_moe_token_permute/unpermute`** (`-54%` Mean TTFT!) |
| **ACLGraph Bucketing** | Power-of-2 (`64→65` drops `-11.6%` to `-28.2%`) | Exact-batch zero-pad capture (`B=1,2,4`) | **3-Tier Anchored DP 7-Buckets `[1,4,8,13,18,23,32]` + `B>32` Zero-Pad Eager Overflow** (`64→65`: `+1.5%` zero cliff!) |

---

## Quickstart on Ascend 910B2C

### 1. Build All 14 Custom Ascend C Kernels (Unified Manifest)
```bash
python3 -u scripts/build_bf16_regime2_kernels.py --rebuild-all
```

### 2. Run Regime-I (Scenario 1: `B = 1, 2, 4`)
```bash
source /tmp/musmith_ops_build/env.sh
ASCEND_RT_VISIBLE_DEVICES=2 python3 scripts/run_generate.py \
  --model-dir /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --quant w8a8 --batch-sizes 1,2,4 --prompt-len 1024 --gen-len 128
```

### 3. Run Regime-II (4-Card `DP=4 × TP=1` W8A8 or `DP=2 × TP=2` Lossless BF16)
```bash
# Node A (1+3 asymmetric topology): DP=4 x TP=1 Hybrid W8A8
bash scripts/run_enterprise_4card.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

# Node B (2+2 dual-HCCS topology): DP=2 x TP=2 Lossless BF16
bash scripts/run_enterprise_dp2_tp2_bf16.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

# 48-layer End-to-End Logit Fidelity & Continuous-Batching Invariance Audit:
source /tmp/musmith_ops_build/env.sh
ASCEND_RT_VISIBLE_DEVICES=0,1 torchrun --nproc_per_node=2 --master_port=29801 \
  scripts/verify_e2e_accuracy.py --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B --quant bf16
```

### 4. Post-Training RL Rollout (GRPO / PPO) vs Independent `2× vLLM.LLM(tp=2)`
```bash
unset HCCL_INTRA_ROCE_ENABLE || true
source /tmp/musmith_ops_build/env.sh
python3 scripts/bench_rl_rollout.py --engine ours \
  --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --devices 0 1 2 3 --tp-size 2 --quant bf16 \
  --manifest /tmp/musmith_ops_build/manifest.json \
  --workload lognormal --waves 8x8 16x8 --max-new-tokens 1024 --max-seq-len 2048 --bench-refit
```

### 5. Local CPU Parity Tests (No NPU Required)
```bash
python3 tests/test_tiny_mock.py
python3 tests/test_enterprise_mock.py
python3 tests/test_rl_rollout_mock.py
```
