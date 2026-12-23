# µSmith-Ascend: Multi-Regime Hardware-Specialized LLM Serving Suite for Qwen3-30B-A3B (4× Ascend 910B2C)

A clean-slate, µSmith-inspired ("From Generality to Specialization") LLM inference suite on **4× Ascend 910B2C** for **`Qwen3-30B-A3B`**, specialized across hardware Roofline regimes with **11 verified custom Ascend C kernels** and strict apples-to-apples benchmarks against official `vllm-ascend`.

---

## Verified Hardware Results Archive

| Regime / Scenario | Concurrency | Engine Directory | Headline Verified Result (vs Official `vllm-ascend`) | Full Report |
| :--- | :---: | :--- | :--- | :---: |
| **Regime I (Scenario 1)**: Personal / Local Low-Concurrency | `B = 1..4` | `musmith_npu/` | **1-Card W8A8: `7.54 ms / 132.6 tok/s`** (**`1.78×`** faster TPOT & **`1.93×`** throughput vs same-1-card `vllm-ascend`; **`10.46×`** perf/NPU vs naive 4-card `vllm`); **2-Card HCCS BF16: `8.28 ms`** (**`1.42×`** faster) | [BENCHMARK_SCENARIO1.md](BENCHMARK_SCENARIO1.md) |
| **Regime II (Scenario 2)**: Enterprise Private Deployment | `Conc = 16..65+` *(incl. OOD `19, 27, 38, 53`)* | `enterprise_engine/` | **4-Card Zero-RoCE `DP=4` W8A8: `2,215.95 tok/s` @ `conc=65` (`25.85 ms` TPOT, zero cliff!)**; **8-point geomean `1.84×` throughput & `1.94×` faster TPOT** (`1.57×–2.28×`) vs 4-card `vllm-ascend DP=4` (`2.13×` vs `vllm-TP4` @ `conc=65`) | [BENCHMARK_REGIME2.md](BENCHMARK_REGIME2.md) |

---

## Architecture: 3-Tier Roofline Kernel & Parallelism Specialization

| Dimension | Generic `vllm-ascend` | **µSmith-Ascend Regime I (`musmith_npu/`)** | **µSmith-Ascend Regime II (`enterprise_engine/`)** |
| :--- | :--- | :--- | :--- |
| **Topology & Parallelism** | `TP=4, EP=4` or MoE `--dp 4` (both trigger 96 cross-`NPU6` RoCE collectives/step!) | **1-Card Hybrid W8A8 (`TP=1`)** or **2-Card Pure HCCS (`TP=2`)** | **Zero-Sync `DP=4 × TP=1` Hybrid W8A8** (0 cross-card comm, Least-Loaded Router) |
| **Attention Pre-Processing** | 10+ unfused QK-Norm/RoPE/KV ops | `FusedQkNormRopeKvScatter` (`10.6×–11.9×`) | **`FusedQkNormRopeKvScatterVarPos`** (heterogeneous `positions[B]`, 48-core contiguous `(b,h)` RoPE caching) |
| **MoE Execution (`E=128, K=8`)** | CANN `npu_grouped_matmul(E=128)` (empty-expert cliff + 12 glue ops) | **`IndexedCubeGemvInt8`** (`4.64×` @ `B=1`, `2.78×` @ `B=4`) | **`CompactGroupedCubeGemmInt8`** (strips empty experts + packs `M<=16` colliding tokens into 1 Cube pass, **`-10.3 ms/step`**!) |
| **Prefill Scheduling** | Ragged batched chunked prefill | Exact static prefill | **Ragged Batched Chunked Prefill** (`chunk=1024, budget=2048`) |
| **ACLGraph Bucketing** | Power-of-2 (`64→65` drops `-11.6%` to `-28.2%`) | Exact-batch zero-pad capture (`B=1,2,4`) | **3-Tier Anchored DP 7-Buckets `[1,4,8,13,18,23,32]` + `B>32` Zero-Pad Eager Overflow** (`64→65`: `+1.5%` zero cliff!) |

---

## Quickstart on Ascend 910B2C

### 1. Build All 11 Custom Ascend C Kernels (Unified Manifest)
```bash
python3 -u scripts/build_regime2_moe_kernels.py --rebuild-all
```

### 2. Run Regime-I (Scenario 1: `B = 1, 2, 4`)
```bash
source /tmp/musmith_ops_build/env.sh
ASCEND_RT_VISIBLE_DEVICES=2 python3 scripts/run_generate.py \
  --model-dir /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --quant w8a8 --batch-sizes 1,2,4 --prompt-len 1024 --gen-len 128
```

### 3. Run Regime-II (Scenario 2: 4-Card `DP=4`, `Conc = 16, 32, 64, 65`)
```bash
bash scripts/run_enterprise_4card.sh \
  /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

# Also test OOD irregular concurrencies:
CONCURRENCIES="19 27 38 53" bash scripts/run_enterprise_4card.sh \
  /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B
```

### 4. Local CPU Parity Tests (No NPU Required)
```bash
python3 tests/test_tiny_mock.py
python3 tests/test_enterprise_mock.py
```
