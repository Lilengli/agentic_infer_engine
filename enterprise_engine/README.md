# Regime-II Enterprise 4-Card Serving Engine (`DP=4 × TP=1` W8A8 & `DP=2 × TP=2` Lossless BF16)

Standalone multi-concurrency serving engine for **Regime II (Enterprise Private Deployment, `Conc = 16 ~ 65+`)** on **4× Ascend 910B2C** for **`Qwen3-30B-A3B`**, supporting both `1+3` asymmetric nodes (`DP=4 × TP=1` W8A8) and `2+2` dual-HCCS nodes (`DP=2 × TP=2` pure-HCCS Lossless BF16) without modifying the archived Scenario-1 engine in `musmith_npu/`.

> 📊 **Verified Hardware Results**: See [../BENCHMARK_REGIME2.md](../BENCHMARK_REGIME2.md) & [../BENCHMARK_RL_ROLLOUT.md](../BENCHMARK_RL_ROLLOUT.md)
> - **`DP=4 × TP=1` W8A8**: **`2,215.95 tok/s` @ `conc=65`**, 8-point geomean **`1.84×` tok/s / `1.94×` TPOT** across `conc = 16, 19, 27, 32, 38, 53, 64, 65` vs 4-card `vllm-ascend DP=4` (`2.13×` vs `vllm-TP4` @ `65`).
> - **`DP=2 × TP=2` Lossless BF16 (Serving)**: **`1,973.40 tok/s` @ `conc=65`**, 4-point geomean **`1.65×` tok/s, `1.66×` TPOT & `1.79×` TTFT** vs Full-Opt `vllm-ascend` (`100%` Decode Top-1 over 48 layers & `10/10` cross-framework parity vs `vllm-ascend`).
> - **`DP=2 × TP=2` Lossless BF16 (RL Rollout GRPO/PPO)**: Beats **`2× Independent vLLM.LLM(tp=2)`** (zero `--dp`, zero RoCE, zero HTTP, Prefix Caching ON, identical 7 buckets) by **`1.17×` (`8×8`)**, **`1.86×` (`16×8`: `2,134 vs 1,150 tok/s`)**, and **`1.10×` (`math` real EOS, `Pass@1 = 87.5%`, `Pass@8 = 100%`)**, with **`49.57 ms`** 48-layer In-Place Weight Refit (`0` ACLGraph recaptures).

## Architecture Highlights

1. **Topology-Aware Zero-Sync `DP=4 × TP=1` Coordinator (`server_dp4.py`)**
   - Avoids vLLM V1's MoE `--data-parallel-size 4` Flatten-TP / lockstep `DPEngineCoreProc` synchronization trap (~15 ms/step RoCE tax on asymmetric `NPU6` nodes) by running 4 autonomous zero-communication `TP=1` Hybrid-W8A8 replicas (~35 GB weights/card, ~25 GB free for KV) behind a Least-Loaded Request Router.
2. **Continuous Batching + Ragged Batched Chunked Prefill (`worker.py`, `kv_slot_pool.py`)**
   - Packs heterogeneous pending prefill chunks up to `prefill_token_budget = 2048` (`chunk_size = 1024`) into ONE flat forward so all 48 layers of MoE weights are read once instead of per-request.
   - Uses a dedicated `scratch_pos = max_seq_len - 1` dummy KV sink so 128-aligned CANN FIA KV buffers never suffer KV corruption on padded/mid-prefill slots.
3. **3-Tier Anchored DP ACLGraph Bucketing (`bucket_planner.py`)**
   - Respects Ascend 910B's ≤ 7 Stream cap (`EE1023`) with `[1, 4, 8, 13, 18, 23, 32]` + zero-padding Eager Overflow for extreme bursts (`B_local = 33..48`, global `129..192`), eliminating the `conc=64 → 65` cliff (`+1.5%` vs `-11.6% / -28.2%` on `vllm-ascend`).
4. **Stage-4A & 4B Regime-II Custom Ascend C Kernels**
   - `FusedQkNormRopeKvScatterVarPos` (heterogeneous `positions[B]`, 48-core contiguous `(b,h)` RoPE caching);
   - `FusedMoeCompactGroupInt8` + `CompactGroupedCubeGemmInt8` + `FusedDequantGatherWeightedSum` (zero empty experts + `M <= 16` INT8 Cube fractal reuse + L2 INT32 epilogues, saving **`-10.31 ms/step`** at `conc=64/65`!).

## Quick Start on 4× Ascend 910B2C

```bash
# 1. Build all 14 custom Ascend C kernels (incremental if 1..11 exist, or pass --rebuild-all)
python3 -u scripts/build_bf16_regime2_kernels.py

# 2. Run 4-card DP=4 x TP=1 Hybrid W8A8 benchmark (conc = 16, 32, 64, 65 & OOD 19, 27, 38, 53)
bash scripts/run_enterprise_4card.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

# 3. Run 4-card DP=2 x TP=2 Pure-HCCS Lossless BF16 benchmark (conc = 16, 32, 64, 65)
bash scripts/run_enterprise_dp2_tp2_bf16.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B
```
