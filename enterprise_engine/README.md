# Regime-II Enterprise 4-Card Serving Engine (`DP=4 × TP=1`, Hybrid W8A8-MoE)

Standalone multi-concurrency serving engine for **Regime II (Enterprise Private Deployment, `B_global = 16 ~ 65+`)** on **4× Ascend 910B2C** for **`Qwen3-30B-A3B`**, designed cleanly alongside (and without modifying) the archived Scenario-1 engine in `musmith_npu/`.

## Architecture Highlights

1. **Topology-Aware `DP=4 × TP=1` Zero-RoCE Execution (`server_dp4.py`)**
   - On asymmetric 4-card nodes where `NPU6` sits outside the `HCCS` mesh (`SYS/PHB`), naive `TP=4` pays **15–18 ms/token** in cross-plane AllReduce tax.
   - Because Hybrid W8A8-MoE (`INT8` experts + `BF16` Attn/LMHead) fits in **~35 GB** on 1× 64 GB 910B2C (leaving ~25–29 GB for KV cache), `DP=4 × TP=1` turns every card into an autonomous **zero-communication** replica with a Least-Loaded Request Router.
2. **True Continuous Batching + Interleaved Chunked Prefill (`worker.py`, `kv_slot_pool.py`)**
   - Independent per-request sequence lengths & lowest-index KV slot reuse (`ContinuousKVSlotPool`).
   - Dedicated `scratch_pos = max_seq_len - 1` dummy KV sink keeps `max_seq_len` 128-aligned for CANN FIA while ensuring padded/mid-prefill slots in ACLGraph buckets never overwrite valid KV prefixes.
   - Interleaves `chunk_size=512` causal prefill chunks with running decode steps to eliminate Head-of-Line blocking.
3. **Workload-Aware DP-Solved ACLGraph Bucketing (`bucket_planner.py`)**
   - Respects Ascend 910B's hard Stream budget (`EE1023`, ≤ 7 captured ACLGraphs) by solving an exact Dynamic Program to place bucket sizes densely around the target operating band (e.g., `[1, 10, 13, 15, 17, 20, 24]` per replica), eliminating the power-of-2 `conc=64 → 65` cliff.
4. **Empirical Crossover-Aware Regime MoE Dispatch (`bench_crossover.py`)**
   - Automatically dispatches `T <= moe_crossover_t` to our custom Pure-AIC `IndexedCubeGemvInt8` + fused AIV dequant kernels, and `T > moe_crossover_t` (high-batch decode & chunked prefill) to CANN Token-Grouped W8A8 `npu_grouped_matmul`.

## Quick Start on 4× Ascend 910B2C

```bash
# 1. (If custom ops are not built in /tmp/musmith_ops_build yet)
python3 scripts/build_w8a8_kernels.py

# 2. Empirically measure your exact TP=1 W8A8 MoE crossover T
source /tmp/musmith_ops_build/env.sh
python3 enterprise_engine/bench_crossover.py --manifest /tmp/musmith_ops_build/manifest.json --device 0

# 3. Launch 4-card DP=4 benchmark across conc = 16, 32, 64, 65 (matching vllm-ascend 1024+256 setup)
MOE_CROSSOVER_T=12 bash scripts/run_enterprise_4card.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B
```
