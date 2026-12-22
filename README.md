# µSmith-Ascend: Scenario-1 Specialized Serving Engine for Qwen3-30B-A3B (4× Ascend 910B2C)

A clean-slate, µSmith-inspired specialized LLM inference engine built specifically for **Scenario 1 (Personal / Local / Low-Concurrency `B = 1..4`)** on **Ascend 910B2C**, designed to eliminate the "generality tax" of general-purpose engines (`vllm-ascend`) and serve as the target platform for Agent-generated Ascend C kernel specialization.

> 📊 **Verified Hardware Results**: See [BENCHMARK_SCENARIO1.md](BENCHMARK_SCENARIO1.md) for the complete Scenario-1 archive (**1-Card W8A8 `7.54 ms / 132.6 tok/s` = `1.78×` faster TPOT & `1.93×` higher throughput than same-card `vllm-ascend`**; **2-Card HCCS BF16 `8.28 ms` = `1.42×` faster than same-2-card `vllm-ascend`**; **7 verified custom Ascend C kernels**).

## Architecture: Eliminating the Generality Tax

| Dimension | Generic `vllm-ascend` | `musmith-ascend-qwen3` (Scenario-1 Specialized) |
| :--- | :--- | :--- |
| **Parallelism** | `TP=4 + EP=4` (2× AllToAll/layer + severe `B=1` expert imbalance) | **Pure `TP=4` on Attention & MoE** (1× 4 KB AllReduce/layer, 100% load balanced across 4 NPUs) |
| **MoE Execution (`B=1..4`)** | 128-expert GroupedMatmul (120 empty experts at `B=1`!) | **Zero-Skip Compact BMM** (touches ONLY the 8 active experts; ACLGraph-capturable) |
| **KV Cache** | PagedAttention block tables + slot-mapping kernels | **Static Contiguous KV Pool** `[L, max_B, N_kv, max_S, D]` (~768 MB/NPU, zero indirection) |
| **Graph Execution** | Sparse power-of-2 buckets `[1,4,8,16,32,64,128]` (padding cliff) | **Exact-Batch Single ACLGraph** (captures only `B=1,2,4` on demand, zero padding) |
| **Stage-2 Extension** | Generic CANN ops | Plug-in slot `musmith_npu/kernels/` for Agent-generated Ascend C fused microkernels |

## Quickstart on 4× Ascend 910B2C

### 1. Run End-to-End Generation + Scenario-1 Benchmark (`B = 1, 2, 4`)
```bash
cd /path/to/musmith-ascend-qwen3
bash scripts/run_4card.sh scripts/run_generate.py \
  --model-dir /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --batch-sizes 1,2,4 \
  --prompt-len 1024 \
  --gen-len 128
```

### 2. Run Stage-1 Per-Op Decode Profiler (Find Exact Hotspots for Stage-2 Agent)
```bash
bash scripts/run_4card.sh scripts/profile_b1_decode.py \
  --model-dir /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --batch-size 1 \
  --kv-len 1024
```

### 3. Apples-to-Apples Comparison vs `vllm-ascend` (`B = 1, 2, 4`)
Start `vllm serve` on the same 4× 910B2C (with `HCCL_INTRA_ROCE_ENABLE=1`), then run:
```bash
vllm bench serve \
  --backend vllm \
  --model /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --tokenizer /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B \
  --dataset-name random \
  --random-input-len 1024 \
  --random-output-len 128 \
  --num-prompts 8 \
  --max-concurrency 1   # repeat for 2 and 4
```

### 4. Local CPU Smoke Test (No NPU Required)
```bash
python3 tests/test_tiny_mock.py
```
