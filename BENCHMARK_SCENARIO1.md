# Scenario 1 (Regime I: Low-Concurrency `B = 1..4`) Verified Benchmark Archive

**Model**: `Qwen3-30B-A3B` (48 layers, `H=2048`, `Nq=32`, `Nkv=4`, `D=128`, `E=128`, `TopK=8`, `I_moe=768`, `V=151936`)  
**Hardware**: Cloud 4× Ascend 910B2C node (64 GB HBM / card, 24 AIC + 48 AIV, 192 MB L2, 1.6 TB/s peak / ~1.25 TB/s practical HBM BW)  
**Workload**: `PromptL = 1024`, `GenL = 128` (`--ignore-eos` on `vllm bench serve` for 100% apples-to-apples parity)

---

## 1. Asymmetric Cloud Container Hardware Topology (`npu-smi info -t topo`)

```text
           NPU6(0)    NPU9(1)    NPU13(2)   NPU15(3)   CPU Affinity
NPU6 (0)   X          SYS        PHB        PHB        48-95,144-191
NPU9 (1)   SYS        X          HCCS       HCCS       0-47,96-143
NPU13(2)   PHB        HCCS       X          HCCS       48-95,144-191
NPU15(3)   PHB        HCCS       HCCS       X          48-95,144-191
```

* **Key Finding**: Logical card `0` (`NPU6`) is an isolated island (`SYS/PHB`), forcing naive 4-card `TP=4` onto cross-plane RoCE (`HCCL_INTRA_ROCE_ENABLE=1`), consuming **10.0–18.4 ms/token** (50%–65% of decode latency!) for 96× 4 KB AllReduces.
* Logical cards `2, 3` (`NPU13, NPU15`) share **direct HCCS + identical CPU NUMA (`48-95,144-191`)**.

---

## 2. Main End-to-End Results: Strict Apples-to-Apples vs Official `vllm-ascend`

### 2A. Strict Same-1-Card W8A8 (`NPU13`, `TP=1`, Hybrid W8A8-MoE + BF16-Attn/LMHead, Exact-Bucket ACLGraph)

| Batch `B` | Metric | Official `vllm-ascend` (1-Card W8A8) | **µSmith-Ascend (Ours, 1-Card W8A8)** | Speedup (Ours / vLLM) |
| :---: | :--- | :---: | :---: | :---: |
| **`B = 1`** | **TTFT (ms)** ↓ | `158.83 ms` *(Med `136.38`)* | **`126.97 ms`** | **`1.25×` faster** |
| **`B = 1`** | **Pure Decode TPOT (ms)** ↓ | `13.42 ms` | **`7.54 ms`** (`157.1 µs/layer`) | **`1.78×` faster (`-43.8%`)** |
| **`B = 1`** | **Output tok/s** ↑ | `68.68` *(Peak `74.00`)* | **`132.61 tok/s`** | **`1.93×` vs Mean / `1.79×` vs Peak** |
| **`B = 2`** | **Pure Decode TPOT (ms)** ↓ | `15.28 ms` | **`9.54 ms`** | **`1.60×` faster (`-37.6%`)** |
| **`B = 2`** | **Output tok/s** ↑ | `118.74` *(Peak `130.00`)* | **`209.60 tok/s`** | **`1.77×` vs Mean / `1.61×` vs Peak** |
| **`B = 4`** | **Pure Decode TPOT (ms)** ↓ | `17.81 ms` | **`12.61 ms`** | **`1.41×` faster (`-29.2%`)** |
| **`B = 4`** | **Output tok/s** ↑ | `203.93` *(Peak `228.00`)* | **`317.30 tok/s`** | **`1.56×` vs Mean / `1.39×` vs Peak** |

### 2B. Strict Same-2-Card Pure-HCCS BF16 (`NPU13+15`, `TP=2`, Exact-Bucket ACLGraph)

| Batch `B` | Metric | Official `vllm-ascend` (2-Card BF16, `TP=2, EP=2`) | **µSmith-Ascend (Ours, 2-Card BF16, `TP=2`)** | Speedup (Ours / vLLM) |
| :---: | :--- | :---: | :---: | :---: |
| **`B = 1`** | **Pure Decode TPOT (ms)** ↓ | `11.74 ms` | **`8.28 ms`** (`172.5 µs/layer`) | **`1.42×` faster (`-29.5%`)** |
| **`B = 1`** | **Output tok/s** ↑ | `79.63` *(Peak `86.0`)* | **`120.78 tok/s`** | **`1.52×` vs Mean / `1.40×` vs Peak** |
| **`B = 2`** | **Pure Decode TPOT (ms)** ↓ | `13.64 ms` | **`9.65 ms`** | **`1.41×` faster (`-29.3%`)** |
| **`B = 2`** | **Output tok/s** ↑ | `136.11` *(Peak `152.0`)* | **`207.19 tok/s`** | **`1.52×` vs Mean / `1.36×` vs Peak** |
| **`B = 4`** | **Pure Decode TPOT (ms)** ↓ | `16.34 ms` | **`11.48 ms`** | **`1.42×` faster (`-29.7%`)** |
| **`B = 4`** | **Output tok/s** ↑ | `224.86` *(Peak `260.0`)* | **`348.54 tok/s`** | **`1.55×` vs Mean / `1.34×` vs Peak** |

### 2C. Full Specialization Progression (Naive 4-Card Container → 1-Card Specialized W8A8)

| Stage / System | NPUs | Precision | `B=1` TTFT | `B=1` TPOT (`tok/s`) | `B=2` TPOT (`tok/s`) | `B=4` TPOT (`tok/s`) | Perf/NPU (`B=1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Naive `vllm-ascend` (`TP=4, EP=4`, RoCE) | 4 | BF16 | `128.29 ms` | `18.87 ms` (`50.7`) | `20.44 ms` (`93.6`) | `22.14 ms` (`171.1`) | `1.00×` |
| Topology-Aware `vllm-ascend` (`TP=2, EP=2`, HCCS) | 2 | BF16 | `116.13 ms` | `11.74 ms` (`79.6`) | `13.64 ms` (`136.1`) | `16.34 ms` (`224.9`) | `3.14×` |
| 1-Card `vllm-ascend` (`TP=1`, W8A8_DYNAMIC) | 1 | W8A8-MoE | `158.83 ms` | `13.42 ms` (`68.7`) | `15.28 ms` (`118.7`) | `17.81 ms` (`203.9`) | `5.42×` |
| Ours Stage-0 (Skeleton, 4-Card RoCE, no custom ops) | 4 | BF16 | `915.00 ms` | `23.63 ms` (`42.3`) | `28.05 ms` (`71.3`) | `32.10 ms` (`124.6`) | `0.83×` |
| Ours Stage-2 (`TP=2`, HCCS, K1+K2) | 2 | BF16 | `134.80 ms` | `10.54 ms` (`94.9`) | `11.96 ms` (`167.2`) | `14.05 ms` (`284.7`) | `3.74×` |
| Ours Stage-2 FULL (`TP=2`, HCCS, K1–K4 + KV Window) | 2 | BF16 | `131.02 ms` | `8.28 ms` (`120.8`) | `9.65 ms` (`207.2`) | `11.48 ms` (`348.5`) | `4.76×` |
| **Ours Stage-3 FULL (`TP=1`, 0 Comm, K1–K7 W8A8)** | **1** | **W8A8-MoE** | **`126.97 ms`** | **`7.54 ms` (`132.6`)** | **`9.54 ms` (`209.6`)** | **`12.61 ms` (`317.3`)** | **`10.46×`** |

---

## 3. Custom Ascend C Kernel Suite (7 Verified Kernels) & Microbenchmarks

| # | Kernel | Hardware Unit | Target Bottleneck | Verified Microbench Result |
| :-: | :--- | :---: | :--- | :--- |
| 1 | `FusedQkNormRopeKvScatter` | AIV (per-head parallel) | 15 unfused QK-Norm/RoPE/KV ops (`265 µs` Eager) | **`24.0–25.0 µs`** (**`10.61×–11.86×`** Eager speedup, `L2Rel ~3.1e-3`, `V_MaxAbs=0`) |
| 2 | `IndexedCubeGemv` | Pure AIC Cube (`24 AIC`) | 120 empty experts + 3× `index_select` weight copy | **`52.23 / 60.38 / 75.59 µs`** (`B=1/2/4` ACLGraph): **`3.84×` vs CANN GMM128**, **`1.53×–1.78×` vs BMM**, **`L2Rel=0.00`** |
| 3 | `FusedTopkSoftmaxRenorm` | AIV (UB-resident) | 6 unfused Router ops on 128 logits | 1-op exact Top-8 + renorm (`INT64` idx + `BF16` weights) |
| 4 | `FusedMoeWeightedSum` | AIV (2D 32–48 cores) | `[B, K, H]` intermediate GM traffic | 1-op `Axpy` weighted combine |
| 5 | `IndexedCubeGemvInt8` | Pure AIC INT8 (`512 TOPS`) | 50% MoE weight HBM vs BF16 + zero empty experts | Combined W8A8 MoE (`K5+K6+K7`): **`42.50 / 54.75 / 74.37 µs`** (`B=1/2/4` ACLGraph) → **`5.75×` vs CANN W8A8 GMM128 (`244.25 µs`)**, **`1.07×` vs BF16 AgentCube** |
| 6 | `FusedDequantSwigluDynQuant` | AIV (L2 INT32→INT8) | 4 ops (`dequant + swiglu + dyn_quant`) | Eliminates BF16 GM round-trip |
| 7 | `FusedDequantWeightedSum` | AIV (2D 32–48 cores) | 4 ops (`dequant + mul + sum`) | Eliminates `[B, K, H]` BF16 GM round-trip |

---

## 4. Key Non-Obvious Ascend 910B2C Hardware Discoveries

1. **Empty-Expert Cliff**: Official CANN `npu_grouped_matmul` on `E=128` at `B=1` (120 empty experts) takes **`200.5 µs` (BF16)** / **`244.3 µs` (W8A8)** — our zero-copy zero-empty-expert Pure-AIC kernels beat it by **`3.84×` (BF16)** and **`5.75×` (W8A8)**.
2. **AIC vs AIV Heterogeneity**: Pure AIV zero-copy MoE GEMV hit the 5.6 TFLOP/s AIV compute wall at `B=4` (`208.3 µs`), whereas Pure-AIC `IndexedCubeGemv` (256–512 TFLOP/s) scaled to `75.6 µs` (**`2.76×` faster**).
3. **CANN `npu_quant_matmul` Large-`N` Cliff (`N > 65535`)**: Quantizing `lm_head` (`N = 75,968` on TP=2) caused `npu_quant_matmul` to explode from **`219.3 µs` (BF16 `F.linear`) → `5,082.6 µs` (`23.2×` slower, `+4.86 ms` on TP=2 and `+8.5 ms` on TP=1!)**. Keeping `lm_head` + tiny Attention `wqkv/wo` in BF16 (Hybrid W8A8-MoE) instantaneously dropped 1-card TPOT from `15.07 ms → 7.54 ms`.
4. **Speed-of-Light (SOL) Audit**:
   * **2-Card BF16 (`8.28 ms`)**: `3.105 GB` min HBM/card (`2.48 ms` practical BW + `~2.5 ms` HCCS + `~1.0 ms` dispatch ≈ `~6.0 ms` Practical SOL) → **`~72%–75%` Practical SOL** (vs `vllm-ascend` `~51%`).
   * **1-Card W8A8 (`7.54 ms`)**: `4.372 GB` min HBM/card (`3.50 ms` practical BW + `0 ms` comm + `~1.5 ms` dispatch ≈ `~5.0 ms` Practical SOL) → **`580 GB/s` effective end-to-end system bandwidth (`~66%–70%` Practical SOL)**!
