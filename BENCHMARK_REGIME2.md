# Scenario 2 (Regime II: Enterprise Private Deployment `Conc = 16 ~ 65+`) Verified Benchmark Archive

**Model**: `Qwen3-30B-A3B` (48 layers, `H=2048`, `Nq=32`, `Nkv=4`, `D=128`, `E=128`, `TopK=8`, `I_moe=768`, `V=151936`)  
**Hardware**: Cloud 4× Ascend 910B2C node (64 GB HBM / card, 24 AIC + 48 AIV, 192 MB L2, asymmetric topology with `NPU6` isolated via `SYS/PHB` and `NPU9/13/15` connected via `HCCS`)  
**Workload**: Closed-loop continuous batching, `PromptL = 1024`, `GenL = 256`, `num_prompts = max(2 × Conc, 32)`, `--ignore-eos` (100% apples-to-apples parity with `vllm bench serve`)  
**Engine Code**: `enterprise_engine/` (standalone Regime-II engine; Scenario-1 `musmith_npu/` untouched)

---

## 1. Main End-to-End Results: 8-Point Full-Spectrum Comparison (`Conc = 16 ~ 65`, incl. OOD Irregular Batches)

All 8 concurrency points — both regular (`16, 32, 64, 65`) and irregular Out-of-Distribution (`19, 27, 38, 53`) — were evaluated with the **exact same unmodified default DP-solved 7-bucket ACLGraph configuration `[1, 4, 8, 13, 18, 23, 32]`** (zero per-concurrency tuning!).

### 1A. Output Throughput (`OutTok/s` ↑) & Decode Latency (`Mean TPOT` ↓)

| Concurrency `Conc` | Local `B_local` / Card | `vllm-ascend` `TP=4, EP=4` (BF16) | `vllm-ascend` `DP=4` (W8A8) | **Ours `Stage-4C` (`DP=4` W8A8)** | **Speedup vs `vllm-DP4`** (Tok/s / TPOT) | **Ours `PadWaste`** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`16`** | `4, 4, 4, 4` | — | `448.75` / `33.16 ms` | **`1024.21`** / **`13.64 ms`** | **`2.28×`** / **`2.43×`** | `0.40%` |
| **`19`** *(OOD)* | `5, 5, 5, 4` | — | `535.05` / `32.94 ms` | **`1077.82`** / **`15.41 ms`** | **`2.01×`** / **`2.14×`** | `32.46%` |
| **`27`** *(OOD)* | `7, 7, 7, 6` | — | `734.41` / `33.95 ms` | **`1382.32`** / **`17.28 ms`** | **`1.88×`** / **`1.96×`** | `16.06%` |
| **`32`** | `8, 8, 8, 8` | — | `825.80` / `35.77 ms` | **`1635.29`** / **`16.83 ms`** | **`1.98×`** / **`2.13×`** | `0.58%` |
| **`38`** *(OOD)* | `10, 10, 9, 9` | — | `978.23` / `35.73 ms` | **`1616.29`** / **`20.76 ms`** | **`1.65×`** / **`1.72×`** | `27.17%` |
| **`53`** *(OOD)* | `14, 13, 13, 13` | — | `1303.74` / `37.11 ms` | **`2105.22`** / **`22.01 ms`** | **`1.61×`** / **`1.69×`** | `7.81%` |
| **`64`** | `16, 16, 16, 16` | `1452.27` / `42.98 ms` | `1387.25` / `41.93 ms` | **`2183.16`** / **`25.77 ms`** | **`1.57×`** / **`1.63×`** *(vs `TP=4`: **`1.50×`**)* | `11.98%` |
| **`65`** *(Cliff)* | `17, 16, 16, 16` | `1042.03` (**`-28.2%`**) / `56.13 ms` | `1226.04` (**`-11.6%`**) / `49.37 ms` | **`2215.95`** (**`+1.5%`**) / **`25.85 ms`** | **`1.81×`** / **`1.91×`** *(vs `TP=4`: **`2.13×`**)* | `10.67%` |
| **8-Point Geomean** | — | — | — | — | **`1.84×`** / **`1.94×` (`-48%` TPOT)** | — |

### 1B. Time to First Token (`Mean TTFT` / `P99 TTFT` ↓)

| Concurrency `Conc` | `vllm-ascend` `DP=4` (`Mean` / `P99 TTFT`) | `vllm-ascend` `TP=4` (`Mean` / `P99 TTFT`) | **Ours `Stage-4C` (`Mean` / `P99 TTFT`)** | **`Mean TTFT` Speedup vs `vllm-DP4`** |
| :---: | :---: | :---: | :---: | :---: |
| **`16`** | `644.52 ms` / `982.50 ms` | — | **`410.70 ms`** / **`649.30 ms`** | **`1.57×`** *(P99 **`1.51×`**)* |
| **`19`** *(OOD)* | `663.59 ms` / `966.95 ms` | — | **`444.46 ms`** / **`781.37 ms`** | **`1.49×`** *(P99 **`1.24×`**)* |
| **`27`** *(OOD)* | `715.13 ms` / `1079.16 ms` | — | **`431.67 ms`** / **`812.45 ms`** | **`1.66×`** *(P99 **`1.33×`**)* |
| **`32`** | `768.61 ms` / `1179.31 ms` | — | **`464.92 ms`** / **`885.06 ms`** | **`1.65×`** *(P99 **`1.33×`**)* |
| **`38`** *(OOD)* | `789.97 ms` / `1227.03 ms` | — | **`518.47 ms`** / **`1126.50 ms`** | **`1.52×`** *(P99 **`1.09×`**)* |
| **`53`** *(OOD)* | `894.91 ms` / `1413.90 ms` | — | **`632.74 ms`** / `1559.59 ms` | **`1.41×`** |
| **`64`** | `1033.28 ms` / `2080.95 ms` | `281.30 ms` / `433.40 ms` | **`711.75 ms`** / **`1845.00 ms`** | **`1.45×`** *(P99 **`1.13×`**)* |
| **`65`** *(Cliff)* | `920.52 ms` / `1469.44 ms` | `1351.73 ms` / `4200.88 ms` | **`723.50 ms`** / `1833.59 ms` | **`1.27×`** *(vs `TP=4` P99 **`2.29×`**)* |

---

## 2. Step-by-Step Controlled Ablation (`v0` → `Stage-4A` → `Stage-4B` → `Stage-4C`)

Each stage isolated ONE architectural/kernel axis (Stages `4B` and `4C` kept the exact same 7-bucket list `[1, 4, 8, 13, 18, 23, 32]`):

| Stage | Incremental Addition | `conc=16` (`tok/s` / TPOT) | `conc=32` (`tok/s` / TPOT) | `conc=64` (`tok/s` / TPOT / P99 TTFT) | `conc=65` (`tok/s` / TPOT / Cliff) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **`v0` Skeleton** | Zero-RoCE `DP=4` + serial `[1,512]` chunk prefill + narrow DP buckets `[1,11,14,16,18,21,24]` | `402.43` / `37.86 ms` *(Pad 64.1%)* | `720.20` / `41.11 ms` *(Pad 29.2%)* | `1010.26` / `57.30 ms` / `3859.2 ms` | `997.23` / `57.79 ms` (`-1.3%`) |
| **`+ Stage-4A`** | New Op #8 `FusedQkNormRopeKvScatterVarPos` + 3-Tier Anchored DP Buckets `[1,4,8,13,18,23,32]` + `B>32` Eager Overflow | `964.88` / `14.95 ms` (**`+140%`**) | `1306.01` / `21.95 ms` (**`+81%`**) | `1363.40` / `41.76 ms` / `3420.8 ms` (**`+35%`**) | `1385.42` / `41.41 ms` (`+1.6%`) |
| **`+ Stage-4B`** | New Ops #9–11 `CompactGroupedCubeGemmInt8` Regime-II MoE Suite *(buckets unchanged)* | `953.65` / `15.07 ms` | `1387.63` / `20.08 ms` (`-1.87 ms`) | `1770.39` / `31.45 ms` / `3272.3 ms` (**`+30%`, `-10.31 ms`**) | `1810.04` / `30.98 ms` (**`+31%`, `-10.43 ms`**) |
| **`+ Stage-4C`** | Ragged Batched Chunked Prefill (`chunk=1024`, `budget=2048`, *buckets unchanged*) | **`1024.21`** / **`13.64 ms`** | **`1635.29`** / **`16.83 ms`** (**`+18%`**) | **`2183.16`** / **`25.77 ms`** / **`1845.0 ms`** (**`+23%`**, P99 `-44%`) | **`2215.95`** / **`25.85 ms`** (**`+1.5%` zero cliff**) |
| **Total Gain (`4C / v0`)** | End-to-end specialization speedup | **`2.55×`** | **`2.27×`** | **`2.16×`** *(TPOT **`2.22×`**)* | **`2.22×`** |

---

## 3. Empirical Regime I → Regime II Hardware Roofline Crossover (`bench_crossover.py`)

Measured on 1× Ascend 910B2C (`TP=1` Qwen3-30B-A3B W8A8 MoE: `E=128, K=8, H=2048, I=768`, `4.72 MB/expert`) inside ACLGraph:

| `B_local` | Unique Experts (`UniqExp` / 128) | Collision Reuse (`B×8 / UniqExp`) | Theoretical Weight SOL (`1.25 TB/s`) | Stage-3 `AgentCube` (1-row GEMV) | Official `CANN_GMM` (`E=128`) | Winner (Pre-Stage-4B) | Speedup |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`1`** | `8` | `1.00×` | `30.2 µs` | **`53.45 µs`** | `247.73 µs` | `AgentCube` | **`4.64×`** |
| **`2`** | `16` | `1.00×` | `60.4 µs` | **`75.28 µs`** | `258.72 µs` | `AgentCube` | **`3.44×`** |
| **`4`** | `27` | `1.19×` | `101.9 µs` | **`108.72 µs`** | `302.08 µs` | `AgentCube` | **`2.78×`** |
| **`8`** | `49` | `1.31×` | `184.9 µs` | **`253.68 µs`** | `376.68 µs` | `AgentCube` | **`1.48×`** |
| **`12`** | `67` | `1.43×` | `252.9 µs` | **`379.85 µs`** | `468.15 µs` | `AgentCube` | **`1.23×`** |
| **`16`** | `77` | `1.66×` | `290.6 µs` | **`453.13 µs`** | `500.43 µs` | `AgentCube` | **`1.10×`** |
| **`20`** | `93` | `1.72×` | `351.0 µs` | `587.13 µs` | **`574.32 µs`** | `CANN_GMM` | `1.02×` |
| **`24`** | `103` | `1.86×` | `388.8 µs` | `668.25 µs` | **`633.64 µs`** | `CANN_GMM` | `1.05×` |
| **`32`** | `110` | `2.33×` | `415.2 µs` | `813.55 µs` | **`676.37 µs`** | `CANN_GMM` | `1.20×` |

- **Exact Theory ↔ Silicon Match**: Roofline theory predicts the Regime I → II boundary at $B^* = E / K = 128 / 8 = \mathbf{16}$ (where expected tokens per expert reaches $1.0$). Empirical measurement hits **`B_local = 16`** on the nose!
- **Why Stage-4B (`CompactGroupedCubeGemmInt8`) Beat Both**: At `B_local = 16` (`UniqExp = 77`), `AgentCube` re-reads colliding weights `1.66×` (`128` passes instead of `77`), while `CANN_GMM` wastes time on `51` empty experts + 12 glue ops + BF16 GM round-trips. Packing colliding tokens (`m = 1..16`) into ONE `16×N` INT8 Cube fractal pass while skipping empty experts and fusing INT32→INT8/BF16 in L2 cut **48-layer end-to-end Decode TPOT by `-10.31 ms/step` (`41.76 → 31.45 ms`)**!

---

## 4. Complete Custom Ascend C Kernel Suite (11 Verified Kernels: Stages 2–4B)

| # | Kernel Name | Unit | Stage | Role |
| :-: | :--- | :---: | :---: | :--- |
| 1 | `FusedQkNormRopeKvScatter` | AIV | 2 | Scenario-1 shared-position QK-Norm + RoPE + KV Scatter (`10.6×–11.9×`) |
| 2 | `IndexedCubeGemv` | Pure AIC | 2 | Scenario-1 BF16 zero-empty-expert MoE Cube GEMV (`3.84×` vs GMM128) |
| 3 | `FusedTopkSoftmaxRenorm` | AIV | 2 / 4A | 6-in-1 UB-resident Router Top-8 + renorm (unlocked to `B <= 48` in Regime II) |
| 4 | `FusedMoeWeightedSum` | AIV | 2 | BF16 48-core weighted combine |
| 5 | `IndexedCubeGemvInt8` | Pure AIC | 3 | Regime-I (`B=1..4`) INT8 Cube GEMV (`4.64×` at `B=1`, `2.78×` at `B=4`) |
| 6 | `FusedDequantSwigluDynQuant` | AIV | 3 / 4B | 4-in-1 L2 INT32 → INT8 epilogue (reused unmodified in Stage-4B!) |
| 7 | `FusedDequantWeightedSum` | AIV | 3 | Regime-I L2 INT32 → BF16 weighted combine |
| 8 | **`FusedQkNormRopeKvScatterVarPos`** | AIV | **4A** | **Regime-II heterogeneous per-request `positions[B]` 10-in-1 kernel (UB-pinned weights + contiguous `(b,h)` RoPE caching across 48 AIV cores)** |
| 9 | **`FusedMoeCompactGroupInt8`** | AIV | **4B** | **48-core UB deterministic `O(P+E)` counting sort + empty-expert stripping + parallel INT8 token gather + `inv_perm`** |
| 10 | **`CompactGroupedCubeGemmInt8`** | Pure AIC | **4B** | **Regime-II (`B=5..48`) zero-empty-expert grouped INT8 Cube GEMM (`M <= 16` free fractal reuse, `-10.3 ms/step`!)** |
| 11 | **`FusedDequantGatherWeightedSum`** | AIV | **4B** | **48-core zero-atomic L2 INT32 → BF16 gather-dequant-combine via `inv_perm`** |

---

## 5. Key Systems Discovery: Why `vllm serve --data-parallel-size 4` Paid a Hidden `~15 ms` Sync Tax (Source-Verified)

Comparing our verified 1-card W8A8 `vllm-ascend` (`B=4`: `17.81 ms / 203.93 tok/s` → idealized 4× zero-sync = `815.7 tok/s`) against 4-card `vllm serve --data-parallel-size 4 --tensor-parallel-size 1` (`conc=16, B_local=4`: `33.16 ms / 448.75 tok/s`) exposed an architectural generality tax confirmed directly in vLLM V1 source code:

1. **MoE Flatten-TP Across DP (`vllm/model_executor/layers/fused_moe/config.py`)**: Even with `--tensor-parallel-size 1` and `--enable-expert-parallel` **OFF**, vLLM V1 treats MoE `--data-parallel-size 4` as **DP-Attention + Flatten-TP MoE (`flatten_tp_size = 4`)**, sharding MoE experts across all 4 cards and running **96 cross-card collectives/step** across the slow `NPU6` RoCE/SYS boundary (`~15 ms/step` overhead!).
2. **Lockstep Wave Execution & Every-Step DP Barrier (`vllm/v1/engine/core.py` `DPEngineCoreProc`, `vllm/v1/worker/dp_utils.py` `coordinate_batch_across_dp`)**: Every forward step executes `dist.all_reduce` across all 4 DP ranks, forcing (a) `synced_cudagraph_mode = min(all ranks)` (1 prefilling rank drops all 4 ranks out of ACLGraph!) and (b) `max_num_tokens = max(all ranks)` (at `conc=65`, the single `B=17→32` rank forces all 4 ranks to pad to `32`!).
3. **Decomposition of Our `2.28×` Gain at `conc=16`**:
   - **Topology-Aware Zero-Sync `DP=4` Elimination**: removes the `~15.3 ms/step` cross-plane collective/lockstep tax (`33.16 → ~17.8 ms`);
   - **Pure Single-Card Kernel & Scheduler Specialization**: beats even the idealized zero-sync 4× independent `vllm-ascend` (`17.81 ms / 815.7 tok/s`) by **`1.26×` throughput / `1.31×` TPOT (`13.64 ms / 1,024.2 tok/s`)**!
