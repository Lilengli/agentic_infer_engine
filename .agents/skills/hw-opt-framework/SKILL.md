---
name: hw-opt-framework
description: >-
  Use this skill when optimizing LLM inference deployment, operators, quantization,
  graph fusion, runtime bucketing, or multi-card serving on Ascend NPUs (e.g., 910B2C)
  or accelerators. Guides the agent step-by-step through the L0-L5 bottom-up hardware
  optimization DAG (S0-S7) with mandatory Hard Gates (G0-G6) and msprof-driven
  closed-loop bottleneck diagnosis.
---

# Hardware Inference Optimization Framework (L0–L5 Agent Runbook)

Follow this directed build-and-verify workflow (`S0 → S7`) whenever optimizing LLM inference performance or deploying a model on Ascend NPUs / accelerators. **Never skip a Hard Gate (`G0–G6`)**; on failure, follow the rollback edge to the root-cause node.

Read the complete visual DAGs, mathematical formulas, and detailed gate criteria in [references/framework_spec.md](./references/framework_spec.md).

## State Bus Directory

Store all intermediate structured state files in a run workspace (default: `hw_opt_runs/<run_name>/`):
- `00_hw_profile.json` (`S0` / `L0`)
- `01_parallel_plan.json` (`S1` / `L5.1`)
- `02_precision_dag.json` (`S2` / `L1 ↔ L0`)
- `03_fusion_plan.json` (`S3` / `L3`)
- `04_kernel_bench.json` (`S4-S5` / `L4.2a + L2`)
- `05_runtime_config.json` (`S6` / `L4`)
- `06_e2e_audit_report.json` (`S7` / `L5 + G6`)

## Step-by-Step Execution Procedure

### Phase 0 — `S0` (`L0`: Hardware Profile, 2-Level Memory & SOL Anchor)
1. Probe hardware specs, `npu-smi info -t topo` HCCS islands, and capacity bounds:
   ```bash
   python -m hw_opt_framework probe-l0 \
     --out-dir hw_opt_runs/default \
     --model-preset qwen3-30b-a3b \
     --batch 16 --seq-len 1280
   ```
   *(On CPU without NPU, pass `--topo-preset 910b2c_4card_2x2` or `--topo-file <topo.txt>`.)*
2. Verify **Gate `G0`**:
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G0
   ```

### Phase 1 — `S1` & `S2` (`L5.1` Parallel Skeleton + `L1 ↔ L0` Precision/Layout Injection)
1. Plan topology-aware parallelism (`DP > intra-island TP > on-demand EP > inter-island PP`) and inject `AllReduce` barriers + `Quant/Dequant` nodes back into the `L0` DAG:
   ```bash
   python -m hw_opt_framework plan-s1-s2 \
     --run-dir hw_opt_runs/default \
     --model-preset qwen3-30b-a3b \
     --precision w8a8 \
     --batch-local 16 --seq-len 1280 --max-seq-len 4096
   ```
2. Verify **Gate `G1`** (checks HBM capacity `<= 92%`, zero cross-slow-link TP/EP, real-weight flag, and vendor quant shape cliffs):
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G1
   ```
   - On capacity or slow-link FAIL → revise `S1` (`DP/TP/PP/precision`).
   - On accuracy or shape-cliff FAIL → revise `S2` (keep sensitive modules like `router_norm`/`lm_head` in BF16).

### Phase 2 — `S3` (`L3`: Periodic Ring DAG Exhaustive Fusion & HBM Search)
1. Run exact DP fusion search across the Periodic Ring DAG (`Layer[L].Tail → Layer[L+1].Head`) under `L0.2` SRAM and convexity pruning:
   ```bash
   python -m hw_opt_framework search-l3 --run-dir hw_opt_runs/default
   ```
2. Inspect `03_fusion_plan.json` for:
   - Exact legal candidate subgraph count (typically 40–120);
   - Selected fused subgraphs (including cross-layer wrap-around boundary fusions);
   - Reference 48-layer DRAM traffic `Q_DRAM_ref` vs unfused baseline and peak activation memory drop.
3. Verify **Gate `G2`**:
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G2
   ```

### Phase 3 — `S4` & `S5` (`L4.2a` VarLen Variant Selection + `L2` Kernel Micro-Architecture)
1. Select the top-$m$ ($m \le 4$) kernel variants minimizing Expected Regret over the variable-length workload distribution $P(B, S)$ and solve optimal static buckets ($\le G_{\max}$):
   ```bash
   python -m hw_opt_framework plan-l4 \
     --run-dir hw_opt_runs/default \
     --scenario enterprise
   ```
2. Implement/tune ONLY the fused subgraphs from `03_fusion_plan.json` and variants from `S4`, enforcing:
   - **L2.1**: 1:2 AIC↔AIV mapping & `MIX_AIC_1_2` symmetric tile pipelining;
   - **L2.2**: Scenario-specific memory access specialization + `cu_seqlens`/`seq_lens` device-side pointer hiding;
   - **L2.3**: General $N$-stage Multi-Buffering ($N_{\text{buf}} \in \{2,3,4\}$) jointly searched with Tile size + 24-AIC/48-AIV wave balancing;
   - **L2.4**: Full tile-level (`V_MTE2`, `MTE3_S`), cross-core (`CrossCore`), and inter-op sync hygiene + Zero-D2H-Sync.
3. Record kernel microbench, numerical parity, and boundary stress results in `04_kernel_bench.json`, then verify **Gate `G3`**:
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G3
   ```

### Phase 4 — `S6` (`L4`: Execution Graph, KV Governance & Scenario Playbook)
1. Capture static `ACLGraph` buckets (`<= max_static_graphs`), wire static scratchpads, Ragged/Token-Budget packing, Shared-Prefix KV Clone / O(1) Slot Compaction, and scenario-specific policy (`low_batch`, `enterprise`, `rl_rollout`, `long_context`).
2. Run 3-level accuracy verification (48-layer full-vocab logit fidelity vs unfused ref, multi-step greedy/CB invariance, cross-framework parity vs vLLM) and record results in `05_runtime_config.json`.
3. Verify **Gate `G4`**:
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G4
   ```

### Phase 5 — `S7` (`L5`: Multi-Card Overlap, Load Balancing, Fairness Audit & Closed-Loop Diagnosis)
1. Deploy with zero cross-DP lockstep, vocab-sharded Top-K/logsumexp, per-replica `HCCL_IF_BASE_PORT` & CPU NUMA pinning, multi-dimensional load-aware routing / LPT / hot-expert balancing, and PD disaggregation check (`>= 8` cards).
2. Run fair real-weight benchmark + `msprof` telemetry (`--sys-hardware-mem=on`, `L2Cache`, `PipeUtilization`), write `06_e2e_audit_report.json`, and validate **Gate `G5`** & **Closed-Loop Diagnosis (`G6`)**:
   ```bash
   python -m hw_opt_framework validate-gate --run-dir hw_opt_runs/default --gate G5
   python -m hw_opt_framework diagnose --run-dir hw_opt_runs/default
   ```
3. If `diagnose` returns a rollback node (`S2`/`S3`/`S5`/`S6`/`S7`), apply ONLY the targeted optimization for that bottleneck and re-validate from that node forward until `G6 CONVERGED`.
