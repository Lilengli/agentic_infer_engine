#!/usr/bin/env bash
set -euo pipefail

# Regime-II 4-Card Enterprise Serving Launcher (DP=4 x TP=1 Hybrid W8A8-MoE, Zero-RoCE)
# Usage:
#   bash scripts/run_enterprise_4card.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

MODEL_DIR="${1:-/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B}"
MANIFEST="${MANIFEST:-/tmp/musmith_ops_build/manifest.json}"
ENV_SH="${ENV_SH:-/tmp/musmith_ops_build/env.sh}"

if [ -f "${ENV_SH}" ]; then
  echo "[run] Sourcing custom Ascend C op environment: ${ENV_SH}"
  # shellcheck disable=SC1090
  source "${ENV_SH}"
else
  echo "[run][WARN] ${ENV_SH} not found; run scripts/build_w8a8_kernels.py first for custom Cube kernels!"
fi

# Zero cross-card communication: ensure RoCE is never engaged
unset HCCL_INTRA_ROCE_ENABLE || true
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# Step 1 (optional): Sweep exact TP=1 W8A8 MoE crossover T if CROSSOVER_SWEEP=1
if [ "${CROSSOVER_SWEEP:-0}" = "1" ]; then
  echo "[run] Sweeping empirical TP=1 W8A8 MoE crossover T on NPU:0..."
  python3 enterprise_engine/bench_crossover.py --manifest "${MANIFEST}" --device 0
fi

# Step 2: Run 4-card DP=4 Continuous Batching + Chunked Prefill benchmark (conc = 16, 32, 64, 65)
python3 enterprise_engine/bench_enterprise_4card.py \
  --model "${MODEL_DIR}" \
  --devices 0 1 2 3 \
  --quant w8a8 \
  --manifest "${MANIFEST}" \
  --concurrencies ${CONCURRENCIES:-16 32 64 65} \
  --prompt-len "${PROMPT_LEN:-1024}" \
  --gen-len "${GEN_LEN:-256}" \
  --max-slots "${MAX_SLOTS:-48}" \
  --max-graph-batch "${MAX_GRAPH_BATCH:-32}" \
  --max-seq-len "${MAX_SEQ_LEN:-1536}" \
  --chunk-size "${CHUNK_SIZE:-1024}" \
  --prefill-token-budget "${PREFILL_TOKEN_BUDGET:-2048}" \
  --max-buckets "${MAX_BUCKETS:-7}" \
  --moe-crossover-t "${MOE_CROSSOVER_T:-16}"
