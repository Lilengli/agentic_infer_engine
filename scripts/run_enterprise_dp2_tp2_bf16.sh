#!/usr/bin/env bash
set -euo pipefail

# Regime-II 4-Card Lossless BF16 Launcher for 2+2 Symmetric HCCS Topology (DP=2 x TP=2, Zero-RoCE!)
#   Replica 0 -> logical NPUs (0, 1) [e.g. NPU3 <-> NPU5 pure HCCS]
#   Replica 1 -> logical NPUs (2, 3) [e.g. NPU12 <-> NPU14 pure HCCS]
#
# Usage:
#   bash scripts/run_enterprise_dp2_tp2_bf16.sh /inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B

MODEL_DIR="${1:-/inspire/sj-ssd3/global_public/public_models/Qwen3-30B-A3B}"
MANIFEST="${MANIFEST:-/tmp/musmith_ops_build/manifest.json}"
ENV_SH="${ENV_SH:-/tmp/musmith_ops_build/env.sh}"

if [ -f "${ENV_SH}" ]; then
  echo "[run] Sourcing custom Ascend C op environment: ${ENV_SH}"
  # shellcheck disable=SC1090
  source "${ENV_SH}"
else
  echo "[run][WARN] ${ENV_SH} not found; run scripts/build_regime2_moe_kernels.py --rebuild-all first!"
fi

# Strictly disable cross-plane RoCE: each DP replica communicates ONLY inside its pure HCCS pair!
unset HCCL_INTRA_ROCE_ENABLE || true
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True

# Under DP=2, conc = 16 / 32 / 64 / 65 maps to B_local = 8 / 16 / 32 / 33 per TP=2 replica!
# Default 7 Stream-safe buckets [1, 8, 16, 24, 32, 34, 40] + Eager Overflow up to max_slots=64 (128 global)!
python3 enterprise_engine/bench_enterprise_4card.py \
  --model "${MODEL_DIR}" \
  --devices 0 1 2 3 \
  --tp-size 2 \
  --quant bf16 \
  --manifest "${MANIFEST}" \
  --concurrencies ${CONCURRENCIES:-16 32 64 65} \
  --prompt-len "${PROMPT_LEN:-1024}" \
  --gen-len "${GEN_LEN:-256}" \
  --max-slots "${MAX_SLOTS:-64}" \
  --max-graph-batch "${MAX_GRAPH_BATCH:-40}" \
  --max-seq-len "${MAX_SEQ_LEN:-1536}" \
  --chunk-size "${CHUNK_SIZE:-1024}" \
  --prefill-token-budget "${PREFILL_TOKEN_BUDGET:-8192}" \
  --buckets ${BUCKETS:-1 8 16 24 32 34 40} \
  --moe-crossover-t "${MOE_CROSSOVER_T:-16}"
