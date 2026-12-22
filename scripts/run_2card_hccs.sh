#!/usr/bin/env bash
set -euo pipefail

# One-command 2-card Pure-HCCS (zero RoCE, same CPU NUMA!) launcher for µSmith-Ascend Qwen3-30B-A3B
# Usage:
#   bash scripts/run_2card_hccs.sh scripts/run_generate.py --batch-sizes 1,2,4 --prompt-len 1024 --gen-len 128

unset HCCL_INTRA_ROCE_ENABLE
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-2,3}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29519}"

if [[ -f "/tmp/musmith_ops_build/env.sh" ]]; then
  # shellcheck source=/dev/null
  source /tmp/musmith_ops_build/env.sh
fi

SCRIPT="${1:?Please specify a python script to run}"
shift

torchrun \
  --nproc_per_node=2 \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${SCRIPT}" "$@"
