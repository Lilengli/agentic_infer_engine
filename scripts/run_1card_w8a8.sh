#!/usr/bin/env bash
set -euo pipefail

# One-command SINGLE-CARD (TP=1, ZERO HCCL, ZERO AllReduce!) W8A8 launcher for Qwen3-30B-A3B (~31 GB HBM!)
# Usage:
#   bash scripts/run_1card_w8a8.sh scripts/run_generate.py --batch-sizes 1,2,4 --prompt-len 1024 --gen-len 128

unset HCCL_INTRA_ROCE_ENABLE
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-2}"

if [[ -f "/tmp/musmith_ops_build/env.sh" ]]; then
  # shellcheck source=/dev/null
  source /tmp/musmith_ops_build/env.sh
fi

SCRIPT="${1:?Please specify a python script to run}"
shift

python3 -u "${SCRIPT}" --quant w8a8 "$@"
