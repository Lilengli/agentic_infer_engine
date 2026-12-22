#!/usr/bin/env bash
set -euo pipefail

# One-command 4-card Ascend 910B2C launcher for µSmith-Ascend Qwen3-30B-A3B
# Usage:
#   bash scripts/run_4card.sh scripts/run_generate.py --batch-sizes 1,2,4 --prompt-len 1024 --gen-len 128
#   bash scripts/run_4card.sh scripts/profile_b1_decode.py --batch-size 1 --kv-len 1024

export HCCL_INTRA_ROCE_ENABLE=1
export ASCEND_RT_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-0,1,2,3}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT="${MASTER_PORT:-29517}"

if [[ -f "/tmp/musmith_ops_build/env.sh" ]]; then
  # shellcheck source=/dev/null
  source /tmp/musmith_ops_build/env.sh
fi

SCRIPT="${1:?Please specify a python script to run}"
shift

torchrun \
  --nproc_per_node=4 \
  --master_addr="${MASTER_ADDR}" \
  --master_port="${MASTER_PORT}" \
  "${SCRIPT}" "$@"
