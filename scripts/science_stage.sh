#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
source scripts/difix_cuda_env.sh
case "$1" in
  painter_v2) script=scripts/train_painter_lora_v2.py ;;
  depth_accel) script=scripts/benchmark_depth_frontend.py ;;
  *) exit 2 ;;
esac
mkdir -p outputs/science_return
.venv/bin/python "$script" --cache inputs/flying_scenes --adapter inputs/model_adapter.safetensors --output outputs/science_return
