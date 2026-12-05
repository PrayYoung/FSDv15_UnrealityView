#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
source scripts/difix_cuda_env.sh
case "$1" in
  reality_v4) .venv/bin/python scripts/benchmark_reality_v4.py --cache inputs/flying_scenes --adapter inputs/model_adapter.safetensors --output outputs/reality_painter_return/reality_v4 ;;
  painter) .venv/bin/python scripts/train_painter_lora.py --cache inputs/flying_scenes --adapter inputs/model_adapter.safetensors --output outputs/reality_painter_return/painter ;;
  *) exit 2 ;;
esac
