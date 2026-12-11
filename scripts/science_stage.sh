#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
source scripts/difix_cuda_env.sh
case "$1" in
  painter_v2) script=scripts/train_painter_lora_v2.py ;;
  depth_accel) script=scripts/benchmark_depth_frontend.py ;;
  depth_accel_v2) script=scripts/benchmark_depth_frontend_v2.py ;;
  style_distill_v1) script=scripts/train_style_distill_lora.py ;;
  native_ingest_v1)
    uv pip install --python .venv/bin/python "fsspec[http]>=2024.10,<2027"
    script=scripts/benchmark_native_camera_ingest.py
    ;;
  style_distill_v2) script=scripts/train_style_distill_lora_v2.py ;;
  reserved_test_8scenes)
    uv pip install --python .venv/bin/python "fsspec[http]>=2024.10,<2027"
    mkdir -p outputs/science_return
    exec .venv/bin/python scripts/evaluate_reserved_test_8scenes.py \
      --adapter inputs/model_adapter.safetensors \
      --styles-dir inputs/styles \
      --output outputs/science_return
    ;;
  *) exit 2 ;;
esac
mkdir -p outputs/science_return
.venv/bin/python "$script" --cache inputs/flying_scenes --adapter inputs/model_adapter.safetensors --output outputs/science_return
