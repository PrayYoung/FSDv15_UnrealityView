#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
export HF_HOME="$PWD/.cache/huggingface" HF_HUB_DISABLE_PROGRESS_BARS=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source scripts/difix_cuda_env.sh
RETURN=outputs/controlnet_unreality_return
mkdir -p "$RETURN"
finish() { code=$?;trap - EXIT; .venv/bin/python scripts/seal_return.py "$RETURN" || code=1;exit "$code"; }
trap finish EXIT
.venv/bin/python scripts/cuda_preflight.py
timeout --signal=TERM --kill-after=60s 5400 .venv/bin/python scripts/render_controlnet_unreality.py --cache inputs/flying_scenes --adapter inputs/model_adapter.safetensors --output "$RETURN"
