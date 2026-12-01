#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_PROGRESS_BARS=1 WANDB_MODE=disabled WANDB_SILENT=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
RETURN=outputs/hybrid_p25_v2_return
mkdir -p "$RETURN"
cp SOURCE_MANIFEST.json "$RETURN/source_manifest.json"
finish() {
  code=$?;trap - EXIT
  .venv/bin/python scripts/seal_return.py "$RETURN" || code=1
  exit "$code"
}
trap finish EXIT
.venv/bin/python scripts/cuda_preflight.py
timeout --signal=TERM --kill-after=60s 21600 .venv/bin/python scripts/train_hybrid_flying_v2.py --cache inputs/flying_scenes --output "$RETURN"
