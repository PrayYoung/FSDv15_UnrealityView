#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_PROGRESS_BARS=1 WANDB_MODE=disabled WANDB_SILENT=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
source scripts/difix_cuda_env.sh
RETURN=outputs/difix_taesd_return
mkdir -p "$RETURN"
cp SOURCE_MANIFEST.json "$RETURN/source_manifest.json"
finish() {
  code=$?;trap - EXIT
  .venv/bin/python scripts/seal_return.py "$RETURN" || code=1
  exit "$code"
}
trap finish EXIT
.venv/bin/python scripts/cuda_preflight.py
resume_args=()
if [[ -f inputs/resume/resume_latest.pt ]]; then resume_args=(--resume inputs/resume); fi
timeout --signal=TERM --kill-after=60s 14400 .venv/bin/python scripts/train_difix_taesd_flying.py --cache inputs/flying_scenes --output "$RETURN" "${resume_args[@]}"
