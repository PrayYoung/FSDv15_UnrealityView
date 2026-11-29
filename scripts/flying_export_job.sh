#!/usr/bin/env bash
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$PWD/.cache/huggingface"
export HF_HUB_DISABLE_PROGRESS_BARS=1 HF_XET_NUM_CONCURRENT_RANGE_GETS=4 HF_XET_CHUNK_CACHE_SIZE_BYTES=0
export WANDB_MODE=disabled WANDB_SILENT=true
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 NUMEXPR_NUM_THREADS=4
RETURN=outputs/flying_cache_return
mkdir -p "$RETURN"
cp SOURCE_MANIFEST.json "$RETURN/source_manifest.json"
cp .cache/flying_cache_preflight.json "$RETURN/cache_preflight.json"
cp .cache/fitting_guard_preflight.json "$RETURN/fitting_guard_preflight.json"
if [ -f .cache/apt_https_preflight.json ]; then cp .cache/apt_https_preflight.json "$RETURN/apt_https_preflight.json"; fi
finish() {
  code=$?;trap - EXIT
  # Capture any final fit even when timeout interrupted evaluation or rendering.
  .venv/bin/python -m tools.chase_3dgs.flying_recovery --output "$RETURN" || code=1
  .venv/bin/python scripts/seal_return.py "$RETURN" || code=1
  exit "$code"
}
trap finish EXIT
source scripts/difix_cuda_env.sh
.venv/bin/python scripts/cuda_preflight.py
CHUNK=$(.venv/bin/python -c 'import json;print(json.load(open("inputs/chunk.json"))["id"])')
timeout --signal=TERM --kill-after=60s 28800 .venv/bin/python -m tools.chase_3dgs.flying_chunk --chunk "$CHUNK" --output "$RETURN"
