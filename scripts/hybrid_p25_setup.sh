#!/usr/bin/env bash
set -euo pipefail
if ! command -v uv >/dev/null 2>&1; then
  curl --fail --location --silent --show-error https://astral.sh/uv/install.sh -o /tmp/unrealityview-uv-install.sh
  sh /tmp/unrealityview-uv-install.sh
fi
export PATH="$HOME/.local/bin:$PATH"
timeout --signal=TERM --kill-after=30s 1200 uv sync --locked --no-dev
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python scripts/cuda_preflight.py
