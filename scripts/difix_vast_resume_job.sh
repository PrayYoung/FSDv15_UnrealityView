#!/usr/bin/env bash
set -euo pipefail
# The canonical Vast owner transfers the sealed critical return. Keep one
# resumable state file; Colab-specific HTTP backup chunks are unnecessary here.
export UNREALITY_RECOVERY_CHUNKS=0
exec bash scripts/difix_taesd_job.sh
