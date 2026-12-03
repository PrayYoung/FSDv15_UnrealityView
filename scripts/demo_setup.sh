#!/usr/bin/env bash
set -euo pipefail
bash scripts/difix_setup.sh
export PATH="$HOME/.local/bin:$PATH"
uv pip install --python .venv/bin/python opencv-python-headless==4.11.0.86 scipy==1.15.2 timm==1.0.15 triton==3.1.0 setuptools==75.8.0
PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -c 'import json;from pathlib import Path;from tools.chase_3dgs.setup_upstream import checkout;p=json.loads(Path("configs/depth_metric_pins.json").read_text());checkout(Path(".cache/third_party"),"depth_metric",p["source"])'
PYTHONPATH="$PWD/.cache/third_party/depth_metric/metric_depth" .venv/bin/python -c 'from depth_anything_v2.dpt import DepthAnythingV2;print("DEMO_DEPTH_IMPORT_OK")'

PYTHONPATH="$PWD/src:$PWD" .venv/bin/python -c 'from tools.chase_3dgs.explicit_proof import load_depth;print("DEMO_ORBIT_LOADER_IMPORT_OK")'

.venv/bin/python -c 'import setuptools;import torch,triton;assert torch.__version__.split("+")[0]=="2.5.1";assert triton.__version__=="3.1.0";print("TRITON_OK",triton.__version__)'
source scripts/difix_cuda_env.sh
.venv/bin/python scripts/demo_compile_preflight.py
