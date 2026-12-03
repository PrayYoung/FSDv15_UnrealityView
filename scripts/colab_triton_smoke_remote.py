"""Isolated dependency reproduction and the exact repository CUDA preflight.

The local controller prepends PREFLIGHT_SOURCE; only code/logs cross the network.
Colab's run command owns allocation and release. No model or dataset downloads.
"""
import hashlib,json,os,shutil,subprocess,sys,time
from pathlib import Path


def run(argv,timeout=600):
    print('SMOKE_STAGE',argv[0],argv[1:4],flush=True)
    return subprocess.run(argv,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=timeout)


def checked(argv,timeout=600):
    result=run(argv,timeout)
    if result.returncode:raise RuntimeError(result.stdout[-6000:])
    print(result.stdout[-1800:],flush=True)
    return result.stdout


start=time.monotonic();root=Path('/content/unrealityview-triton-smoke');root.mkdir(exist_ok=True)
uv=shutil.which('uv')
if not uv:
    checked([sys.executable,'-m','pip','install','-q','uv']);uv=shutil.which('uv')
if not uv:raise RuntimeError('uv unavailable')
checked([uv,'venv','--python','3.11',str(root/'venv')]);python=str(root/'venv/bin/python')
checked([uv,'pip','install','--python',python,'torch==2.5.1','--index-url','https://download.pytorch.org/whl/cu118'])
checked([uv,'pip','install','--python',python,'triton==3.1.0'])
before=run([python,'-c','import triton; print("TRITON_IMPORTED_WITHOUT_FIX",triton.__version__)'])
print('BEFORE_FIX',before.returncode,before.stdout[-2200:],flush=True)
checked([uv,'pip','install','--python',python,'setuptools==75.8.0'])
probe='import sys,json,torch,triton,importlib.metadata as m;print(json.dumps(dict(python=sys.version.split()[0],torch=torch.__version__,triton=triton.__version__,setuptools=m.version("setuptools"),cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(0),bf16=torch.cuda.is_bf16_supported())))'
versions=json.loads(checked([python,'-c',probe]).strip().splitlines()[-1])
if os.environ.get('UV_SMOKE_GPU','L4') not in versions['gpu']:raise RuntimeError('Unexpected GPU allocation: '+versions['gpu'])
source=PREFLIGHT_SOURCE
script=root/'demo_compile_preflight.py';script.write_text(source)
output=checked([python,str(script)],timeout=600)
if 'DEMO_CUDA_COMPILE_PREFLIGHT_OK' not in output:raise RuntimeError('Compile success marker missing')
result=dict(status='passed',before_fix_exit_code=before.returncode,before_fix_missing_setuptools='No module named \'setuptools\'' in before.stdout,versions=versions,preflight_sha256=hashlib.sha256(source.encode()).hexdigest(),cuda_compile_passed=True,elapsed_seconds=time.monotonic()-start,no_dataset_download=True,no_model_weight_download=True,scope='Exact tiny CUDA preflight only;full Difix/style compile and latent parity remain unverified')
print('TRITON_SMOKE_RESULT '+json.dumps(result),flush=True)
