"""Install a VM-side lease before uploads; check actual L4 resources."""
import json,os,threading
import torch


def release():
    from google.colab import runtime
    runtime.unassign()


seconds=float(os.environ['UV_EARLY_LEASE_SECONDS'])
timer=threading.Timer(seconds,release);timer.daemon=True;timer.start()
if not torch.cuda.is_available():raise RuntimeError('Assigned runtime has no CUDA')
gpu=torch.cuda.get_device_properties(0)
if 'L4' not in gpu.name or gpu.total_memory<22*2**30 or not torch.cuda.is_bf16_supported():
    raise RuntimeError('Assigned GPU does not meet frozen L4/BF16/22GiB contract')
print('COLAB_RESOURCE_JSON '+json.dumps(dict(gpu=gpu.name,vram_bytes=gpu.total_memory,bf16=True,early_lease_seconds=seconds)),flush=True)
