"""Fail before model downloads if the pinned CUDA compiler cannot run a kernel."""
import setuptools
import torch,triton
if torch.__version__.split('+')[0]!='2.5.1' or triton.__version__!='3.1.0':raise RuntimeError('Unexpected compiler runtime')
if not torch.cuda.is_available():raise RuntimeError('CUDA required for compiler preflight')
x=torch.linspace(-1,1,1024,device='cuda').reshape(32,32)
def operation(value):return value.sin()+value.square()
compiled=torch.compile(operation,mode='reduce-overhead')
torch.testing.assert_close(compiled(x),operation(x),rtol=1e-5,atol=1e-6)
torch.cuda.synchronize();print('DEMO_CUDA_COMPILE_PREFLIGHT_OK',triton.__version__,flush=True)
