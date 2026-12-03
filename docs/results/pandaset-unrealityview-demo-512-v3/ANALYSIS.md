# V3 setup failure; no new rendered results

The single authorized attempt did not reach inference. Triton3.1.0 was installed, but importing its runtime raised `ModuleNotFoundError: No module named 'setuptools'` from `triton.runtime.build`. The clean uv virtual environment did not include that build helper. The tiny compiler preflight therefore never ran and no v3 videos, orbit renders, parity results or host overlay timings were produced.

The canonical runner's final classification was ARTIFACT_FAILED because setup exited before the workload created its sealed return directory. That classification is a downstream symptom; the observed root cause is the setup dependency failure. Retrying the return transfer three times could not retrieve artifacts that had never been created. The remote log remains available locally; there are no v3 media artifacts to recover from this run.

Reported cost was $0.0475. Instance destruction was verified. All previous showcase results remain unchanged. This is an engineering failure, not evidence for or against v3's history-filter, styling or performance hypotheses.

The preparation fix explicitly installs setuptools75.8.0 alongside Triton3.1.0 and imports setuptools before the compiler checks. The existing tiny CUDA-kernel preflight remains in place, ahead of inference. The setup shell and Python preflight pass local syntax checks. Full CUDA execution of this correction is unverified because this Mac cannot run the Linux/NVIDIA Triton runtime.

No replacement rental was submitted: the authorized one-attempt allowance has been consumed. Another GPU attempt requires renewed authorization. Local rendering measurements from before submission remain local-only evidence and are not substituted for the missing Vast host benchmark.

## Subsequent Colab verification

An L4 allocation returned Service Unavailable before a test VM was assigned. A bounded lower-cost T4 fallback then completed a clean Python3.11/Torch2.5.1+cu118/Triton3.1.0 test in approximately86seconds. The empty uv virtual environment reproduced the same missing-setuptools import failure. Installing setuptools75.8.0 resolved it, and the exact repository `demo_compile_preflight.py` then successfully compiled and executed its small FP32 CUDA operation with reduce-overhead, passing its numerical assertion. The source SHA is recorded in [the smoke receipt](triton_colab_smoke.json).

Colab session release was verified. No dataset or model weights were transferred. This establishes that the observed dependency fix works on a real Linux/NVIDIA runtime. It does not establish full Difix/style compilation, BF16 behavior, the0.01full-model latent parity gates or any v3 image-quality/performance result. No replacement full showcase job was launched.
