# V3 setup failure; no new rendered results

The single authorized attempt did not reach inference. Triton3.1.0 was installed, but importing its runtime raised `ModuleNotFoundError: No module named 'setuptools'` from `triton.runtime.build`. The clean uv virtual environment did not include that build helper. The tiny compiler preflight therefore never ran and no v3 videos, orbit renders, parity results or host overlay timings were produced.

The canonical runner's final classification was ARTIFACT_FAILED because setup exited before the workload created its sealed return directory. That classification is a downstream symptom; the observed root cause is the setup dependency failure. Retrying the return transfer three times could not retrieve artifacts that had never been created. The remote log remains available locally; there are no v3 media artifacts to recover from this run.

Reported cost was $0.0475. Instance destruction was verified. All previous showcase results remain unchanged. This is an engineering failure, not evidence for or against v3's history-filter, styling or performance hypotheses.

The preparation fix explicitly installs setuptools75.8.0 alongside Triton3.1.0 and imports setuptools before the compiler checks. The existing tiny CUDA-kernel preflight remains in place, ahead of inference. The setup shell and Python preflight pass local syntax checks. Full CUDA execution of this correction is unverified because this Mac cannot run the Linux/NVIDIA Triton runtime.

No replacement rental was submitted: the authorized one-attempt allowance has been consumed. Another GPU attempt requires renewed authorization. Local rendering measurements from before submission remain local-only evidence and are not substituted for the missing Vast host benchmark.
