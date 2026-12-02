# Colab execution of the gated Difix experiment

The user authorized Colab on December1,2026, then requested a cost-aware GPU choice. The account initially reported80compute units and no active assignments. Short, sequential CLI-managed hardware probes check availability and actual account unit rates; each probe releases its own runtime immediately. GPU pricing is reported from `colab usage`, not inferred from a public dollar price.

L4 is a24GB-class BF16 GPU. The observed usable VRAM is23,659,151,360bytes (about22.03GiB), so the old23GiB guard incorrectly excluded it. The guard now requires22GiB usable memory; the unchanged effectivebatch16 CUDA preflight still verifies actual fit, finite gradients and throughput before full training. T4 is excluded because the frozen BF16/24GB-class recipe does not fit its capabilities. A100 can be faster but is selected only if its increased compute-unit burn is justified.

The scientific protocol remains [DIFIX_TAESD_TRAINING.md](DIFIX_TAESD_TRAINING.md): same12verifiedcaches,10train/2validation, strict0.001pipelineparity, fixed16quality/latency gates, eligible step0 checkpoint,1500updates, same losses/masks/adapters and136framefinalvalidation. GPU-dependent latency is reported on the actual Colab GPU; it is not interchangeable with RTX3090 latency. No threshold is relaxed after observing a result.

`tools/colab_difix_pilot.py` uses the installed Colab CLI exclusively. It prepares the source/config snapshot and caches before allocating a task-owned session, records the live unit rate, uploads bounded16MiB parts, verifies SHA256 fingerprints remotely, then executes `scripts/colab_difix_remote.py`. The remote script creates the existing isolated Python3.11/Torch2.5.1/diffusers0.25.1 runtime rather than modifying Colab's kernel packages.

The attempt has an upper allocation of20compute units and four runtime hours, whichever is earlier, reserving10percent headroom when translating the unit ceiling to a deadline. Expected usage is determined by measured preflight throughput; the job stops before full training if it cannot plausibly fit the remaining runtime budget. No credits are purchased. Setup, source transfer and model downloads consume units as well and are reported by before/after account snapshots. The inherited Vast dollar fields describe the earlier backend, not Colab charges.

Only549,583,822bytes of existing compact scene caches plus source/configuration and two small frozen baseline metric files are uploaded. No native archives, reserved scenes or pretrained model weights are uploaded from this machine. Models download directly to the runtime. Input archives are split into bounded pieces because the CLI expands each whole uploaded file for its contents API. Temporary upload parts and staging files are removed locally after use.

The Colab job packs only the sealed critical return: best adapter, cached prompt, metrics, panels/GIFs and worker log. The local controller downloads and verifies it before stopping its named runtime, including failure paths. It preserves prior results and publishes reports/media into `docs/results/pandaset-difix-taesd-flying-512/colab-training/`; weights, prompt tensors, local session state and logs stay private. The controller does not release unrelated sessions.

Example submission after source is committed:

```sh
PYTHONPATH=src:. .venv/bin/python -m tools.colab_difix_pilot \
  --state .private/colab_difix_pilot_state.json --gpu L4
```

A persistent local CLI process owns this submission, artifact return and cleanup. No assistant log polling is required after submission. Colab runtimes remain ephemeral: service interruption is an infrastructure failure, and partial critical artifacts are recovered when available rather than claiming completed training.

The user subsequently specified **L4 only**. The A100 probe timed out without registering a runtime; a server-side session inventory confirmed no active assignments,80.00units and0.00units/hour before the L4 training submission. No A100 training allocation is authorized. L4 was observed at2.33units/hour; final execution records the live rate again.
