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

## Connection recovery revision

The first allocated training attempt reached898reported updates before its CLI websocket was reset. The old controller tried only the final archive, then explicitly deleted the runtime. No trained adapter was recovered. This was a recovery-design failure; a lost websocket did not establish that the GPU worker had failed.

The replacement controller treats the remote worker's atomic HTTP-readable status as authoritative. A local CLI exit no longer determines training completion or triggers immediate release. HTTP status/progress checks continue against the same session, with no duplicate training submission. Ten minutes without worker-status contact or the hard experiment deadline bounds recovery. A worker-reported exit determines workload classification. Only the task-owned runtime is released after verified return or the bounded recovery/deadline path.

The training script now writes a private recovery snapshot atstep0 and every300updates. It includes current trainable weights, AdamW state, EMA, Python/NumPy/Torch/CUDA RNG states, step, configuration and curves, plus the best adapter and small provenance/validation reports. The recipe and RNG sequence are otherwise unchanged. Snapshot serialization does not authorize extra training updates or alter validation selection.

Immutable checksummed16MiB recovery parts are fetched automatically when a new generation appears. The local copy is replaced only after whole-archive hashes, checkpoint format/step and adapter tensors pass validation. One latest verified local checkpoint is retained; at most two remote chunk generations exist. A transfer failure leaves the previous verified copy intact. These are critical recovery artifacts; they deliberately add some transmission to avoid losing an entire run. No model caches or dataset copies are downloaded. Checkpoints contain the state needed for a controlled resume; automatic resubmission of a failed experiment is not enabled.

The final return is also transferred in bounded checksummed chunks. Duplicate recovery bundles are removed before final sealing; the return retains one latest resume file plus the best adapter, reports and media. Session-specific local output directories prevent overlapping attempts from overwriting each other's checkpoints. All tensor checkpoints remain outside Git.

An independent runtime-side timer invokes Colab's [official runtime.unassign function](https://github.com/googlecolab/colabtools/blob/main/google/colab/runtime.py) after the job deadline plus a10minute retrieval grace period, and a10minute idle timer starts after final archive creation. The local controller normally downloads/verifies and releases sooner. This bounds idle billing if the local controller disappears; it is not durable cloud storage. If the entire runtime vanishes before the next backup, updates since the last verified local snapshot can still be lost.

Regression coverage includes a simulated CLI failure while the worker continues to successful completion, full optimizer/EMA/RNG snapshot roundtrip, corrupt-transfer preservation, remote-generation pruning and chunked final-return integrity.

## Controlled step300 resume

The user authorized continuation from the recovered step300 checkpoint and will keep the Mac awake with its lid open. `--resume-directory` transfers only five private resume/provenance files in addition to the existing compact caches. Source/archive checksums cover these inputs. The remote entry checks the frozen configuration, pinned model contract, complete data receipts, codec, parameter identity/order/shapes, prior validation schedule and best-adapter metadata before restoration.

Setup, parity/quality checks and three disposable CUDA preflight updates run on pristine adapters. After those checks, the saved current weights, AdamW state, EMA and Python/NumPy/Torch/CUDA RNG states are restored, and training starts at301, continuing the original learning-rate and validation schedule through1500. The prior best adapter and validation/training curves are retained; the step0 candidate is not substituted for the trained best. Resume provenance is written to `resume_receipt.json`. Setup/preflight work is excluded from completed optimizer-update counts, and the runtime projection uses only1200remaining updates.

CPU tests under the pinned Torch2.5.1 show exact agreement between uninterrupted toy training and restored training for losses, weights, AdamW moments and EMA after further stochastic updates. The actual recovered payload was also restored into matching trainable tensor containers, validating the complete optimizer/EMA/RNG payload. This tests state continuity; it is not a claim of bitwise-deterministic full CUDA training.

On macOS, the local controller starts a PID-bound `caffeinate -i` assertion to prevent idle system sleep while the job is owned. It does not promise protection against lid-closure sleep: keep the lid open. The verified source step300 backup remains available while the resumed run uploads/starts; the monitor skips downloading an identical step300 backup again and replaces the latest local snapshot only when a later generation passes checks.

Example:

```sh
PYTHONPATH=src:. .venv/bin/python -m tools.colab_difix_pilot \
  --state .private/colab_difix_resume300_state.json --gpu L4 \
  --resume-directory /path/to/verified/latest_checkpoint
```

### Progress-read timeout regression

The first step300 continuation stopped before loading its trained state: one `colab download ... progress.json` subprocess exceeded30seconds, escaped the monitor and entered cleanup. It used0.26units; the verified source step300 checkpoint remained intact. This was a controller bug, not evidence that training failed.

Status downloads now treat subprocess timeout, temporary IO failure or invalid JSON as an unavailable snapshot. Only the monitor's existing ten-minute no-contact bound or hard deadline can end recovery; an isolated progress-read failure does not cancel an otherwise reachable worker. Unexpected controller exceptions are classified as infrastructure failures unless the remote worker has supplied an actual workload exit. Regression tests simulate a timed-out progress download followed by worker success. An engineering retry continues the same authorized step300 experiment without changing data, optimizer, learning-rate schedule or quality gates.
