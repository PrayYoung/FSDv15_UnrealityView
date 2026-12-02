# Colab connection investigation

The installed CLI is google-colab-cli0.8.0. This investigation read that installed source, the official upstream source/issues, the task's private execution logs and only the relevant macOS power-event timestamps/reasons. No new runtime was allocated.

## What the CLI actually stops

The installed `ColabRuntime.stop(shutdown_kernel=False)` closes channels/socket. Kernel construction sets `_own_kernel=False` to suppress implicit kernel deletion by the dependency. `colab exec` calls this non-kernel-shutdown cleanup in its finally block. A websocket failure by itself is not an explicit runtime-deletion operation in this path.

`colab stop` explicitly requests kernel shutdown and unassigns the runtime. `colab run` normally invokes teardown when execution/monitoring exits unless its keep behavior applies. Our training used `colab new` plus `colab exec`, not `colab run`. Thus `run`'s automatic teardown is not a direct explanation for this training attempt.

Upstream issue220 independently reproduces `Connection was lost` while code continues on the original kernel, even with timeout0. Issue106 reports an older proxy-token expiry/local-pruning failure, fixed according to its maintainer in0.7.4. Our0.8.0 installation already refreshes proxy tokens near expiry; we cannot attribute these runs to the old bug without additional evidence. Local history records the newest session being pruned; pruning records loss of a local binding and does not itself establish why the remote assignment disappeared.

## Correlated local evidence, December1 Pacific time

| Time | Observed event |
| --- | --- |
| 18:08:21 | macOS Idle Sleep during the earlier attempt |
| 18:12:05 | Earlier attempt's websocket connection reset |
| 19:07:34 | Latest saved remote worker heartbeat, update514 |
| 19:08:23 | macOS Clamshell Sleep: lid-closure sleep during training |
| 19:51:09 | Dark-wake/service event |
| 19:51:13 | Latest attempt's websocket connection reset recorded locally |
| 19:54:02 | CLI history records session_terminated, reason pruned |
| 19:56:01 | Lid/HID wake event |

The newer controller's HTTP progress snapshot reached519; its verified local recovery snapshot is step300. The long gap aligns with lid-closure sleep. This is strong evidence that local suspension interrupted monitoring/network continuity. It does not prove the exact remote termination cause or exclude a later remote workload/service event while the laptop was unavailable.

The controller's local backup/recovery loop cannot operate while the laptop sleeps. A runtime-side deadline can bound billing but does not provide durable artifact storage. This limitation must not be described as complete independence from the local machine.

## Before another GPU continuation

Use an always-on host for the small lifecycle/backup controller, or keep the Mac awake with the lid open. An idle-sleep assertion alone does not promise protection against clamshell sleep. Preserve assignment identity separately, query server-side assignments and refresh proxy credentials before treating a missing local alias as a destroyed VM. Validate client disconnect/reconnect on a short CPU-only job before spending more GPU units. Keep a verified off-runtime checkpoint; the recovered step300 optimizer/EMA/RNG state remains private and available for a controlled resume.

Sources:

- [Official runtime implementation](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/runtime.py)
- [Official run implementation](https://github.com/googlecolab/google-colab-cli/blob/main/src/colab_cli/commands/run.py)
- [Issue220: execution may continue after client disconnect](https://github.com/googlecolab/google-colab-cli/issues/220)
- [Issue106: older token-expiry pruning bug and fix discussion](https://github.com/googlecolab/google-colab-cli/issues/106)
