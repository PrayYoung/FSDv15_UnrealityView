# Partial Difix + TAESD training: recovered step300

The L4 run became unreachable after its last reported update519/1500. The controller retained a checksum- and tensor-verified step300 recovery bundle containing the best adapter, current trainable weights, optimizer, EMA, RNG state, step, configuration and validation curves. No full136-frame evaluation or final GIF/image rendering completed. Weights and resumable state remain private.

| Fixed16 validation subset | Step0 baseline | Recovered step300 |
| --- | ---: | ---: |
| PSNR dB | 19.7956 | 22.5406 |
| VGG distance, lower better | 1.26988 | 1.12937 |

These are promising partial teacher-relative validation metrics, not independent-test results or proof of visual quality. Validation uses the same047/074 scenes that select checkpoints. No claim is made about unrecovered updates301–519. The session is no longer active; the final account snapshot showed75.63compute units and0.00/hour. This attempt used about2.18units. Connection recovery remains unresolved despite successful periodic checkpoint protection; no replacement run was launched automatically.
