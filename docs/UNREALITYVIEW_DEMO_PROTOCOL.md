# UnrealityView inference showcase protocol

This is Prompt B, an inference-only experiment. Prompt A is documented in [the sharpness protocol](DIFIX_SHARP_PROTOCOL.md). Existing results and private checkpoints remain unchanged.

Use Prompt A's best EMA adapter only after inspecting its day/night comparisons for improved sharpness without unacceptable artifacts. Otherwise use the verified prior Difix best adapter from commit `9f09d2c`. Record the checkpoint SHA and visual selection rationale before submitting the paid run. No training updates are allowed.

Only scenes 047 and 074, frames 12–79, are uploaded: approximately 91 MB of compact caches plus the approximately 25 MB adapter and source. No native PandaSet archives or reserved scenes are accessed. These scenes have been used for validation selection, so they are not unseen evaluation scenes.

## Rendering

Reality uses the fused Difix adapter, front-camera reference and pinned TAESD. Three fantasy modes use a pinned frozen SD-Turbo UNet directly on the refined latent, with CFG 0 and one Euler epsilon step to zero sigma. Probe Difix prompt sensitivity first. Calibrate one global timestep from 350/400/450 using the frozen rule in `configs/unrealityview_demo.json`, not subjective cherry-picking. Reuse one noise tensor per scene; this provides deterministic sampling, not a guarantee of zero flicker. The TAESD approximation and latent-space compatibility are experimental assumptions.

A deterministic NumPy/Pillow triangle renderer places four illustrative ego-car skins with the exact cached camera matrices. It includes perspective-correct depth buffering, cabin, windows, wheels, lights and contact shadow. Cache-view overlays do not establish scene-aware car occlusion. The coordinate origin is the front-camera-center FLU proxy, not a measured vehicle/IMU origin.

The orbit uses the existing Pose B calibration, rotating camera position and orientation together around that proxy: yaw 0 → −25 → +25 → 0 degrees. It decodes the six 256×160 camera latent proxies, estimates pinned metric depth with FP16 autocast, aligns camera scales without LiDAR, projects live points first, fills from up to eight preceding timestamps, then applies one hole-closing pass. The first eight compact frames have shorter history. No native image archive download is permitted. Record all camera matrices and source limitations. Deliver a 68-frame Reality orbit, Cyberpunk orbit, five-angle contact sheet and discrete-angle HTML viewer.

## Measurement and stopping

Measure warmed CUDA-event median/p95 for the eager BF16 refiner, style pass and combined pass. Test `torch.compile(mode='reduce-overhead')` with channels-last. Both refiner and stylizer latent maximum differences must be below 0.01 before optimized timings are approved. Report compilation/parity failures as results; do not loosen the threshold. CPU overlay timings and present proxy depth/projection wall times are separate. Historical scene-040 front-end timings cannot establish current end-to-end FPS.

One canonical `vast-run` paid attempt, hourly ceiling $0.30 and total cap $1.00. The runner owns setup, transfer, monitoring, return synchronization and destruction. Retrieve only sealed critical media/receipts. Publish no model tensors, private paths, provider credentials or native data. A failed scientific result is not authorization for another attempt.

## Model terms

Difix uses NVIDIA's research/non-commercial model terms: [model card](https://huggingface.co/nvidia/difix_ref). SD-Turbo is pinned to `b261bac6fd2cf515557d5d0707481eafa0485ec2`: [license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). This research showcase does not assert commercial clearance or suitability for driving.
