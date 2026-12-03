# UnrealityView: four-theme flying-camera research showcase

Execution: **ARTIFACT_FAILED**. Complete media verification: **False**. Model training updates: **0**.

**Setup failed before inference:** Triton required an absent `setuptools` package. No v3 images, videos or benchmark results were generated. Reported rental cost was $0.0475; destruction was verified. The downstream artifact error reflects the absence of a workload return. [Diagnosis and dependency fix](ANALYSIS.md). The fix was subsequently reproduced and verified with a small compiled CUDA test on Colab T4; [smoke receipt](triton_colab_smoke.json). The full v3 showcase has not been rerun.

Reality, Comic, Cyberpunk and Rocket-Alien share the calibrated flying-view background and an explicitly rendered3D ego vehicle. The fantasy modes add a frozen one-step SD-Turbo latent pass; these are generated visualizations, not physical observations. The same per-scene noise is reused, which makes sampling deterministic but does not guarantee zero flicker.

V3 uses the sharp step-700 EMA by explicit user visual override, despite the previously reported PSNR/VGG regression. Style calibration uses timesteps200/240 and RGB-distance target0.10. Geometry preservation remains an evaluation question. The supersampled ego mesh uses assumed groundz=-1.60m and centerx=+1.0m in the front-camera proxy; its lower-image viewport and small extremity clipping are presentation choices, not measured vehicle extrinsics.

## Camera orbit

The camera-only orbit uses pinned metric depth and causal nine-timestamp hole filling with a past-only near/elevated-point filter (ego z<-1.15m or horizontal range>18m) from TAESD-decoded256x160 camera-latent proxies. Native PandaSet archives were not downloaded. The first eight frames have shorter history. Camera matrices and intrinsics are recorded. The front-camera-center FLU reference is a proxy, not a measured vehicle/IMU origin; the ego mesh and its lights are illustrative. Cache-only compositing does not establish scene-aware ego-car occlusion. This is a spatial history heuristic, not moving-object segmentation; residual ghosts and distant moving objects can remain.

## Scope and licenses

Scenes047/074 were held out from gradient training but have been used for checkpoint selection, so they are not unseen evaluation scenes. All eight reserved test scenes remain untouched. Orbit angles are inference-only; no style/orbit model training occurred.

[NVIDIA Difix model card and research/non-commercial terms](https://huggingface.co/nvidia/difix_ref) · [Pinned SD-Turbo license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). This is a research visualization, not a vehicle perception/control system.

[Showcase protocol](../../UNREALITYVIEW_DEMO_PROTOCOL.md)
