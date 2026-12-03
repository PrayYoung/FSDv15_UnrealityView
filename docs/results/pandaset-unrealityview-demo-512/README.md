# UnrealityView: four-theme flying-camera research showcase

Execution: **WORKLOAD_FAILED**. Complete media verification: **False**. Model training updates: **0**.

**Partial result:** both four-theme videos completed. Orbit renders and latency/compile measurements did not run because of a missing native-teacher import dependency. [Results, limitations and local fix](ANALYSIS.md). Rental destruction was verified; reported cost was $0.0724.

Reality, Comic, Cyberpunk and Rocket-Alien share the calibrated flying-view background and an explicitly rendered3D ego vehicle. The fantasy modes add a frozen one-step SD-Turbo latent pass; these are generated visualizations, not physical observations. The same per-scene noise is reused, which makes sampling deterministic but does not guarantee zero flicker.

![047 day: Reality | Comic | Cyberpunk | Rocket-Alien](hero_047_day_4styles.png)

![047 day: Reality | Comic | Cyberpunk | Rocket-Alien](unreality_047_day_4styles.gif)

![074 night: Reality | Comic | Cyberpunk | Rocket-Alien](hero_074_night_4styles.png)

![074 night: Reality | Comic | Cyberpunk | Rocket-Alien](unreality_074_night_4styles.gif)

## Camera orbit

The camera-only orbit uses pinned metric depth and causal nine-timestamp hole filling from TAESD-decoded256x160 camera-latent proxies. Native PandaSet archives were not downloaded. The first eight frames have shorter history. Camera matrices and intrinsics are recorded. The front-camera-center FLU reference is a proxy, not a measured vehicle/IMU origin; the ego mesh and its lights are illustrative. Cache-only compositing does not establish scene-aware ego-car occlusion.

## Scope and licenses

Scenes047/074 were held out from gradient training but have been used for checkpoint selection, so they are not unseen evaluation scenes. All eight reserved test scenes remain untouched. Orbit angles are inference-only; no style/orbit model training occurred.

[NVIDIA Difix model card and research/non-commercial terms](https://huggingface.co/nvidia/difix_ref) · [Pinned SD-Turbo license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). This is a research visualization, not a vehicle perception/control system.

[Showcase protocol](../../UNREALITYVIEW_DEMO_PROTOCOL.md)
