# UnrealityView: four-theme flying-camera research showcase

Execution: **SUCCESS**. Complete media verification: **True**. Model training updates: **0**.

**Retry completed:** all requested media returned. The dependency fix worked, but compiled latent parity and both remote overlay-speed targets failed. Eager inference remains the accepted path. [Results analysis](ANALYSIS.md); [preserved first-attempt records](attempts/initial-setup-failure/ANALYSIS.md).

Reality, Comic, Cyberpunk and Rocket-Alien share the calibrated flying-view background and an explicitly rendered3D ego vehicle. The fantasy modes add a frozen one-step SD-Turbo latent pass; these are generated visualizations, not physical observations. The same per-scene noise is reused, which makes sampling deterministic but does not guarantee zero flicker.

V3 uses the sharp step-700 EMA by explicit user visual override, despite the previously reported PSNR/VGG regression. Style calibration uses timesteps200/240 and RGB-distance target0.10. Geometry preservation remains an evaluation question. The supersampled ego mesh uses assumed groundz=-1.60m and centerx=+1.0m in the front-camera proxy; its lower-image viewport and small extremity clipping are presentation choices, not measured vehicle extrinsics.

Checkpoint selection: `{'source_experiment': 'pandaset-difix-taesd-sharp-512', 'source_result_commit': '77b3a6a', 'source_run_id': 'vast-20261202T071954Z-90602-23d992', 'best_step': 700, 'explicit_user_visual_override': True, 'prompt_a_fallback': False, 'visual_review_basis': 'Same sharp step700 checkpoint explicitly requested for showcasev3 in IMG_0349/IMG_0350;retain prior user visual override and original quality limitations.', 'authorization_sources': ['IMG_0349.HEIC', 'IMG_0350.HEIC'], 'adapter_sha256': '8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8', 'adapter_bytes': 24530672, 'retry_authorization': 'User: ok then let us start run', 'dependency_fix_verified_by': 'docs/results/pandaset-unrealityview-demo-512-v3/triton_colab_smoke.json'}`. Calibrated SD-Turbo timestep: `240`.

![047 day: Reality | Comic | Cyberpunk | Rocket-Alien](hero_047_day_4styles.png)

![047 day: Reality | Comic | Cyberpunk | Rocket-Alien](unreality_047_day_4styles.gif)

![074 night: Reality | Comic | Cyberpunk | Rocket-Alien](hero_074_night_4styles.png)

![074 night: Reality | Comic | Cyberpunk | Rocket-Alien](unreality_074_night_4styles.gif)

## Camera orbit

The camera-only orbit uses pinned metric depth and causal nine-timestamp hole filling with a past-only near/elevated-point filter (ego z<-1.15m or horizontal range>18m) from TAESD-decoded256x160 camera-latent proxies. Native PandaSet archives were not downloaded. The first eight frames have shorter history. Camera matrices and intrinsics are recorded. The front-camera-center FLU reference is a proxy, not a measured vehicle/IMU origin; the ego mesh and its lights are illustrative. Cache-only compositing does not establish scene-aware ego-car occlusion. This is a spatial history heuristic, not moving-object segmentation; residual ghosts and distant moving objects can remain.

![unreality_047_orbit_reality.gif](unreality_047_orbit_reality.gif)

![unreality_047_orbit_cyberpunk.gif](unreality_047_orbit_cyberpunk.gif)

![orbit_047_angles.png](orbit_047_angles.png)

[Offline drag-to-orbit viewer](orbit.html): five discrete rendered camera-angle views, not a continuous interactive3D reconstruction.

## Measured speed

GPU: `NVIDIA GeForce RTX 3090`. Batch1BF16, warmed CUDA-event timing; compilation warmup excluded. Compile/channel-layout parity passed: **False**. Failed parity is reported rather than hidden or relaxed.

| Variant | Median ms | P95 ms | Component FPS |
| --- | ---: | ---: | ---: |
| eager/difix_taesd | 68.04 | 68.75 | 14.70 |
| eager/style_pass | 62.74 | 63.28 | 15.94 |
| eager/difix_plus_style | 125.50 | 125.75 | 7.97 |

Ego overlay CPU median: **0.86ms**. Prompt/reference encoding, diskIO, native camera decoding and explicit depth/projection are excluded from refiner component FPS. Current proxy front-end measurements are separate in the benchmark/orbit receipts; the earlier scene04072ms measurement is not added to claim present end-to-end FPS.


| Ego overlay CPU mode | Median ms | P95 ms |
| --- | ---: | ---: |
| ego_overlay_dynamic_ms | 8.731 | 8.805 |
| ego_overlay_cached_ms | 0.779 | 0.800 |

Host dynamic5ms target passed: **False**. The cached case measures a warm RGBA lookup/blend; the dynamic case freshly rasterizes the car every time. Historical 629ms and current measurements involve different renderer paths and potentially different host CPUs.

## Scope and licenses

Scenes047/074 were held out from gradient training but have been used for checkpoint selection, so they are not unseen evaluation scenes. All eight reserved test scenes remain untouched. Orbit angles are inference-only; no style/orbit model training occurred.

[NVIDIA Difix model card and research/non-commercial terms](https://huggingface.co/nvidia/difix_ref) · [Pinned SD-Turbo license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). This is a research visualization, not a vehicle perception/control system.

[Showcase protocol](../../UNREALITYVIEW_DEMO_PROTOCOL.md)
