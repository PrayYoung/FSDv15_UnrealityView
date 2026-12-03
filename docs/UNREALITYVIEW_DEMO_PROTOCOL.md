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

## V2 revision authorized by the user (IMG_0347 / IMG_0348)

The user explicitly overrides the prior numerical checkpoint fallback: use the sharp experiment's step-700 EMA, result commit `77b3a6a`. Record this as a user visual-review override; it does not reverse the previously reported PSNR/VGG regression. The same validation scenes remain selection-biased.

Use style timesteps 180/240/300, RGB-distance target 0.10 and the same 0.5 Sobel penalty. Prompts explicitly include traffic. Lower noise is a geometry-preservation hypothesis, not a guarantee; inspect cars, lanes and crosswalks in the new videos. The pinned SD-Turbo revision, single Euler step, CFG 0 and fixed per-scene noise remain unchanged.

The NumPy/Pillow car now uses a compact tapered fastback shell with shared vertex normals, sky/specular shading, dark glass, recessed wheel arches, finer tires/rims, thin LEDs and tire contact shadow. Render at 1024×640 and downsample to 512×320. The assumed ground is z=-1.60 m and mesh center x=+1.0 m in the front-camera-center FLU proxy. The presentation mesh is scaled to approximately 3.55×1.76×1.17 m to fit the calibrated view; this is illustrative geometry, not the measured PandaSet ego vehicle. The overlay viewport is rows 210:313; very small extremity clipping at oblique angles is measured and recorded. Unit tests check true projected roof/tire contacts and separately enforce the lower overlay viewport. This viewport cannot establish real-world vehicle occlusion or guarantee that traffic never overlaps the illustrative mesh.

A local sanity sheet uses the scene-047 sharp frame and actual cached intrinsics at -25/0/+25 degrees. Its background is fixed for car-placement inspection, so it is not an orbit reconstruction output.

One fresh paid attempt is authorized for V2, cap $1.00 and hourly ceiling $0.30, canonical runner with verified artifact return and destruction. Publish exclusively to `docs/results/pandaset-unrealityview-demo-512-v2/`. Preserve all files in the previous partial showcase and all prior training result folders. No training, reserved-scene access or native archive downloads. Stop after this attempt; no automatic paid retries.

## V3 revision authorized by the user (IMG_0349 / IMG_0350)

Use the same sharp step-700 adapter and only validation caches047/074. No training, native archive downloads or reserved scenes. Publish only to `docs/results/pandaset-unrealityview-demo-512-v3/`; protect both prior showcase directories with hashes.

For past timestamps only, unproject depth into world coordinates and transform to the current front-camera-center FLU proxy. Keep points only when ego z<-1.15m OR horizontal range>18m. Current-timestamp projection remains unchanged and retains compositing priority. This is the requested spatial heuristic, not moving-object segmentation: nearby low surfaces, distant moving objects, wrong depth and single-timestamp distortions can survive. Inspect the adjacent silver car against v2 rather than declaring ghosting eliminated from the unit test alone.

Replace Python per-pixel triangle grids with OpenCV convex-face painter sorting, at2x supersampling followed by INTER_AREA. Shade the compact fastback using per-face averages of smooth mesh normals; use projected filled ground ellipses and final-resolution Gaussian shadow/glow. This approximation is not a per-pixel zbuffer and does not establish physical scene occlusion. The assumed ground/center and lower viewport are unchanged. Cache premultiplied RGBA regions in a bounded128-entry LRU keyed by skin, pose rounded to4decimals, exact intrinsics and output dimensions. Only the final alpha blend is cached; the dynamic benchmark explicitly bypasses rendered-sprite caching and freshly projects, sorts and rasterizes every sample. Static object mesh arrays may be reused in both modes.

Measure warmed dynamic and cached CPU median/p95 independently, with one OpenCV thread. The local unit test asserts uncached median<25ms. Execute the host<5ms assertion as a reported scientific performance gate: a miss is retained as a target failure without discarding media or triggering another paid attempt. Cached<0.5ms and dynamic<2ms are desired goals, not assumed results. Record actual host hardware-dependent timings and startup exclusions.

Style candidates are200/240 with the unchanged RGB-distance0.10 plus0.5Sobel selection rule and traffic-preserving prompts. Lower noise does not guarantee zero hallucinated cars; inspect nighttime lanes in particular.

Pin Triton3.1.0 alongside Torch2.5.1, check the imported versions, and execute a tiny compiled CUDA kernel during setup. For the full model benchmark, keep the strict max-abs latent difference<0.01 for both the Difix path (including compiled TAESD input encoding) and the style pass. Approve compiled timings only if both pass. Persist eager/overlay benchmark receipts before attempting the full compile. Never loosen parity, silently suppress compiler errors or call component FPS end-to-end throughput.

One fresh canonical Vast attempt, max$1.00 and hourly<=0.30, with verified artifact return and destruction. Preserve all previous results and checkpoint weights. Stop after this attempt; no automatic paid retries.
