# Painter v2 and depth frontend: frozen Colab experiments

Requested by IMG_0362–0364. Two **separate sequential Colab L4 campaigns**, each using CLI+caffeinate, an early VM-side release timer before uploads, bounded worker lease, sealed critical return, and verified named-session release. No follow-up training is automatic. The final README-hero/default promotion remains behind user visual review.

| Campaign | Unit ceiling | New result directory |
| --- | ---: | --- |
| Painter v2 / matched v1.4 baseline |4.5|`docs/results/pandaset-painter-lora-v2-512/`|
| Zero-training depth acceleration |1.5|`docs/results/pandaset-depth-frontend-accel/`|

If a fresh Colab L4 allocation or GPU readiness check fails before the workload starts, the user has authorized a Vast or RunPod fallback after verified release. The Vast path uses one RTX 3090 rental per experiment, with a $0.30 hourly ceiling and respective rental caps of $0.75 and $0.30. Vast owns artifact sync and rental destruction. These runs use the same inputs and gates, with timings attributed to their actual GPU.

The requested Colab retries use separate `-colab-retry1` result directories and the original 4.5 and 1.5 unit caps. Painter disables the autocast weight cache during the paired training forward to keep gradient checkpoint replay consistent. Depth uses each stage's own precision during timing, including FP32 for reprojection. The retry queue proceeds to the independent depth job after verified Painter session release.

Reserve10% compute-unit headroom and subtract allocation/upload/setup elapsed time. Record actual rate/hardware; do not assume historical RTX3090 or L4 rates. Each campaign gets its own session/state/return. The second campaign runs only after the first reaches a successful engineering terminal state and release is verified; an explicit scientific preflight stop may still permit the independent depth campaign. No training retry is automatically launched.

## Immutable baseline and transfer policy

Hash-protect every earlier `docs/results/*` file and `configs/painter_lora.json`. Existing `PainterLoss` defaults stay exactly v1; v2 uses optional constructor arguments and `configs/painter_lora_v2.json`, with old tests run alongside new tests. Do not change production `OrbitFrontend` defaults:6cameras,392metric depth,eagerFP16,filter.12. Experimental subclasses are isolated.

Both campaigns use fused sharp Reality step700, result `77b3a6a`, adapter SHA256 `8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8`. Its earlier PSNR/VGG regression and user visual override remain disclosed. Use the same pinned Difix source, t199, paired V2 live front reference, TAESD, DAv2 metric VKITTI Small, and checksummed public-domain Starry Night/Great Wave references.

Painter uses the existing10train/2val caches plus the two verified private v1 adapters, not regenerated styles or pretrained-model transfers. Depth uses only validation047/074. Compact cache transfer is549,583,822bytes for training or90,985,832bytes for validation, plus the24,530,672byte sharp adapter and, for painter only, the two small v1 adapters. Tiny source/reference/metric JSONs are included. No original PandaSet archives, reserved8test scenes or downloaded pretrained model caches are uploaded/returned. Successful painter return keeps only final two adapters outside Git and removes the temporary optimizer/resume dump. The sealer includes child manifests correctly.

Teacher flying views are generated3DGS/Difix images. Camera RGB is decoded from256×160latent proxies. Neither teacher nor Reality is real novel-view ground truth. Losses, numerical RGB gates and fixed seeds cannot establish semantic truthfulness or zero hallucinations.

## Painter v2

**Question/hypothesis.** Do softer shallow painting statistics, frozen-Reality structural anchors, hole emphasis and paired temporal residuals reduce the v1 style/content and temporal problems while retaining useful brushwork and one-pass latency? Alternatives include weak style, continued geometry/light changes, Reality's own errors, no temporal improvement and fusion/compiler differences. This is a bundled v2 test, not an attribution ablation identifying which change caused an effect.

### Stage A: matched v1 alpha.4

Load the exact saved private v1 adapters, verifying their original return-manifest SHA256 and recording hashes in the new receipt. Generate both68frame sequences with Reality, Van Gogh.4, Ukiyo-e.4 and labeled generated teacher, world-only and neutral-white-ego versions, plus heroes. Measure v1.4 content, hole luminance, Reality/teacher lights, frame delta and motion residual. Benchmark eager versus compiled+channels-last merged Van Gogh.4, warmed batch1BF16, median/p95/FPS and decoded-RGB parity (>=40dB and<=.01L1) at8fixed frame/scene probes. No v1 training occurs.

### Stage B: fixed v2 recipe

Fresh rank16/alpha32 attention+FFN adapters only; fused Reality weights, mask embedding and Tiny frozen. On each micro-batch sample exactly two consecutive pairs, with starts0–66. Share each pair's hole rectangle and reference-dropout draw. Encode the augmented rough input, obtain detached base_z/base_rgb at style scale0, then predict at scale1 on those identical inputs. This adds a frozen base forward during training; the paired temporal term does not need another image/model forward. Frozen Tiny decoding still propagates gradients into predicted latents. Mark rough latents gradient-bearing for checkpointed blocks with frozen input convolutions.

All RGB losses use active rows6:313:

| Term | Weight | Anchor/feature policy |
| --- | ---: | --- |
| Content |1.50| Frozen Reality, channel-normalized squaredL2, VGG8/15/22 |
| Gram |.45| Painting, only3/8/15; omit22 |
| AdaIN mean/std |.10| Painting, only3/8; omit15 |
| Luma Charbonnier |1.50| Reality, spatial weight1+2(1−mask), nearest upsample mask to320×512 |
| Saturated-light Charbonnier |1.50| Reality bright/saturated heuristic, empty mask gives0 |
| Latent pseudo-Huber |.35| Detached base_z,c=.1 |
| Adjacent temporal Charbonnier |1.50| (pred_odd−pred_even)−(base_odd−base_even) |

Gram remainsFFᵀ/N with squared Frobenius divided byC²; feature/statistic extraction shares the existing frozen VGG pass. No loss normalization or weights are silently adapted after seeing outcomes.

Train400updates/style (800main total), batch4×grad_accum4=16, AdamW1.5e−4→1.5e−5cosine,40step warmup, EMA.99, hole.30, refdrop.15, gradclip1. Three CUDA preflight updates are excluded, then adapters/optimizer/RNG reset. Check finite losses, nonzero finite LoRA-B gradients, weighted Gram+AdaIN<=3.0 at initial baseline and all preflight updates, and measured remaining throughput plus900seconds evaluation headroom against the lease. Both styles get an initial style-sum check. A failed gate aborts full training with diagnostics. Weighted terms are logged at step100; term magnitudes are not mislabeled per-term gradient norms.

Validate EMA at0/100/200/400, including both scenes, and save progression strips. Return final400step `vangogh_v2_lora.safetensors`/`ukiyoe_v2_lora.safetensors` privately. Teacher-relative diagnostics remain separate from training anchors.

### Stage C: evaluation

Save both-style alpha0/.4/.7/1blend strips, Reality/v1.4/v2.7/v2.1matched frame55comparison rows, both68frame four-panel world/ego GIFs and heroes. Generate constant+25degree68frame filtered orbits at alpha.7 for both styles/scenes and corresponding5yaw strips. Media use merged eager inference; eager/compiled parity and timing are reported separately.

Compute content-to-Reality, exact-full-resolution mask==0hole luminanceL1, lightL1 versus Reality and teacher separately, active frame_delta_l1/motion_residual_l1 for all requested alpha variants. Include original v1/ControlNet/SD-Turbo receipts, with hardware/reference limitations. Benchmark eager and compiled+channels-last merged Reality/Van Gogh/Ukiyo-e, batch1BF16, using the new RGB gate and separate weight-merge time. Compilation gets180seconds per arm; failures are explicit results, not automatic paid resubmissions.

**Acceptance.** Engineering completion requires800updates and complete private-adapter/media/metric evidence. Scientific acceptance requires user review of style utility, vehicle structure/count, hole luminance, lights and flicker against matched v1.4, not just lower loss. No zero-hallucination guarantee, instant slider, or exact-equal-speed assumption.

## Depth frontend acceleration

**Question/hypothesis.** Can compilation, camera count or resolution reduce frontend cost without materially changing the compiled v4 output? Alternatives include camera coverage loss, disconnected scale graphs, depth-boundary changes causing large splat differences, moving-car reuse ghosts or no actual loop speedup.

Reference is the original `OrbitFrontend` with all6cameras,392,eagerFP16 and filter.12. Use a separate eager Tiny copy for camera/reference preparation, independent of the compiled refiner Tiny. Keep eager and compiled depth weights in separate frozen storage to avoid CUDA-graph parameter-address changes. The downstream refiner is compiled+channels-last BF16, V2/front.

At frame55, both scenes and yaws−25/−12/0/+12/+25, record exact active512×307z-buffer winning-camera provenance after live-priority causal history, excluding pinhole-fill pixels. IDs follow cache order front/front_left/front_right/left/right/back. These disjoint winning fractions can sum below1due to holes; they are not guessed camera frustum importance scores.

Matrix: baseline6cam392eager; compiled6cam392; compiled5cam392no-back; compiledfront3cam392; compiled6cam336; compiled5cam336; compiled5cam280; compiledfront3cam280; stride2compiled6cam392 diagnostic. Input shapes are actually392×630(28×45tokens),336×532(24×38),280×448(20×32), rather than square tensors.

Each row reports warmed median/p95 CUDA-event spans and synchronized wall times for camera Tiny decode, preprocess, depth forward, scale alignment, cached-history reprojection and one-new-live-frame total frontend. Record alignment edges/scales/connectivity for reduced camera counts. CUDA-event spans may include CPU-control gaps in synchronization-heavy alignment; do not call them isolated kernel-only timings. Record active rough observed coverage, downstream RGBPSNR/L1 and Gaussian11×11SSIM. RGB gate is full512×320letterbox, matching v4; SSIM is active crop. A row gets90seconds for compile/measurement; lease-headroom skips remain explicit.

Numerically eligible candidates must pass>=40dBPSNR and<=.01L1 at all10probes. Select the fastest non-stride candidate provisionally, then require **every frame** in both68frame orbit sequences to pass the same gate. Record temporal diagnostics; if this fails, fast GIFs fall back to baseline and no optimization is approved. Sparse pixel gates cannot prove no lost cars; visual review still decides promotion. No candidate means retaining baseline.

Stride2 reuses the previous even frame's RGB/depth/intrinsics/**old camera-to-world poses**, preserving its static world cloud and projecting into the current target. It must not reinterpret old depths under new camera poses. This is invalid for moving content; save matched68frame baseline/stride2comparison GIFs (with eager392depth to isolate reuse) and temporal receipts for car-lag inspection. Never automatically select stride2 based on sparse numerical parity.

Measure the synchronized full loop for baseline and provisional candidate: current needed camera-proxy decode, depth/alignment, causal reprojection/filter/fill, compiled refiner, GPU→CPU background transfer and cached OpenCV ego overlay. Warm each pose sprite outside the timed loop; report actual cache-hit fraction and overlay time, excluding dynamic rasterization. Exclude front-reference preparation, native JPEG/pose ingestion and display. Exclude first8history warmup frames, record median/p95/FPS across60frames/scene. Do not use the screenshot's124+36.6+.8sum as a substitute for measured loop latency.

**Acceptance.** Complete matrix or explicit per-row failures/skips, coverage, comparison sheets, sequence checks and loop timings. Keep fast GIF names even if baseline fallback is necessary, with clear receipts. User must inspect cars and orbit borders before any default change. No training, root hero promotion or production frontend-default change occurs in this campaign.
