# Reality v4 and painter LoRAs: frozen Colab protocol

This implements the two screenshot prompts IMG_0358–0361, with the user's explicit backend override: **Colab CLI with caffeinate**, requesting an **L4**, not Vast. The requested RTX3090 table becomes an actual-assigned-GPU table; no cross-hardware equivalence is implied. Keep all earlier `docs/results/*` files unchanged. Use one named Colab environment for both stages, reusing installed packages and downloaded models. Retrieve only requested media, JSON receipts, two private LoRA adapters, and a latest resumable state only if the experiment fails before completion.

Before allocation, the account reported **75.18 compute units** and **zero active assignments**. The campaign has a **6-unit ceiling**, at most10800wall seconds, and reserves10% unit headroom. Record the actual assigned rate, subtract allocation/upload time, enforce the remaining lease remotely, and stop/unassign the named runtime after artifact retrieval. A local `caffeinate -i -w <controller_pid>` guard covers the entire Colab CLI lifecycle. An independent remote lease and final idle-release timer protect against local disconnection. No Vast/RunPod rental is included.

## Frozen baseline and data

Both stages load the fused sharp step700 EMA selected in result commit `77b3a6a`, SHA256 `8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8`. This remains a user visual override despite previously reported PSNR/VGG regression. Use the same pinned Difix custom source, t199, deterministic V2 paired target/front reference, TAESD and metric Depth Anything V2 Small.

V4 evaluates only validation047/074 (68frames each). Painter training uses the existing ten train caches and validates on047/074. Original PandaSet archives and the eight reserved test scenes remain untouched. The complete12cache upload is **549,583,822 bytes**, plus the selected adapter **24,530,672 bytes**, source and approximately731KB of artwork references. These compact caches are necessary for the requested training; no synthetic styled dataset is generated or transferred.

**Target disclosure:** Branch-A flying-view targets are generated3DGS/Difix teacher images, not real novel-view photographs. Soft feature and photometric losses cannot establish semantic truthfulness, zero missed cars, zero hallucinations, perfect signal colors, or geometric correctness.

## Experiment1: v4 orbit and compilation

**Question.** Does the boundary filter improve the practical orbit candidate, and can BF16 acceleration satisfy the newly requested decoded-RGB approval criterion?

**Baseline.** Geometry diagnostic `870cc52` and v3 media remain immutable. Their old strict latent failures are not reclassified. The screenshot's claim that BF16 mantissa rounding alone explains all divergence is unproven without additional numerical isolation.

Make `OrbitFrontend.render(..., flying_pixel_max_log_diff=.12)` the default; explicit `None` disables filtering for regression. The old diagnostic's live/history baseline calls explicitly pass `None` to preserve its decomposition. Keep V2 front reference, existing causal history and grounded neutral-white OpenCV ego overlay. Render two68frame orbit GIFs and five-yaw strips at−25/−12/0/+12/+25, with current depth/calibration proxy limitations unchanged.

For all ten scene/yaw probes, compare to eager contiguous BF16. Report latent max/mean absolute difference, RGB PSNR/L1 and an absolute RGB difference image amplified10×. **New visual gate:** RGB PSNR>=40dB **and** RGB L1<=.01 for every probe. Report the old maxabs<.01 latent gate separately. This is an explicitly requested change in approval criterion, not evidence that latent arithmetic is equivalent or that images are semantically correct.

Measure warmed batch1BF16 median/p95/FPS for:

1. eager NCHW;
2. eager channels-last;
3. compile-only NCHW, `torch.compile(mode='reduce-overhead')`;
4. compile plus channels-last.

Restore the identical contiguous baseline between variants. Compile the Tiny encoder/decoder and fused UNet, preserving the learned mask hook. Save eager media before compilation. Each variant has a360second compile/probe allowance. Record timing even for a rejected path, labeled unapproved; compilation failures are results, not automatic retry requests.

The two-stream probe overlaps an independent next-frame six-camera depth forward pass with refinement of a previous, already available rough frame. Compare synchronized sequential and overlap wall times, plus individual CUDA-event components. Do not claim same-frame dependency removal or full native JPEG/pose/depth/projection/display latency. Report actual hardware and any CUDA-graph/stream incompatibility.

**Criteria.** Engineering completion requires both orbit GIFs, both strips, all four variant records (including explicit errors), timings, parity JSON and difference sheet. Acceleration approval is per new RGB gate; neither lower latency nor a passed RGB gate establishes geometry or semantic correctness. Visual orbit improvement still requires review.

New directory only: `docs/results/pandaset-reality-v4-compiled/`.

## Experiment2: single-pass painter adapters

**Question.** Can direct painting-statistic losses yield useful stylization with less structure disruption and lower inference latency than the extra ControlNet/SD-Turbo passes?

**Hypothesis.** A small style adapter on frozen Reality can change palette/texture while preserving more content than a second generative pass. Alternatives include little visible style, distorted structure, teacher errors, style loss overwhelming content, temporally unstable textures and BF16 merge error. Single-pass architecture does not guarantee equal latency or correctness.

Artworks are small pinned public-domain2D references from Commons:

- [Van Gogh: The Starry Night,1889](https://commons.wikimedia.org/wiki/File:VanGogh-starry_night_ballance1.jpg), a compact color-balanced reproduction; avoid the unavailable664MB Google scan.
- [Hokusai: The Great Wave off Kanagawa,1830–1832](https://commons.wikimedia.org/wiki/File:Katsushika_Hokusai_-_The_Great_Wave_off_the_Coast_of_Kanagawa.jpg), Tokyo Fuji Art Museum impression; avoid a modern recut copy.

Download URLs, source hashes/bytes, resized hashes/bytes and rights notes are in `configs/painter_style_pins.json`. RGB LANCZOS stretch to512×320 is explicit; painting statistics have no spatial correspondence to driving scenes.

Freeze the already-fused Reality UNet base, mask embedding and TAESD. Add fresh rank16/alpha32 LoRAs to attention and FFN linear layers only. Only these FP32 adapter parameters are optimized. Frozen Tiny decoding still propagates gradients to predicted latents. Mark rough latents as gradient-bearing inputs to support checkpointed blocks with frozen input convolution and mask adapter.

On active RGB rows6:313, use exactly these weighted terms:

| Term | Weight | Definition |
| --- | ---: | --- |
| VGG content |1.0| Channel-normalized squared L2, layers8/15/22, spatial/layer mean |
| Luma Charbonnier |.35| RGB luminance weights .2989/.587/.114, epsilon.001 |
| Saturated-light Charbonnier |.50| Teacher max>.65 and max−min>.25; normalize by masked RGB count; zero if mask empty |
| Latent pseudo-Huber |.05| Full encoded latent anchor, c=.1 |
| VGG Gram |2.5| Gram=FFᵀ/N, squared Frobenius divided by C², layers3/8/15/22 mean |
| VGG AdaIN statistics |.5| Per-channel spatial mean/std squared difference, layers3/8/15 mean |

Use a single prediction VGG feature extraction shared by content, Gram and AdaIN. Cache style statistics and compute teacher features without gradients. VGG16 uses torchvision IMAGENET1K_V1 official filename/hash validation. Local tests check each loss's finite/nonzero input gradients, active-row masking, empty-light behavior, frozen adapter boundaries and fusion/restoration. Actual pretrained weighted magnitudes are recorded in the three-update CUDA preflight; local tiny-network tests do not establish pretrained magnitude balance.

Train each style for600updates, batch4×accumulation4=effective16, AdamW1.5e−4→1.5e−5 cosine with60step warmup, weight_decay.01, gradclip1, EMA.992, hole augmentation.30 and reference dropout.15. Three CUDA preflight updates are excluded and the adapter/optimizer/RNG are reset before training. Estimate remaining1200updates plus900seconds evaluation headroom; if this cannot fit the remaining unit lease, stop with measured throughput evidence rather than silently shorten the schedule or burn quota. Do not auto-change batch size, loss weights or scientific thresholds.

Validate EMA at200/400/600 on both scenes and save progression strips. Return the final600step adapters privately as `vangogh_lora.safetensors` and `ukiyoe_lora.safetensors`; report actual parameter/file sizes rather than assuming exactly24MB. Keep a remote latest resumable state for failure recovery; remove it from the successful final return after both adapters and media are safely written.

Evaluate both styles at alpha0/.4/.7/1 in blend strips. Fixed slider settings are temporarily merged into the frozen base, with exact original weights restored between styles. Report BF16 fusion latent differences and weight-merge/switch time separately from frame latency. This supports one inference pass at a fixed setting, not a zero-cost dynamic slider guarantee.

Generate two68frame four-panel world-only GIFs and matching neutral-white-ego versions: Reality, Van Gogh.7, Van Gogh1, Ukiyo-e1, plus frame55 heroes. Generate the requested constant+25°68frame camera-only orbit for Van Gogh1 in both scenes, using the default boundary filter and paired front reference. Record content-to-Reality, teacher masked-light L1, active-crop frame_delta_l1/motion_residual_l1 and warmed fused batch1latency for Reality and both styles. Compare temporals to prior ControlNet and SD-Turbo receipts while preserving identical metric scope and acknowledging hardware differences.

**Criteria.** Engineering completion requires1200main updates, both final adapters, all progression/blend/hero/GIF/orbit evidence and metrics. Scientific acceptance requires later visual review of car identity/count, crosswalks, lights, texture, palette and flicker. These metrics alone cannot verify zero hallucinations or establish real-world truthfulness. Do not retry an undesirable scientific result automatically.

New directory only: `docs/results/pandaset-painter-lora-512/`.

## Independent reviewer checks

Before accepting conclusions, check proxy-resolution and generative-teacher confounders, whether the filter merely increases holes, whether RGB gate approval hides semantic errors, whether temporal comparisons use the same crop/reference, whether merged timing excludes switching, and whether the actual hardware differs from prior3090 runs. No reserved-test evaluation, scaled retraining or new scientific direction is automatically authorized by successful execution.
