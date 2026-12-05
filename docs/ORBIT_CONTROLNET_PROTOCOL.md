# Orbit diagnostics and depth-controlled wild themes

Frozen before the two inference pilots requested in IMG_0353–0357. No new training, original PandaSet archive transfer, or reserved-test access is authorized by this protocol. Both pilots use only the checksum-verified compact validation caches **047 day / 074 night** (68 frames each, frames 12–79) and the sharp step-700 EMA selected in result commit `77b3a6a`. This checkpoint was selected by user visual override despite its previously reported PSNR/VGG regression.

The screenshot statements about geometry locking, reliable vehicle swaps, zero flicker, and readiness to scale are hypotheses. A completed script cannot establish those claims.

## Trial 1: orbit geometry and references

**Question.** Are stretched cars and orbit trails caused by projected depth boundaries, historical splats, or reference-view mismatch?

**Hypothesis.** Rejecting steep local log-depth boundaries before unprojection and using an optical-axis-matched current camera can reduce visible stretching. Alternatives include inaccurate low-resolution camera-proxy depth, moving traffic in history, missing coverage, or the refiner itself. The filter can remove useful surfaces and create holes; angle matching can select front at every requested yaw.

At frame 55 in both scenes, yaws −25, −12, 0, +12, +25 form five columns. The five decomposition rows are live-only rough, v3 spatially filtered history rough, history plus the depth filter, v3 rough refined with fixed front reference, and depth-filtered rough refined with angle-matched reference. Every variant retains the same one-pass pinhole close and active rows 6:313. All diagnostic sheets exclude the illustrative ego overlay.

The optional filter accepts a valid positive finite depth only when every 3×3 neighbor differs by at most **0.12 in log depth**. Invalid neighborhoods are rejected. No depth repair is performed. Current and past splats use the same filter when enabled. V3 history remains causal, up to eight past timestamps plus live, with past eligibility ego z<−1.15m or horizontal distance>18m, and live priority.

Reference selection maximizes the cosine of each calibrated camera optical axis and the target optical axis. Decode the selected live latent, bilinear resize to 512×307, black-letterbox top6/bottom7 and encode with TAESD. The separate three-row ablation refines identical filtered rough inputs using fixed-front V2, angle-matched V2, and true V1 ordinary attention with the learned mask adapter retained. V1 changes attention topology, so any difference is not attributable to reference pixels alone.

Candidate 68-frame orbit GIFs for both scenes use filtered splats, matched references and the same cached neutral white ego. Requested filename `orbit_047_improved.gif` labels a candidate; it is not an improvement claim. Decoded 256×160 camera proxies and monocular metric depth remain the source. The front-camera-center FLU reference is a proxy, not measured vehicle/IMU origin.

**Measurements.** Observed coverage, rough-image L1 differences, actual selected camera indices/cosines, per-frontend depth wall timings; warmed BF16 CUDA-event filter overhead, complete V2 and V1 encode/refine/decode, reference preparation separately. These are diagnostics, not ground-truth geometry scores.

Compilation has two independent arms: channels-last eager only and compile-only reduce-overhead on contiguous NCHW. Compare the entire Tiny-encoder + fused-Difix latent chain to contiguous eager, plus decoded RGB PSNR/L1. Preserve strict **maxabs <0.01**. Save eager media first; each arm has a 360-second compile allowance. Failed parity/compilation is recorded, with no automatic paid retry. Approved-arm timing excludes compilation warmup.

**Success/failure.** Engineering completion requires both sheets and both 68-frame candidate GIFs, timing records and both compile arms (including explicit failure records). A scientific visual win requires subsequent inspection of car shape, ghosts, holes, road continuity and night lanes against v3. More coverage or lower RGB change alone cannot pass that gate. Compile approval requires strict parity; targets are never relaxed.

One paid Vast attempt, **$0.60 cap**, hourly ceiling **$0.30**. New directory only: `docs/results/pandaset-orbit-geometry-diag-512/`.

## Trial 2: depth-ControlNet wild themes

**Question.** Can stronger theme changes produce useful fantasy scenes while retaining traffic layout better than the existing SD-Turbo pass?

**Hypothesis.** SD1.5 + LCM-LoRA with predicted depth conditioning improves the structure/style tradeoff over unconstrained styling. Alternatives include inaccurate conditioning, no semantic vehicle replacement, prompt conflicts, per-frame depth normalization shifts and temporal inconsistency. Depth is predicted from generated Reality, not measured truth.

Use the pinned SD1.5 rehost plus LCM SD1.5 LoRA, depth ControlNet v1.1, optional Canny ControlNet for Comic, and TAESD. This standard UNet avoids timestep-conditioning compatibility assumptions of the Dreamshaper LCM alternative. Exact revisions, SHA256 and bytes are in `configs/controlnet_unreality_pins.json`; remote downloads verify every listed file. Large weights are never downloaded to the Mac or returned from the rental.

All forward calls run inside ordinary `single_view_attention()` to isolate them from Difix's global paired-attention patch. The already-loaded pinned DAv2 Small predicts metric depth on Reality active rows6:313 at its 392 lower-bound preprocessing size. Resize to 512×307, invert, normalize by per-frame 2/98 percentiles, quantize RGB uint8 and black-letterbox. Canny uses RGB-to-gray, thresholds100/200 on the same active crop.

Frame55 calibration uses strengths **.65/.80/.92**, depth scales **.70/.90**, four actual updates, CFG1.5 and seeds917/918 reset every call. Three theme rows × (Reality plus six settings) are saved for both scenes. Comic calibration also uses Canny0.30. Default wild strength/depth **.85/.80** and Comic **.70/.75 plus Canny.30** are explicitly user-predeclared, **not claimed visually selected** from the grid.

The pinned diffusers0.25.1 img2img default truncates `floor(steps*strength)`. The subclass instead uses LCMScheduler's native strength-adjusted original 50-step grid and evenly chooses exactly four or two updates. Actual timestep lists and model-update counts are checked by the CPU integration tests and recorded by the real run. This is a documented scheduling choice.

Exact prompts are in `unrealityview.demo.controlnet.PROMPTS`: Comic, cyberpunk hover-jets, alien metropolis/hovercraft. Generate all136 validation frames as both world-only and neutral-white-ego 2×2 Reality/Comic/Jets/Alien layouts, with frame55 heroes. Ego compositing occurs after styling; it cannot validate occlusion. Seed reset repeats initial and inter-step LCM randomness, but does not guarantee temporal consistency.

**Measurements.** Calibration active-RGB L1 relative to Reality; active-crop frame_delta_l1 and motion_residual_l1 for every theme; warmed CUDA-event Difix+Tiny, predicted depth+map, depth-only CN+LCM+Tiny4, depth+Canny CN+LCM+Tiny4 and depth-only2. Save a same-seed four-vs-two image probe. Report component scope; no unsupported 8ms depth assumption or end-to-end FPS claim.

**Success/failure.** Engineering completion requires both calibrations, four 68-frame world/ego GIFs, four heroes, actual-step receipts, temporal metrics and timings. Visual review must separately judge real semantic jet/saucer changes, lane/traffic displacement, night degradation and flicker against the previous SD-Turbo baseline. Execution success and deterministic seeds do not establish geometry locking or readiness for training scale-up.

One paid Vast attempt, **$0.80 cap**, hourly ceiling **$0.30**. New directory only: `docs/results/pandaset-controlnet-unreality-512/`.

## Lifecycle, transfer and review

Canonical `vast-run` owns provisioning, SSH readiness, cost watchdog, sealed artifact return and destruction. No manual lifecycle polling or ad-hoc SSH. Infrastructure and workload failures remain separate. No automatic paid resubmissions. Execute the pilots sequentially; if trial1 fails engineering completion, withhold trial2 pending diagnosis to avoid repeating a shared setup failure. A negative visual/parity result alone does not block the independent trial2.

Upload only tracked runtime code/configs, **90,985,832 bytes** of validation caches and **24,530,672 bytes** of the selected adapter per rental (about110.2MiB plus source). No train/test cache upload. Retrieve only media, small JSON receipts and runner logs; no checkpoints, model caches, archive re-download or native data. Hash-protect all prior `docs/results/*` and publish each trial into its new directory only.

Before accepting findings, review confounding factors separately: proxy resolution, monocular-depth error, changed V1 attention, per-frame conditioning normalization, CPU/GPU timing scope and overlays. A person must inspect the rendered evidence before choosing a scientific winner. Automated reports remain marked visual-review-required.

### Authorized ControlNet infrastructure retry

The first ControlNet submission failed before rental creation because its selected offer disappeared (`no_such_ask`). It incurred $0 and produced no workload results. The user authorized a fresh submission on December 5, 2026. Preserve that receipt and all geometry results. The retry retains the identical inference design, $0.80 attempt cap and $0.30/hour ceiling, and publishes separately to `docs/results/pandaset-controlnet-unreality-512-retry1/`. No geometry rerun is included.
