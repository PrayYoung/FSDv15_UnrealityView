# PandaSet flying teacher / paired explicit3D export

**12/12 scenes exported.** Three resumable four-scene chunks;10train/2val from the existing split. No reserved scene is opened or listed. Training remains gated by visual approval of all scenes.

| Chunk | Scene | Split | Native PSNR | Ground alpha min | Status |
| --- | --- | --- | ---: | ---: | --- |
| 1 | [040](scenes/040/inspection.png) | train | 26.438 | 0.9942 | exported |
| 1 | [006](scenes/006/inspection.png) | train | 24.844 | 0.9980 | exported |
| 1 | [067](scenes/067/inspection.png) | train | 30.124 | 0.9936 | exported |
| 1 | [047](scenes/047/inspection.png) | val | 25.584 | 0.9981 | exported |
| 2 | [034](scenes/034/inspection.png) | train | 25.157 | 0.9947 | exported |
| 2 | [011](scenes/011/inspection.png) | train | 24.690 | 0.9974 | exported |
| 2 | [084](scenes/084/inspection.png) | train | 23.209 | 0.9679 | exported;PSNR<24 review flag |
| 2 | [073](scenes/073/inspection.png) | train | 29.877 | 0.9993 | exported |
| 3 | [027](scenes/027/inspection.png) | train | 25.947 | 0.9954 | exported |
| 3 | [024](scenes/024/inspection.png) | train | 24.538 | 0.9896 | exported |
| 3 | [099](scenes/099/inspection.png) | train | 23.648 | 0.9637 | exported;PSNR<24 review flag |
| 3 | [074](scenes/074/inspection.png) | val | 27.242 | 0.9969 | exported |

Pose B teacher uses six cameras, 800k LiDAR initialization, near_randoms=10000 and 20000 configured iterations. Held-out native PSNR must be >=22 dB (flag <24), and minimum lower-band raw alpha >=0.85. Difix runs at 640x384 with native front references. Numerical pass does not establish correct novel geometry.

The student frontend uses FP16 metric Small at 392, causal t>t-5>t-10 projection and one-pass pinhole fill. M includes inferred fills; observed_M records actual projection coverage. Current-covered identity does not establish universal ghost rejection.

Caches contain paired lossless RGB and FP16 TAESD latents at 512x320 and 320x192, binary masks, native-JPEG camera features and full calibration/timestamps. Shared letterboxing preserves paired alignment.

Only reports, receipts and inspection strips are in Git. Compact dataset caches stay in private runner returns. After the timeout failure, one final reconstruction checkpoint may also return for a scene whose export failed; it is retained only until that scene has a verified cache. Native archives, base models and environments are not downloaded. Each scene records its own implementation recipe hash; recovery/throughput safeguards changed after Chunk 1, while selection, model settings and quality gates stayed fixed.

Estimated rental cost recorded so far: **$4.8589**. The current operational aggregate safeguard is $8.00; attempt/chunk allowances are recorded in campaign receipts. These estimates are not provider invoices. Every rental must be verified destroyed before advancing.

[Frozen protocol](../../FLYING_EXPORT_STEP2.md) · [Full summary](summary.json) · [Selection](selection.json)

![Scene 040:front,3-ts rough,M,teacher](scenes/040/inspection.png)

![Scene 006:front,3-ts rough,M,teacher](scenes/006/inspection.png)

![Scene 067:front,3-ts rough,M,teacher](scenes/067/inspection.png)

![Scene 047:front,3-ts rough,M,teacher](scenes/047/inspection.png)

![Scene 034:front,3-ts rough,M,teacher](scenes/034/inspection.png)

![Scene 011:front,3-ts rough,M,teacher](scenes/011/inspection.png)

![Scene 084:front,3-ts rough,M,teacher](scenes/084/inspection.png)

![Scene 073:front,3-ts rough,M,teacher](scenes/073/inspection.png)

![Scene 027:front,3-ts rough,M,teacher](scenes/027/inspection.png)

![Scene 024:front,3-ts rough,M,teacher](scenes/024/inspection.png)

![Scene 099:front,3-ts rough,M,teacher](scenes/099/inspection.png)

![Scene 074:front,3-ts rough,M,teacher](scenes/074/inspection.png)

The subsequent Step3 request records user-declared visual approval of all twelve scenes, including084and099. [Approval receipt](visual_approval.json) supersedes the at-export pending-review fields; immutable cache quality records are preserved. [Updated512×320training protocol](../../HYBRID_P25_TRAINING.md).
