# Frozen Reserved Test Evaluation Protocol (8 Unseen PandaSet Scenes)

Strictly frozen, zero-tuning out-of-sample evaluation across ALL 8 previously untouched reserved PandaSet test sequences (`001, 005, 008, 020, 035, 051, 055, 065` from `configs/pandaset_validated_pilot.json`), evaluating frames `12..79` (`68 frames/scene x 8 scenes = 544 unseen frames`, active rows `6:313`).

## Hard Scientific Freeze Pins (NEVER MODIFY)

- **Frozen pre-test commit SHA:** `7e43cc09f4228d131d8ecb0c985fd3ecfecc76c6`
- **Frozen Reality adapter (sharp step-700 EMA) SHA256:** `8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8`
- **Frozen `style-distill-lora-v2` adapter & prompt SHA256s:**
  - `comic_lora.safetensors`: `cdf15e1d9435d845af4c6ad6ed64f58b9fd94999762f9675dd5e91fe5261c8c9`
  - `ukiyoe_lora.safetensors`: `41980acb3f661034371aed730efefca1847b800726a0c0e66f306319a527cf8e`
  - `comic_prompt.safetensors`: `b14d99dbbebf08b5fac61466740d06447432c95741426a5239a97b1bae950c0d`
  - `ukiyoe_prompt.safetensors`: `0a43e1cf6cf98892eeb27bde48bfbaf8c3211be593823b0116a9fce91dc29418`
- **Frozen frontend config:** `NativeOrbitFrontend` + `FastOrbitFrontend` causal 9-timestamp history (`flying_pixel_max_log_diff=0.12`, V2 paired live `1920x1080`-derived `512x307` front reference padded to `512x320`).
- **Frozen inference modes evaluated on every scene:**
  1. `reality_392_eager`: `NativeOrbitFrontend` (`392` depth, eager FP16) + compiled/fused Reality
  2. `reality_336_compiled`: `NativeOrbitFrontend` (`336` compiled FP16 depth) + compiled/fused Reality
  3. `comic_v2_a1`: `NativeOrbitFrontend` (`392` depth) + fused compiled `comic` (`alpha=1.0`, style CLIP prompt)
  4. `ukiyoe_v2_a1`: `NativeOrbitFrontend` (`392` depth) + fused compiled `ukiyoe` (`alpha=1.0`, style CLIP prompt)
- **Zero-tuning guarantee:** Zero retraining, zero threshold changes, zero cherry-picking. Every scene (`001..065`) is reported verbatim in `docs/results/pandaset-reserved-test-8scenes-frozen/`, and after publication the 8-scene reserved test split is permanently marked spent/locked.

## Ephemeral Native-JPEG Data Ingest

- Streams raw `1920x1080` camera JPEGs (`00..79.jpg`, 6 cameras) and camera poses/intrinsics directly into ephemeral remote RAM via HTTP Range from `configs/pandaset_archive.json` (CRC32 verified by `ZipFile.read`), one scene at a time, leaving zero archives or JPEGs in Git or returned artifacts.

## Teacher-Free Real-Camera / Reality-Relative Metrics

Because no offline 3DGS teacher is fitted on test scenes (honestly disclosed in every report), metrics measure:
- **Geometry & coverage:** `rough_observed_ratio`, `hole_ratio`, `scale_align_connected_frac`, `mean_front_camera_luminance`.
- **Observed real-pixel fidelity (`observed == True` only):** PSNR and L1 between raw projected real camera pixels and refined `reality_392_eager`.
- **Temporal stability (`68 frames/scene`):** `frame_delta_l1` and `motion_residual_l1` across all 4 frozen modes.
- **Style preservation vs Reality:** `vgg_content_vs_reality`, `luma_hole_l1_vs_reality`, `signal_light_l1_vs_reality` for `comic_v2_a1` and `ukiyoe_v2_a1`.
- **Steady-state native-JPEG synchronized latency (`60` frames after 8-frame warmup):** median ms & FPS for `reality_392_eager` and `reality_336_compiled` plus stage breakdown (`jpeg_decode_cpu_ms`, `depth_ms`, `scale_align_ms`, `splat_ms`, `front_ref_ms`, `refiner_ms`, `overlay_ms`).

## Uncurated Visual Evidence Required

- `test_8scenes_overview_frame55.png`: `8 rows (001..065) x 5 columns` (`Native Front Cam | Raw Rough Projection | Reality v4 (ego) | Comic v2 1-step (ego) | Ukiyo-e v2 1-step (ego)`) at fixed frame 55 (eval index 43).
- `test_8scenes_orbits_5yaw.png`: `8 rows (001..065) x 5 yaws` (`-25, -12, 0, +12, +25`) for `Reality v4 (ego)` at frame 55.
- Programmatic highlight selection (`argmax` / `argmin` of `mean_front_camera_luminance` recorded in `selection_receipt.json`) with 68-frame 4-panel world+ego GIFs (`unreality_{scene}_test_4panel_ego.gif`), hero PNGs, and `±25 deg` camera-only orbit GIFs (`orbit_{scene}_{mode}_test.gif`) + 5-angle PNG strips for both selected scenes.
