# Next Campaigns Protocol: Sync-Free Depth Frontend v2 & Paired ControlNet-Distilled Style LoRAs

Frozen protocol before remote GPU execution. Primary backend: `colab` CLI (`L4`, 71.40 CU available); automatic fallback on pre-workload allocation/preflight failure: `vast-run` (`RTX 3090`, `<= $0.30/hr`).

| Campaign | Colab L4 ceiling | Colab max wall | Vast 3090 cap | Vast max wall | Result directory |
| --- | ---: | ---: | ---: | ---: | --- |
| `depth_accel_v2` | 1.5 CU | 2400 s | \$0.35 | 2100 s | `docs/results/pandaset-depth-frontend-accel-v2/` |
| `style_distill_v1` | 4.5 CU | 7200 s | \$0.75 | 6900 s | `docs/results/pandaset-style-distill-lora-512/` |

## Immutable Baselines and Data Scope

- Prior `docs/results/*` files, `configs/painter_lora.json`, `configs/painter_lora_v2.json`, and existing production defaults in `OrbitFrontend`, `align_camera_scales`, `rasterize`, and `PainterLoss` remain untouched.
- Both campaigns use only the staged compact caches (`90,985,832` validation bytes for `047`/`074`, or `549,583,822` train+val bytes across the 10 train + 2 val scenes) and the sharp step-700 Reality adapter (`77b3a6a`, SHA256 `8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8`).
- No native PandaSet archive download and no access to the eight reserved PandaSet test scenes.
- Trained `.safetensors` adapters are returned privately and never committed to Git.

## Campaign 1: `depth_accel_v2` (Zero-Training Sync-Free Frontend)

**Hypothesis:** Vectorizing `align_camera_scales_fast` (eliminating 15-pair Python loops and GPU→CPU syncs) and replacing the 9-timestamp `OrbitFrontend.render()` Python loop + boolean-indexed `rasterize()` with cached world points and bit-packed sync-free `rasterize_batched_history()` (`FastOrbitFrontend`) removes ~120 ms of frontend latency while achieving near-exact numerical equivalence (`PSNR >= 40 dB`, `L1 <= 0.01`) against `baseline_6cam_392_eager`.

- **Matrix:**
  1. `baseline_6cam_392_eager`: original `OrbitFrontend` (6 cameras, 392, eager FP16)
  2. `fast_6cam_392_eager`: `FastOrbitFrontend` (6 cameras, 392, eager FP16)
  3. `fast_5cam_392_noback_eager`: `FastOrbitFrontend` (5 cameras dropping unused `back`, 392, eager FP16)
  4. `fast_6cam_392_compiled`: `FastOrbitFrontend` (6 cameras, 392, isolated `channels_last` + `torch.compile(mode="reduce-overhead")`)
  5. `fast_5cam_392_noback_compiled`: `FastOrbitFrontend` (5 cameras, 392, isolated `channels_last` + `torch.compile(mode="reduce-overhead")`)
  6. `fast_6cam_336_compiled`: `FastOrbitFrontend` (6 cameras, 336, isolated `channels_last` + `torch.compile(mode="reduce-overhead")`)
- **Warmup & Gates:** Each unique compiled `(cameras, size)` model is an independent `copy.deepcopy` warmed outside the 90s measurement alarm. Primary selection requires all 10 probes (`047`/`074` × yaws `[-25, -12, 0, +12, +25]`) AND all 136 frames of both 68-frame orbit sequences to pass `decoded_rgb_psnr_db >= 40.0` and `decoded_rgb_l1 <= 0.01` against `baseline_6cam_392_eager`. Synchronized 60-frame steady-state loop latency is measured for `baseline`, `candidate`, and (as a labeled diagnostic) `fastest_compiled`.

## Campaign 2: `style_distill_v1` (Paired ControlNet-Distilled Single-Pass Style LoRAs)

**Hypothesis:** Distilling 4-step Depth+Canny ControlNet/LCM teacher outputs (`comic`, `ukiyoe`) into rank-16/alpha-32 LoRAs on the frozen sharp Reality Difix+TAESD backbone using spatially aligned `rgb_l1 + perceptual + latent + lights + adjacent-temporal` losses eliminates Painter v2's global-Gram spatial blob collapse while retaining ~36 ms compiled / ~64 ms eager single-pass inference.

- **Stage A (Offline Teacher Cache):** Generate paired 4-step Depth+Canny ControlNet/LCM targets across all 10 training scenes (680 frames) and 2 validation scenes (136 frames) for `comic` and `ukiyoe`.
- **Stage B (Training):** 3 excluded CUDA preflight updates (verifying finite losses, nonzero `lora_b` gradients, unchanged frozen `mask_embed`, and throughput headroom), followed by 400 updates/style (800 total, `batch 4 × grad_accum 4 = 16`, AdamW `2e-4 -> 2e-5` cosine, 40-step warmup, EMA `0.99`, hole dropout `0.30`, reference dropout `0.15`).
- **Stage C (Evaluation & Media):** Render validation comparisons (`teacher_vs_student`, `blend`, 4-panel world/ego GIFs and heroes, `+25°` fast-frontend orbits, and 5-yaw strips), compute student-vs-teacher fidelity + Reality-relative preservation/temporal metrics, and benchmark eager vs compiled+channels-last inference.

## Campaign 3: `native_ingest_v1` (Native `1920×1080` Camera JPEG Ingest Benchmark)

- **Budget & Hardware:** Colab L4 ceiling `1.5 CU` (`max_seconds=2400`) or Vast RTX 3090 fallback `$0.35` (`max_price=$0.30/hr`, `max_seconds=2100`).
- **Scope & Data Policy:** Validation-only (`047`, `074`). Native `1920×1080` camera JPEGs (`00..79.jpg` across the 6 cameras) and camera JSONs are fetched directly into ephemeral remote memory via HTTP Range from pinned `configs/pandaset_archive.json` (CRC32-verified by `ZipFile.read`, `< 160 MiB`, never touching the 8 reserved test scenes or persisting native JPEGs/archives).
- **Measurements:** Parallel `cv2.imdecode` + `INTER_AREA` resize (`NativeOrbitFrontend`), pose parity check against cached `camera_to_world` (`atol=1e-4`), true raw-JPEG-to-display steady-state 60-frame loop FPS (including live front-reference TAESD encoding) across `proxy_eager_392`, `native_jpeg_eager_392`, and `native_jpeg_compiled_336`, plus 136-frame teacher-relative PSNR / VGG / Hole L1 comparison.

## Campaign 4: `style_distill_v2` (Stronger ControlNet-Distilled Style LoRAs)

- **Budget & Hardware:** Colab L4 ceiling `5.5 CU` (`max_seconds=7800`) or Vast RTX 3090 fallback `$0.85` (`max_price=$0.30/hr`, `max_seconds=7200`).
- **Hypothesis:** `style_distill_v1`'s soft contrast (`15.18 dB` Comic, `18.04 dB` Ukiyo-e vs teacher) stemmed from linear-only LoRA capacity, `'remove degradation'` prompt conditioning, photorealistic front-reference cross-view attention, and strong Reality temporal/L1 clamping. Conditioning Difix on style-specific CLIP prompts, adding spatial `3×3` `Conv2d` + `Linear` LoRAs (`ConvLinearPainterLoRA`, zero extra inference pass once fused), supervising **both** interleaved views (`DifixRefiner.forward_both`) against batched 4-step ControlNet teachers, and adding `4×8` spatial-tile Gram/AdaIN + `sobel_l1` edge losses (`DistillLossV2`) recovers bold teacher stylization at the same ~36.5 ms compiled runtime.
- **Schedule:** `10 train + 2 val` compact caches (`549,583,822` bytes), 3 excluded CUDA preflight updates, 400 updates/style (800 total), eager + compiled parity/timing benchmarks, and full 136-frame validation + `+25°` fast-frontend orbits.
