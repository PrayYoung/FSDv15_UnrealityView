# UnrealityView

**Camera-only elevated chase views, inspired by FSD.** Offline dynamic 3DGS + Difix teaches a shared single-pass renderer; online inference streams surround cameras with monocular metric depth, causal road-history splatting, zero-shot `±25°` orbit, and single-pass stylized worlds—with **zero LiDAR and zero per-scene Gaussian optimization at runtime**.

> **Status & Scientific Boundary:** Model selection used **validation scenes `047` (day) and `074` (night)**. All **8 reserved PandaSet test scenes (`001, 005, 008, 020, 035, 051, 055, 065` · 544 unseen frames)** were evaluated once under a strictly frozen, zero-tuning protocol and the test split is now **permanently locked**. Research visualization prototype only—not a vehicle perception or control system.

---

## Visual Showcase

### 1. Six Surround Cameras → Elevated Reality View (Scene `047`)

![Six synchronized surround cameras beside the elevated Reality View](docs/showcase/input-vs-reality-047/input-vs-reality-047.gif)

68 synchronized source frames (`10 FPS` playback) from `047`: six native PandaSet cameras (left) drive a single calibrated camera-only elevated render with a grounded 3D ego overlay (right). [Higher-quality MP4](docs/showcase/input-vs-reality-047/input-vs-reality-047.mp4) · [Full-size poster](docs/showcase/input-vs-reality-047/poster.png)

### 2. Single-Pass Stylized Worlds & Zero-Shot `±25°` Camera Orbit (`36.1 ms` Compiled Refiner)

Using `ConvLinearPainterLoRA` (spatial `3×3` ResNet + attention/FFN LoRAs, fused to zero runtime overhead), style CLIP prompts, and dual-view distillation (`style_distill_v2`), **one UNet denoising step** renders bold **Comic** ink cel-shading and **Ukiyo-e** woodblock styles while preserving road geometry and vehicles—`11.6×` faster than the `418.5 ms` 4-step Depth+Canny ControlNet teacher.

![Reality, Comic v2 1-step, Ukiyo-e v2 1-step, and 4-step ControlNet teacher](docs/results/pandaset-style-distill-lora-v2-512/hero_047_distill_v2_4panel_ego.png)

| Native 1080p Reality Orbit (`047`) | Comic v2 1-Step Orbit (`047`) |
| :---: | :---: |
| ![Native 1080p Reality Orbit](docs/results/pandaset-native-camera-ingest-512/native_orbit_047.gif) | ![Comic v2 1-step Orbit](docs/results/pandaset-style-distill-lora-v2-512/orbit_047_comic_distill_v2.gif) |
| **Ukiyo-e v2 Day Orbit (`047`)** | **Ukiyo-e v2 Night Orbit (`074`)** |
| ![Ukiyo-e v2 Day Orbit](docs/results/pandaset-style-distill-lora-v2-512/orbit_047_ukiyoe_distill_v2.gif) | ![Ukiyo-e v2 Night Orbit](docs/results/pandaset-style-distill-lora-v2-512/orbit_074_ukiyoe_distill_v2.gif) |

### 3. Strictly Frozen Out-of-Sample Evaluation on All 8 Reserved Test Streets (`544` Unseen Frames)

Every unseen test clip (`001, 005, 008, 020, 035, 051, 055, 065`) is streamed directly from raw `1920×1080` PandaSet JPEGs into ephemeral RAM and evaluated verbatim with zero retraining or cherry-picking. Highlight animations were selected programmatically by min/max front-camera Rec.709 luminance (`051` brightest day, `065` darkest night).

![All 8 unseen test scenes across Front Cam, Raw Splat, Reality v4, Comic v2, and Ukiyo-e v2](docs/results/pandaset-reserved-test-8scenes-frozen/test_8scenes_overview_frame55.png)

<details>
<summary><strong>All 8 unseen ±25° orbits &amp; brightest/darkest test scene animations (`051` day / `065` night)</strong></summary>

![All 8 unseen test scenes across minus 25, minus 12, 0, plus 12, and plus 25 degrees](docs/results/pandaset-reserved-test-8scenes-frozen/test_8scenes_orbits_5yaw.png)

| Brightest Test `051` · Reality v4 Orbit | Brightest Test `051` · Comic v2 Orbit |
| :---: | :---: |
| ![Scene 051 Reality v4 Orbit](docs/results/pandaset-reserved-test-8scenes-frozen/orbit_051_reality_v4_test.gif) | ![Scene 051 Comic v2 Orbit](docs/results/pandaset-reserved-test-8scenes-frozen/orbit_051_comic_v2_test.gif) |
| **Darkest Night Test `065` · Reality v4 Orbit** | **Darkest Night Test `065` · Ukiyo-e v2 Orbit** |
| ![Scene 065 Reality v4 Orbit](docs/results/pandaset-reserved-test-8scenes-frozen/orbit_065_reality_v4_test.gif) | ![Scene 065 Ukiyo-e v2 Orbit](docs/results/pandaset-reserved-test-8scenes-frozen/orbit_065_ukiyoe_v2_test.gif) |

</details>

---

## Architecture

```mermaid
flowchart LR
  subgraph OFFLINE["OFFLINE TEACHER (10 train / 2 val scenes only)"]
    T1["6 Cameras + LiDAR"] --> T2["OmniRe Dynamic 3DGS + Difix"]
    T2 --> T3["Paired Pose-B Targets + Depth/Canny Style Teachers"]
  end
  subgraph ONLINE["ONLINE INFERENCE (camera-only · no LiDAR · no per-scene 3DGS)"]
    C1["6 Synchronized Cameras<br/>1920x1080 JPEG or 256x160 proxy"] --> C2["Depth Anything V2 Metric Small<br/>Vectorized overlap scale align"]
    C2 --> C3["FastOrbitFrontend / NativeOrbitFrontend<br/>Causal 9-ts road splat + pinhole fill"]
    C3 --> C4["Fused Difix + TAESD + ConvLinear LoRA<br/>1 UNet step + style CLIP prompt"]
    C1 -- "Front ref" --> C4
    C4 --> C5["Grounded 3D Ego Overlay"]
  end
  T3 -. "Trains shared adapters" .-> C4
```

Key implementation modules: [`native_ingest.py`](src/unrealityview/demo/native_ingest.py), [`depth_benchmark.py`](src/unrealityview/demo/depth_benchmark.py), [`project.py`](src/unrealityview/explicit3d/project.py), [`difix_refiner.py`](src/unrealityview/pipeline2/difix_refiner.py), [`painter_lora.py`](src/unrealityview/pipeline2/painter_lora.py), [`distill_losses.py`](src/unrealityview/pipeline2/distill_losses.py), [`ego_car.py`](src/unrealityview/demo/ego_car.py), and [`app/server.py`](app/server.py).

---

## Measured Results

### 1. Out-of-Sample Reserved Test Summary (`8` Unseen Scenes · `544` Frames · Permanently Locked)

*Teacher-free real-camera / Reality-relative diagnostics (no offline 3DGS teacher is fitted on test scenes). Exact protocol: [`RESERVED_TEST_EVAL_PROTOCOL.md`](docs/RESERVED_TEST_EVAL_PROTOCOL.md).*

| Scene | Mean Luma | Observed Ratio | Hole Ratio | Graph Conn. | Obs. PSNR ↑ | Obs. L1 ↓ | Reality `frame_delta` ↓ | Comic v2 `frame_delta` ↓ | Ukiyo-e v2 `frame_delta` ↓ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `001` | 0.378 | 0.785 | 0.107 | 1.000 | 20.18 dB | 0.0631 | 0.0386 | 0.0810 | 0.0579 |
| `005` | 0.374 | 0.765 | 0.134 | 1.000 | 19.11 dB | 0.0728 | 0.0339 | 0.0826 | 0.0516 |
| `008` | 0.351 | 0.786 | 0.116 | 0.985 | 18.94 dB | 0.0745 | 0.0438 | 0.1005 | 0.0756 |
| `020` | 0.390 | 0.753 | 0.146 | 0.941 | 17.86 dB | 0.0832 | 0.0397 | 0.0798 | 0.0565 |
| `035` | 0.332 | 0.752 | 0.149 | 0.985 | 20.99 dB | 0.0611 | 0.0351 | 0.0880 | 0.0527 |
| `051` *(brightest day)* | 0.411 | 0.794 | 0.098 | 1.000 | 19.47 dB | 0.0648 | 0.0354 | 0.0882 | 0.0548 |
| `055` | 0.402 | 0.819 | 0.084 | 1.000 | 20.36 dB | 0.0605 | 0.0368 | 0.0890 | 0.0560 |
| `065` *(darkest night)* | 0.218 | 0.730 | 0.176 | 0.985 | 21.63 dB | 0.0520 | 0.0193 | 0.0497 | 0.0376 |
| **Macro Avg (8)** | **0.357** | **0.773** | **0.126** | **0.987** | **19.82 dB** | **0.0665** | **0.0353** | **0.0824** | **0.0553** |

### 2. Validation Quality & Style Distillation (`047` Day / `074` Night · `136` Frames)

| Track / Variant | Teacher PSNR ↑ | VGG vs Target ↓ | Hole L1 ↓ / Delta L1 | Notes |
| --- | ---: | ---: | ---: | --- |
| Raw rough projection | 19.04 dB | 1.269 | `0.1913` hole L1 | Explicit camera splat before refinement |
| PixArt-LCM v2 / Hybrid P2.5 | 22.54 dB | 1.163 | `0.0412` hole L1 | Residual PixArt-LCM refiner baseline |
| Difix + TAESD LoRA | **22.61 dB** | **1.121** | **`0.0380`** hole L1 | Highest PSNR/VGG Reality baseline |
| Difix + TAESD Sharp *(step 700, active)* | 22.00 dB | 1.128 | `0.0403` hole L1 | Selected visually for crisp road/vehicle edges |
| Native 1080p JPEG `392` / `336` (`047`, `074`) | `19.94 / 23.89` dB | `1.176 / 1.123` | `0.0842 / 0.0390` | Beats `256×160` proxy (`19.80 / 23.54 dB`) on lights/signs |
| Comic / Ukiyo-e Distill v1 *(1-step linear)* | `15.18 / 18.04` dB *(vs 4-step)* | `0.937 / 0.969` *(vs Reality)* | `0.0266 / 0.0242` delta | Temporally smooth, milder contrast than 4-step CN teacher |
| Comic / Ukiyo-e Distill v2 *(1-step Conv+Linear)* | `14.27 / 17.74` dB *(vs 4-step)* | `1.206 / 1.226` *(vs Reality)* | `0.0659 / 0.0484` delta | Crisp ink outlines & woodblock palette; avoids CN road stripes |

### 3. Measured Latency Breakdown (Colab NVIDIA L4 · `512×320` Output)

| Path | Median | Throughput | Scope / Breakdown |
| --- | ---: | ---: | --- |
| 1-step compiled Reality / Comic v2 / Ukiyo-e v2 | **36.3 / 36.1 / 36.2 ms** | **27.6–27.7 FPS** | Encode + fused UNet + TAESD decode (`11.6×` vs `418.5 ms` 4-step CN teacher) |
| `FastOrbitFrontend` (`392` eager, proxy) | **158.9–159.9 ms** | **6.25–6.29 FPS** | Bit-exact (`120.00 dB` parity vs `185.3–187.8 ms` baseline); scale align `5.9×` faster |
| `FastOrbitFrontend` (`336` compiled, proxy) | **85.4–85.6 ms** | **11.7 FPS** | Synchronized loop (`49.5 ms` frontend + refiner); accepts 1-pixel splat shifts |
| Full Native `1080p` JPEG (`336` compiled, 8-scene avg) | **154.2 ms** | **6.49 FPS** | JPEG CPU decode `58.6` + depth `34.3` + align `3.4` + splat `8.0` + ref `4.5` + refine `33.6` + car `1.1 ms` |
| Full Native `1080p` JPEG (`392` eager, 8-scene avg) | **224.5 ms** | **4.45 FPS** | Synchronized end-to-end quality baseline across all 8 unseen test streets |

---

## Quickstart & Interactive Cockpit

Requires **Python 3.11** and [uv](https://docs.astral.sh/uv/). All runtime checkpoints and scene caches stay untracked under `.private/`.

```bash
uv sync --locked --extra dev --extra realdata
uv run --no-sync pytest -q
node --check app/static/app.js
```

Launch the local interactive cockpit (`http://127.0.0.1:8088`):

```bash
uv run --no-sync python -m app.server \
  --flying-cache .private/hybrid_p25_cache_links \
  --flying-adapter .private/difix_sharp/best_val_ema.safetensors \
  --flying-style-dir .private/flying_style_adapters
```

- **Flying-View Orbit Engine (`512×320`):** Live `FastOrbitFrontend` + `DifixRefiner` + single-pass `Reality / Comic / Ukiyo-e` style blending, interactive `-25°..+25°` **Orbit Yaw** slider, **3D Ego-Car Overlay** toggle, stage telemetry (`frontend_ms`, `refiner_ms`, `overlay_ms`, `lora_merge_ms`), and automatic CPU fallback to cached teacher/rough views.
- **Phase-1 MeanFlow Cockpit:** Preserved on `/api/episodes` and `/api/render` for six-camera MeanFlow playback (`UNREALITYVIEW_*` env vars / CLI flags).

---

## Limitations

- **Unseen grazing geometry:** Close passing vehicles stretch under `±25°` yaw (e.g., `020` sunlight reflection at `17.86 dB` observed PSNR, `051` flank car) because single-frame monocular depth lacks occluded side surfaces.
- **Large nighttime silhouettes:** In `065` (`HoleRatio = 0.176`), the occlusion void behind the center SUV leaves a dark vertical smear in Reality and styled passes.
- **Calibration inputs:** Recorded camera extrinsics/intrinsics and ego poses are provided inputs; online pose estimation is out of scope.
- **Compiled rounding:** On crisp high-contrast `style_distill_v2` ink edges, 2–3/8 compiled-vs-eager probe checks sat just below `40 dB` (`36.12–39.98 dB`, `L1 <= 0.0076`).
- **Temporal flicker vs. stylization:** `style_distill_v2` trades higher `frame_delta` (`0.055–0.082`) for sharp cel outlines compared to `v1` (`0.024–0.027`) or Reality (`0.035`).

---

## Milestone Reports

<details>
<summary><strong>Kept milestone evidence directories (15 tracked reports)</strong></summary>

| Track | Report | Key Outcome |
| --- | --- | --- |
| **Reserved Out-of-Sample Test** | [`pandaset-reserved-test-8scenes-frozen`](docs/results/pandaset-reserved-test-8scenes-frozen/ANALYSIS.md) | All 8 unseen scenes (`544` frames) frozen eval; `154.2 ms` (`6.49 FPS`) 1080p compiled loop; split now locked |
| **Style Distillation v2** | [`pandaset-style-distill-lora-v2-512`](docs/results/pandaset-style-distill-lora-v2-512/ANALYSIS.md) | `ConvLinearPainterLoRA` + dual-view + `4×8` tile/Sobel; crisp ink/woodblock at `36.1–36.2 ms` |
| **Native 1080p Ingest** | [`pandaset-native-camera-ingest-512`](docs/results/pandaset-native-camera-ingest-512/ANALYSIS.md) | `39–59 ms` parallel JPEG decode; improves signal lights & taillights over `256×160` proxy |
| **Style Distillation v1** | [`pandaset-style-distill-lora-512`](docs/results/pandaset-style-distill-lora-512/ANALYSIS.md) | First 1-step distilled LoRAs (`36.5–36.8 ms` compiled); smooth (`0.024` delta), mild contrast |
| **Depth Frontend v2** | [`pandaset-depth-frontend-accel-v2`](docs/results/pandaset-depth-frontend-accel-v2/ANALYSIS.md) | `120.00 dB` exact eager parity (`159 ms` loop); `85.4 ms` (`11.7 FPS`) compiled `336` diagnostic |
| **Painter LoRA v2 / v1** | [`painter-lora-v2`](docs/results/pandaset-painter-lora-v2-512-vast-retry1/README.md) · [`v1`](docs/results/pandaset-painter-lora-512/README.md) | Heavy brushwork (`v1` distorted vehicles; `v2` global Gram suffered spatial blobs) |
| **Compiled Reality v4** | [`pandaset-reality-v4-compiled`](docs/results/pandaset-reality-v4-compiled/ANALYSIS.md) | `61.18 → 36.63 ms` compiled (`27.3 FPS` component throughput), passed `>= 40 dB` RGB gate |
| **Wild ControlNet Teacher** | [`pandaset-controlnet-unreality-512-retry1`](docs/results/pandaset-controlnet-unreality-512-retry1/README.md) | 4-step Depth+Canny LCM teacher (`203–259 ms` RTX 3090); offline teacher for `v1/v2` distillation |
| **Orbit Geometry & Filter** | [`pandaset-orbit-geometry-diag-512`](docs/results/pandaset-orbit-geometry-diag-512/README.md) | `0.12` log-depth filter reduces grazing adjacent-car smearing |
| **v3 Showcase** | [`pandaset-unrealityview-demo-512-v3`](docs/results/pandaset-unrealityview-demo-512-v3/README.md) | Grounded OpenCV 3D ego overlay + causal road-history fill |
| **Difix + TAESD Sharp / Base** | [`sharp`](docs/results/pandaset-difix-taesd-sharp-512/README.md) · [`flying`](docs/results/pandaset-difix-taesd-flying-512/vast-resume300/README.md) | Step-700 sharp checkpoint (`22.00 dB`) selected visually over `22.61 dB` base |
| **Hybrid PixArt-LCM Refiners** | [`v2`](docs/results/pandaset-hybrid-p25-flying-512-v2/README.md) · [`v1`](docs/results/pandaset-hybrid-p25-flying-512/README.md) | Prior PixArt-LCM residual refiners (`22.54 / 22.29 dB`) |
| **Offline 12-Scene Export** | [`pandaset-flying-teacher-12scenes`](docs/results/pandaset-flying-teacher-12scenes/README.md) | Dynamic OmniRe 3DGS + Difix targets (`10 train / 2 val`) |

</details>

---

## Attribution & Licenses

Repository code is [MIT-licensed](LICENSE); upstream dataset and model licenses apply separately:
[PandaSet](https://github.com/scaleapi/pandaset-devkit) ([CC BY 4.0 mirror](https://huggingface.co/datasets/georghess/pandaset)), [OmniRe / DriveStudio](https://github.com/ziyc/drivestudio), [NVIDIA Difix / Difix3D+](https://huggingface.co/nvidia/difix_ref) *(research / non-commercial)*, [Depth Anything V2 Metric VKITTI Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) *(Apache-2.0)*, [TAESD](https://huggingface.co/madebyollin/taesd) *(MIT)*, [SD-Turbo](https://huggingface.co/stabilityai/sd-turbo), and [PixArt-LCM](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS).
