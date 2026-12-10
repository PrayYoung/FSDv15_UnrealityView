# UnrealityView

**Latency-first chase views, inspired by FSD. 3DGS teaches offline; cameras drive inference.**

UnrealityView is an **FSD-inspired, latency-first research prototype** for camera-only elevated chase-camera rendering (**Reality View**), zero-shot **±25° orbit**, and optional stylized worlds on real San Francisco driving logs from **PandaSet**. We put expensive scene reconstruction in offline teacher generation; online inference uses camera-depth reprojection and a shared one-step refiner, with **zero LiDAR and no scene-specific Gaussian model**. Real-time end-to-end operation remains a goal, rather than a demonstrated system capability.

> **Research prototype, not a driving perception or control system.** Validation scenes **047 / 074** have been used for checkpoint selection. The **eight reserved PandaSet test scenes remain untouched**.

[Showcase](#showcase) · [Latency-first design](#latency-first-design) · [Architecture](#architecture) · [Results](#results) · [Limitations](#limitations-and-next-steps) · [Setup](#setup-and-tests) · [Experiment index](#experiment-index)

## Showcase

### Six real input cameras → one rendered Reality View

![Synchronized six-camera input beside the rendered elevated Reality View](docs/showcase/input-vs-reality-047/input-vs-reality-047.gif)

**Left:** six native PandaSet camera images, resized for display. **Right:** the matching v3 Reality render, with one neutral white ego-car overlay. Both sides follow the same **68 source frames at 10 FPS**—a 6.8-second daytime clip from scene 047. The elevated view is generated, not an observed ground-truth camera.

[Watch / download the higher-quality MP4](docs/showcase/input-vs-reality-047/input-vs-reality-047.mp4) · [Full-size still](docs/showcase/input-vs-reality-047/poster.png) · [Source and synchronization details](docs/showcase/input-vs-reality-047/README.md)

The output uses our trained **Difix + TAESD Reality LoRA** and a **procedural white 3D ego car**. This comparison reuses verified v3 outputs; it adds no training or model-inference run.

<details>
<summary><strong>Camera-only ±25° orbit · Reality View</strong></summary>

The camera changes its viewpoint through calibrated depth reprojection, with no orbit-specific training. The nearby silver car still stretches: an operating orbit pipeline does not establish accurate unseen geometry.

![Same-frame Reality orbit at minus 25, minus 12, zero, plus 12 and plus 25 degrees](docs/results/pandaset-unrealityview-demo-512-v3/orbit_047_angles.png)

![Reality orbit on scene 047](docs/results/pandaset-unrealityview-demo-512-v3/unreality_047_orbit_reality.gif)

[Five-angle HTML viewer](docs/results/pandaset-unrealityview-demo-512-v3/orbit.html): download it with its sibling `orbit_frames/` directory to open locally. GitHub displays the HTML source. It selects five discrete renders, not a continuous interactive reconstruction.

</details>

<details>
<summary><strong>Optional stylized-world research examples</strong></summary>

Comic, Cyberpunk and Rocket-Alien currently add a frozen one-step SD-Turbo pass. These retained experiments include the earlier colored-car skins; they are separate from the neutral Reality comparison above.

- Daytime: [four-theme still](docs/results/pandaset-unrealityview-demo-512-v3/hero_047_day_4styles.png) · [GIF](docs/results/pandaset-unrealityview-demo-512-v3/unreality_047_day_4styles.gif).
- Nighttime: [four-theme still](docs/results/pandaset-unrealityview-demo-512-v3/hero_074_night_4styles.png) · [GIF](docs/results/pandaset-unrealityview-demo-512-v3/unreality_074_night_4styles.gif).
- [Cyberpunk orbit GIF](docs/results/pandaset-unrealityview-demo-512-v3/unreality_047_orbit_cyberpunk.gif).

</details>

[Full v3 report](docs/results/pandaset-unrealityview-demo-512-v3/README.md) · [Visual findings and benchmark interpretation](docs/results/pandaset-unrealityview-demo-512-v3/ANALYSIS.md)

## Latency-first design

The inspiration is FSD's camera-centric, vehicle-centered experience: update the view as driving observations arrive, with latency treated as a design constraint. [Tesla's public AI overview](https://www.tesla.com/AI) provides context for that inspiration. UnrealityView is independently designed, has no Tesla affiliation, and makes no claim to reproduce FSD's proprietary architecture or driving capabilities.

Our research question is whether **slow offline 3D reconstruction can teach a shared camera-conditioned renderer that is practical to run on incoming observations**. We train the Reality adapter across scenes; the online path needs camera images, calibration/poses and shared pretrained/adapted weights. It does not fit, load or update a scene-specific Gaussian reconstruction before producing a view. Quality on independently held-out new scenes remains unverified.

| Design choice | How it controls online work | Current evidence / boundary |
| --- | --- | --- |
| **Keep 3DGS in the teacher pipeline** | Scene fitting and LiDAR-assisted supervision happen offline | The v3 camera-only runtime loads no Gaussian scene checkpoint; it still requires recorded calibration/poses |
| **One-step refinement with TAESD** | One denoising step and a compact codec, with LoRA weights fused before rendering | Refiner + codec: 68.0 ms on the v3 host; this excludes the explicit frontend and reference preparation |
| **Bounded causal history** | Reuse past depth in a nine-timestamp buffer; infer one new six-camera depth batch per tick | Complete proxy-based orbit frontend: 102.8 ms median wall time on v3 |
| **Cache the ego overlay** | A fixed chase pose reuses a rendered RGBA sprite; moving viewpoints use fresh rasterization | 0.78 ms cached / 8.73 ms fresh CPU median on v3 |
| **Make fantasy styling optional** | Reality avoids the additional SD-Turbo pass | Styling adds work; combined GPU path measured 125.5 ms on v3, versus 68.0 ms for Reality alone |

Latency is a priority, with numerical and visual quality gates retained. We rejected a compilation/layout candidate when those changes exceeded the latent parity threshold; optimized FPS is not reported for a numerically rejected path. The GIF's **10 FPS is playback cadence**, not measured sensor-to-display throughput. Native image ingest, pose estimation, reference preparation and full streaming latency still need an end-to-end benchmark.

### How this differs from related reconstruction projects

The distinction is **what must exist at runtime** and **where scene-specific optimization happens**, rather than the mere presence of 3DGS somewhere in the project.

| Project / approach | Representation and workflow | Relationship to UnrealityView |
| --- | --- | --- |
| [OmniRe / DriveStudio](https://ziyc.github.io/omnire/) | Reconstructs driving logs into dynamic Gaussian scene graphs, then renders/simulates the reconstructed scene | Our offline scene-reconstruction teacher; its scene-specific Gaussians are absent from our online path |
| [Street Gaussians](https://arxiv.org/abs/2401.01339) | Optimizes foreground-vehicle and background Gaussian representations for scene rendering/editing | A reconstruction-oriented comparison; we instead test camera-depth reprojection with a shared image refiner at runtime |
| [Difix3D+](https://research.nvidia.com/labs/toronto-ai/difix3d/) | Enhances renders from a 3D representation with single-step diffusion, both during reconstruction and online | A direct building block: we adapt Difix for camera-only projected inputs and a compact TAESD runtime, rather than claiming a new diffusion backbone |
| **UnrealityView online path** | Predict depth → project current/past camera observations → shared one-step refinement → optional style / ego overlay | Targets responsive incoming-camera visualization without a fitted Gaussian scene at inference; geometric accuracy and generalization remain open |

**3DGS itself is not inherently slow.** [OmniRe](https://ziyc.github.io/omnire/) reports real-time simulation after reconstruction, and [Street Gaussians](https://arxiv.org/abs/2401.01339) reports high rendering throughput after fitting. Gaussian representations also support feed-forward prediction, as demonstrated by [pixelSplat](https://arxiv.org/abs/2312.12337), so not every Gaussian method requires fitting each new scene. These are workflow comparisons, not matched hardware/quality speed rankings; we have not established that UnrealityView is faster or more accurate than those projects.

## Architecture

**Slow offline supervision → camera-only online rendering.** The offline teacher can see LiDAR and future frames. The online path cannot.

```mermaid
flowchart TB
  subgraph OFFLINE["OFFLINE · teacher generation and adapter training"]
    O1["Six recorded cameras + LiDAR<br/>Whole reconstruction clip, including future frames"]
    O2["DriveStudio / OmniRe<br/>Dynamic 3D Gaussian Splatting"]
    O3["Virtual Pose B<br/>5.5 m back · 3.0 m up · 17° down · 75° FOV"]
    O4["Reference-guided Difix3D+ cleanup<br/>640 × 384 generated targets"]
    O5["12 paired scene caches<br/>10 train / 2 validation"]
    O1 --> O2 --> O3 --> O4 --> O5
  end
  subgraph ONLINE["ONLINE · camera-only inference · no future cameras or LiDAR"]
    I1["Six current / past cameras"]
    I2["Depth Anything V2 Metric Small · FP16<br/>Overlap scale alignment"]
    I3["Calibrated projection<br/>Causal road / distant-background hole fill<br/>One-pass pinhole closing"]
    I4["Fused Difix + TAESD LoRA<br/>512 × 320 · one step"]
    I5["Optional SD-Turbo theme pass<br/>One step · frozen model"]
    I6["Grounded OpenCV ego-car overlay<br/>Cached RGBA or fresh dynamic render"]
    I1 --> I2 --> I3 --> I4
    I1 -- "Front-camera reference" --> I4
    I4 -- "Reality" --> I6
    I4 --> I5 --> I6
  end
  O5 -. "Offline supervision trains Reality adapter" .-> I4
```

### Where the flying views come from

PandaSet has no observed camera at our elevated Pose B. We generate supervision by fitting a **dynamic 3DGS scene** to each recorded clip using six cameras, LiDAR initialization, and whole-clip information. A virtual camera renders **frames 12–79** at Pose B; off-the-shelf reference-guided Difix cleans those renders at **640 × 384**, using the native front camera as its reference.

The [verified export](docs/results/pandaset-flying-teacher-12scenes/README.md) contains **12 scenes: 680 training frames and 136 validation frames**. Targets and camera-only rough inputs are aligned and cached at 512 × 320. The export report records approximately **$4.8589** in rental estimates, not provider invoices. These are generated targets with residual distortion—not real drone photographs or independent novel-view ground truth.

The online orbit instead estimates depth from the available cameras and reprojects points into each new camera pose. In v3, current-frame points are unchanged; historical points fill holes only when they lie below **ego z = −1.15 m** or beyond **18 m horizontal range**. This preserves causal road/distant-background filling while rejecting many nearby elevated historical points. It is a spatial heuristic, not moving-object segmentation.

The published orbit uses **TAESD-decoded 256 × 160 camera-latent proxies**, with depth input size 392. It does not benchmark a full native-camera ingest path. Calibration and recorded camera/ego poses are inputs; online pose estimation is outside the measured scope. The car's assumed ground is −1.60 m in a front-camera-center FLU reference; this is not measured vehicle/IMU calibration.

| Component | Role | Trained here or off-the-shelf? | Verified latency / scope |
| --- | --- | --- | --- |
| DriveStudio / OmniRe | Offline dynamic scene reconstruction | Scene-specific 3DGS fits | Offline; outside online timing |
| NVIDIA Difix3D+ teacher | Polish generated elevated targets | Frozen pretrained model | Offline; outside online timing |
| Depth Anything V2 Metric **VKITTI Small** | Camera depth for explicit projection | Frozen pretrained model | Not isolated in v3; complete orbit front end ≈102.8 ms wall time |
| Geometry, alignment and causal fill | Build the requested camera view | Deterministic code | Included in the front-end measurement |
| Difix UNet LoRA + mask adapter | Refine the rough flying view | **Trained here**; base frozen during training | With frozen TAESD: 68.0 ms on v3 host |
| TAESD | Latent encoding / decoding | Frozen pretrained model | Included in refiner/style timings |
| SD-Turbo | Comic / Cyberpunk / Rocket-Alien | Frozen pretrained model; zero-shot themes | Style pass + decode: 62.7 ms on v3 host |
| OpenCV ego renderer | Procedural fastback, shadow and lights | Deterministic code; no learned car asset | 0.78 ms cached / 8.73 ms fresh on v3 CPU |

Implementation: [orbit frontend](src/unrealityview/demo/orbit.py), [refiner](src/unrealityview/pipeline2/difix_refiner.py), [stylizer](src/unrealityview/demo/stylizer.py), [ego renderer](src/unrealityview/demo/ego_car.py). Frozen data/model pins and execution rules are in the [showcase protocol](docs/UNREALITYVIEW_DEMO_PROTOCOL.md).

## Results

### Flying-view refiner progression

**Teacher-relative, 136 validation frames across 047 day / 074 night.** Entries are scene-macro averages of the recorded metrics, with 68 frames per scene; active content excludes letterbox rows outside 6:313. This is a chronological progression, not a claim that every new recipe improves every score.

| Method | Result commit | PSNR ↑ dB | VGG ↓ | Hole L1 ↓, M=0 |
| --- | --- | ---: | ---: | ---: |
| Raw rough projection | — | 19.0439 | 1.269454 | 0.191288 |
| [PixArt-LCM v1 / Hybrid P2.5](docs/results/pandaset-hybrid-p25-flying-512/README.md) | `0c2dfb5` | 22.2880 | 1.211859 | 0.046700 |
| [PixArt-LCM v2 / Hybrid P2.5](docs/results/pandaset-hybrid-p25-flying-512-v2/README.md) | `ff9562c` | 22.5382 | 1.162834 | 0.041230 |
| [Difix + TAESD LoRA](docs/results/pandaset-difix-taesd-flying-512/vast-resume300/README.md) | `9f09d2c` | **22.6059** | **1.121141** | **0.037953** |
| [Difix + TAESD Sharp · selected for v3](docs/results/pandaset-difix-taesd-sharp-512/README.md) | `77b3a6a` | 22.0037 | 1.128054 | 0.040253 |
| Teacher → TAESD → RGB · reference only | — | 26.9524 | 0.642306 | 0.025441 |

The **TAESD codec reference encodes the teacher target itself**, so it is a reconstruction diagnostic, not an input-equivalent competing prediction. `M=0` refers to holes in the recorded input coverage mask; pinhole-filled `M=1` and truly observed coverage are distinguished in the detailed reports.

The sharp checkpoint was selected by **explicit user visual review**, despite a **0.60 dB lower PSNR** and approximately **0.62% worse VGG** than the earlier Difix adapter. This records a visual-selection versus distortion-metric tradeoff, not a proven overall quality win. Inspect its [day comparison](docs/results/pandaset-difix-taesd-sharp-512/val_047_comparison.png), [night comparison](docs/results/pandaset-difix-taesd-sharp-512/val_074_comparison.png), and [analysis](docs/results/pandaset-difix-taesd-sharp-512/ANALYSIS.md).

Sources: [matched earlier methods](docs/results/pandaset-difix-taesd-flying-512/vast-resume300/evaluation.json) and [sharp / codec evaluation](docs/results/pandaset-difix-taesd-sharp-512/evaluation.json). Historical **native-front** PixArt experiments in the index below use a different task and are not mixed into this flying-view table.

### Measured component speed

**RTX 3090 · BF16 · batch 1** for GPU measurements. v2 and v3 ran on different hosts. GPU values use warmed CUDA events; frontend and overlay values are separately measured wall times. None is an end-to-end FPS claim.

| Measured path | v2 host median | v3 host median | Scope |
| --- | ---: | ---: | --- |
| Difix + TAESD, eager | 44.9 ms / 22.3 FPS | 68.0 ms / 14.7 FPS | Encode + refiner + decode |
| SD-Turbo style pass | 30.9 ms | 62.7 ms | Style UNet + decode |
| Combined refiner + style | 71.2 ms | 125.5 ms | GPU component path only |
| Explicit orbit front end | 82.3 ms | 102.8 ms | Decoded camera proxies + depth/alignment/history/projection/fill |
| Ego overlay, operational CPU median | 629.25 ms | 0.86 ms | v2 slow rasterizer; v3 mixed cache hits/misses |
| Ego overlay, warm cached RGBA | Not isolated | 0.78 ms | Lookup + alpha blend; no fresh rasterization |
| Ego overlay, fresh dynamic raster | Not isolated | 8.73 ms | OpenCV projection, painter sorting, draw + blend |

The earlier scene-040 input-392 diagnostic measured **72.28 ms GPU-resident processing** (13.84 FPS), for its own two-timestamp depth/reprojection configuration, without Difix refinement. It is a [separate historical benchmark](docs/results/pandaset-explicit3d-040-2ts-fast/README.md), not a current v3 depth-only timing and not added to claim end-to-end speed. The v3 CPU targets of <5 ms dynamic and <0.5 ms cached were missed.

**Compilation is not approved.** Triton 3.1.0 now runs, but `torch.compile(mode="reduce-overhead")` plus channels-last exceeded the unchanged **<0.01 maximum absolute BF16 latent-difference gate**: **0.3828125** for Difix including input encoding, and **0.078125** for styling. Compiled FPS is withheld. Layout, precision and compiler effects have not yet been isolated.

[Exact v2 timings](docs/results/pandaset-unrealityview-demo-512-v2/latency_benchmark.json) · [Exact v3 timings and p95 values](docs/results/pandaset-unrealityview-demo-512-v3/latency_benchmark.json)

### Post-v3 acceleration & stylization campaigns (Colab L4 & RTX 3090)

| Campaign | Host / GPU | Key measured finding |
| --- | --- | --- |
| [Reality v4 compiled](docs/results/pandaset-reality-v4-compiled/ANALYSIS.md) | Colab L4 | `torch.compile` + `channels_last` cut encode+refiner+decode from **61.18 ms → 36.63 ms** (`27.30 FPS` component throughput), passing the decoded-RGB gate (`>= 40 dB`, `<= 0.01 L1`); old `< 0.01` latent gate still fails |
| [Depth frontend v1](docs/results/pandaset-depth-frontend-accel-vast-retry1/ANALYSIS.md) | Vast RTX 3090 | Baseline synchronized loop **240.69–248.54 ms** (`4.02–4.15 FPS`); no accelerated variant approved due to compiler splat-shift PSNR drops and 90 s compile timeouts |
| [Sync-free depth frontend v2](docs/results/pandaset-depth-frontend-accel-v2/ANALYSIS.md) | Colab L4 | Vectorized `align_camera_scales_fast` (`14.35 → 2.43 ms`) & cached world `rasterize_batched_history` (`27.9 → 7.1 ms`); `fast_6cam_392_eager` passes **120.00 dB** parity on all 10 probes + 136 orbit frames (**185.3–187.8 ms → 158.9–159.9 ms** loop); `fast_6cam_336_compiled` diagnostic reaches **49.47 ms** frontend / **85.4–85.6 ms (`11.7 FPS`)** loop (fails strict pixel parity due to 1-pixel splat shifts) |
| [ControlNet-distilled style LoRAs v1](docs/results/pandaset-style-distill-lora-512/ANALYSIS.md) | Colab L4 | Distilled 4-step Depth+Canny ControlNet (`423.5 ms` teacher) into 1-step LoRAs (**36.76 ms** Comic / **36.48 ms** Ukiyo-e compiled, all compiled RGB gates passed), eliminating Painter v2's localized paint-blob collapse and cutting `frame_delta_l1` to **0.0242–0.0266**; stylized contrast remains softer than the 4-step teacher |
| [ControlNet-distilled style LoRAs v2](docs/results/pandaset-style-distill-lora-v2-512/ANALYSIS.md) | Colab L4 | `ConvLinearPainterLoRA` (`3×3` ResNet + linears), style CLIP prompts, dual-view `forward_both`, and `4×8` spatial-tile + Sobel losses deliver bold comic ink outlines & Ukiyo-e woodblock palettes at **36.07–36.21 ms** compiled (**27.6–27.7 FPS**, vs **418.47 ms** 4-step teacher) while avoiding ControlNet stripe artifacts; `frame_delta_l1` rises to **0.0484–0.0659** at `α=1.0`, and 2–3/8 compiled probes sit slightly under `40 dB` (`36.12–39.98 dB`, `L1 <= 0.0076`) |
| [Native 1080p JPEG ingest benchmark](docs/results/pandaset-native-camera-ingest-512/ANALYSIS.md) | Colab L4 | Ephemeral HTTP-Range RAM ingest of 6× `1920×1080` JPEGs decodes+resizes in **39.00–58.77 ms** CPU (vs **9.73–9.97 ms** GPU TAESD proxy) and speeds up `front_ref` encoding (**7.75–8.24 → 4.38–4.47 ms**); `native_jpeg_compiled_336` runs the synchronized loop in **153.49–154.94 ms (`6.45–6.51 FPS`)** with sharper traffic lights/taillights and higher teacher PSNR (**19.94–19.98** vs **19.80 dB** on `047`; **23.79–23.89** vs **23.54 dB** on `074`) |

<details>
<summary><strong>Style distillation comparison visual (Comic &amp; Ukiyo-e v2 vs 4-step teacher)</strong></summary>

![Four-panel v2 distilled styles on scene 047 with ego overlay](docs/results/pandaset-style-distill-lora-v2-512/hero_047_distill_v2_4panel_ego.png)

![Blend progression alpha 0, 0.4, 0.7, 1.0 on scene 047](docs/results/pandaset-style-distill-lora-v2-512/blend_047.png)

</details>

## Limitations and next steps

The [orbit/ControlNet protocol](docs/ORBIT_CONTROLNET_PROTOCOL.md) completed both inference-only diagnostics: [geometry/reference decomposition](docs/results/pandaset-orbit-geometry-diag-512/README.md) (confirming the `0.12` log-depth filter reduces grazing-angle car smearing) and [4-step Depth+Canny ControlNet wild themes](docs/results/pandaset-controlnet-unreality-512-retry1/README.md) (`202.5–258.8 ms` on RTX 3090, spatially uniform geometry preservation with per-frame temporal flicker).

The [Reality v4 and painter-LoRA protocol](docs/REALITY_V4_PAINTER_PROTOCOL.md) and [Brushwork v2 / Depth protocol](docs/BRUSHWORK_DEPTH_PROTOCOL.md) completed on Colab L4 and Vast RTX 3090: [Painter v1](docs/results/pandaset-painter-lora-512/ANALYSIS.md) (`~64.6 ms` vs `64.2 ms` Reality on L4) distorted vehicles and lights (`3×/6×` temporal delta), while [Painter v2](docs/results/pandaset-painter-lora-v2-512-vast-retry1/ANALYSIS.md) improved scalar metrics but suffered **spatial blob mode-collapse** due to global Gram/AdaIN statistics fighting local Reality anchors.

The [Next Campaigns protocol](docs/NEXT_CAMPAIGNS_PROTOCOL.md) completed all four follow-up campaigns on Colab L4:
- **Sync-free depth frontend v2** ([report](docs/results/pandaset-depth-frontend-accel-v2/ANALYSIS.md)): `fast_6cam_392_eager` preserves bit-exact parity (`120.00 dB`) and accelerates scale alignment (`5.9×`) and reprojection (`3.9×`), while `fast_6cam_336_compiled` demonstrates **11.7 FPS** (`85.4 ms`) synchronized loop throughput on L4 (requiring visual acceptance of 1-pixel splat differences rather than pixelwise PSNR parity).
- **Native 1080p JPEG camera ingest** ([report](docs/results/pandaset-native-camera-ingest-512/ANALYSIS.md)): true `1920×1080` PandaSet JPEG ingest via parallel `cv2.imdecode` removes TAESD proxy blur on small traffic signals/taillights and reaches **6.45–6.51 FPS** (`153.5–154.9 ms`) end-to-end with compiled `336` depth, at higher CPU decode cost (`39.0–58.8 ms`) than GPU proxy decode (`9.7–10.0 ms`).
- **ControlNet-distilled style LoRAs (v1 & v2)** ([v1](docs/results/pandaset-style-distill-lora-512/ANALYSIS.md) · [v2](docs/results/pandaset-style-distill-lora-v2-512/ANALYSIS.md)): v1 achieved tight temporal consistency (`0.024–0.027` frame delta) at **36.5–36.8 ms** compiled on L4 with mild contrast; v2 (`ConvLinearPainterLoRA`, style CLIP prompts, dual-view `forward_both`, `4×8` tile + Sobel losses) delivers strong cel-shaded Comic ink outlines and Ukiyo-e woodblock palettes at **36.07–36.21 ms** compiled (without the 4-step teacher's striped road artifacts), trading higher `frame_delta_l1` (`0.0484–0.0659`) and sub-`40 dB` compiled-vs-eager rounding on 2–3/8 crisp-edge probes (`36.12–39.98 dB`, `L1 <= 0.0076`).

- **Geometry:** adjacent-car grazing-angle depth distortion remains in scene 047. The history filter cannot repair live-frame depth, unseen surfaces or refiner hallucinations.
- **Style fidelity:** v2 distilled 1-step LoRAs resolve SD-Turbo hallucinated cars, Painter v2 blob collapse, and v1 low contrast at single-pass speed; further tightening `frame_delta_l1` at high style strength remains future work.
- **Ego presentation:** the procedural mesh uses an assumed pose and painter-sorted approximation, without verified physical scene occlusion.
- **Evaluation:** 047 / 074 were used for model selection. The eight reserved PandaSet test scenes remain untouched; independent unseen-scene evaluation is pending final pipeline freeze.
- **Runtime:** online pose estimation remains outside measured scope (recorded PandaSet camera calibration and ego poses are inputs).
- **Interactive cockpit:** `app/server.py` now integrates both **Flying-View Orbit (`512×320`)** (`FastOrbitFrontend` + `DifixRefiner` + single-pass distilled styles + `-25°..+25°` Orbit Yaw slider + 3D Ego-Car Overlay + CPU fallback to cached teacher/rough views) and the **Phase-1 MeanFlow** engine.

## Setup and tests

Use **Python 3.11** and [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked --extra dev --extra realdata
uv run --no-sync pytest -q
node --check app/static/app.js
```

The normal suite uses software fixtures; downloaded-pretrained tests are opt-in. Tests that inspect a separately installed global Vast runner skip explicitly when that optional installation is absent. No dataset or model weights are bundled in Git.

The GPU showcase uses an **isolated pinned runtime**, not the root development environment: Torch 2.5.1, Triton 3.1.0, setuptools 75.8.0, the pinned Difix implementation and private verified validation caches/adapter. See [demo setup](scripts/demo_setup.sh), [CUDA compiler preflight](scripts/demo_compile_preflight.py), [showcase entry point](scripts/unrealityview_demo_job.sh), and the [protocol](docs/UNREALITYVIEW_DEMO_PROTOCOL.md). The shell entry point expects staged private inputs; it is not a ready-to-run public checkpoint download.

### Interactive Cockpit (Flying-View Orbit + Phase-1 MeanFlow)

```bash
uv run --no-sync python -m app.server \
  --flying-cache .private/hybrid_p25_cache_links \
  --flying-adapter .private/difix_sharp/best_val_ema.safetensors \
  --flying-style-dir .private/flying_style_adapters
```

Open `http://127.0.0.1:8088`. The **Flying-View Orbit (`512×320`)** engine exposes the **Orbit Yaw (`-25°..+25°`)** slider, **3D Ego-Car Overlay** toggle, **Reality / Comic / Ukiyo-e** single-pass styles with strength blending, and live per-stage latency telemetry (`frontend_ms`, `refiner_ms`, `overlay_ms`, `lora_merge_ms`). On hosts without CUDA, it falls back cleanly to cached **3DGS+Difix teacher** or **Raw Camera Projection** views while preserving the **Phase-1 MeanFlow** routes (`/api/episodes`, `/api/render`).

<details>
<summary><strong>Phase-1 MeanFlow CLI flags &amp; legacy training scripts</strong></summary>

Server options include `--data`, `--checkpoint`, `--port`, `--lora-dir`, `--styles-data-dir`, `--flying-cache`, `--flying-adapter`, and `--flying-style-dir` (all bound to `127.0.0.1`); matching environment variables are `UNREALITYVIEW_*`. Configure local assets in `.private/` (outside Git).

Legacy entry points: [data preparation](prepare_real_data.py), [cached MeanFlow training](train_cached_meanflow.py), [evaluation](evaluate.py), [style-cache preparation](prepare_style_cache.py), [style LoRA training](train_style_lora.py), [style benchmarking](benchmark_styles.py), and [legacy style demo](render_style_demo.py). Their experimental metrics and adapters are distinct from the current SD-Turbo showcase.

Operational detail: [real data workflow](docs/REAL_DATA.md), [implementation](docs/IMPLEMENTATION.md), [upgrade audit](docs/UPGRADE_REVIEW.md), [MeanFlow v2](docs/MEANFLOW_V2.md), and [pipeline roadmap](docs/PIPELINE_ROADMAP.md). Keep large datasets, caches, weights and cloud profiles outside Git, preferably on remote durable storage.

</details>

## Experiment index

Each row links preserved evidence, including negative results and setup failures. Numerical completion is not a visual-quality approval.

| Track | Experiment / preserved report | Recorded outcome |
| --- | --- | --- |
| Style distillation | [ControlNet-distilled style LoRAs v2](docs/results/pandaset-style-distill-lora-v2-512/README.md) | 800 updates on L4 (`ConvLinearPainterLoRA` + style prompts + dual-view + `4×8` tile/Sobel losses); **36.07–36.21 ms** compiled, strong ink/woodblock stylization (`frame_delta_l1 0.048–0.066`), 2–3/8 compiled probes `< 40 dB` (`L1 <= 0.0076`) |
| Native ingest | [Native 1080p JPEG camera ingest](docs/results/pandaset-native-camera-ingest-512/README.md) | On L4: ephemeral HTTP-Range RAM decode (`39.0–58.8 ms` CPU); `native_jpeg_compiled_336` hits **153.5–154.9 ms** (`6.45–6.51 FPS`) with sharper signals & higher PSNR (`19.94–23.89 dB`) |
| Style distillation | [ControlNet-distilled style LoRAs v1](docs/results/pandaset-style-distill-lora-512/README.md) | 800 updates on L4; uniform spatially & smooth (`0.024–0.027` delta), `36.5–36.8 ms` compiled; milder contrast than 4-step teacher |
| Depth acceleration | [Sync-free depth frontend v2](docs/results/pandaset-depth-frontend-accel-v2/README.md) | On L4: `fast_6cam_392_eager` passes `120.0 dB` exact parity (`185.3→158.9 ms` loop); `fast_6cam_336_compiled` hits `85.4 ms` (`11.7 FPS`) diagnostic |
| Depth acceleration | [Depth frontend v1](docs/results/pandaset-depth-frontend-accel-vast-retry1/README.md) | On RTX 3090: `240.7–248.5 ms` loop; zero accelerated variants approved (compile timeouts & splat-shift PSNR drops) |
| Brushwork training | [Painter LoRA v2](docs/results/pandaset-painter-lora-v2-512-vast-retry1/README.md) | 800 updates on RTX 3090; scalar metrics improved, but visual review shows localized paint-blob mode collapse |
| Brushwork training | [Painter LoRA v1](docs/results/pandaset-painter-lora-512/README.md) | 1,200 updates on L4; `64.6 ms` single-pass eager, heavy texture alters cars/lights |
| Compiled Reality | [Reality v4 compiled](docs/results/pandaset-reality-v4-compiled/README.md) | On L4: `61.18→36.63 ms` encode+refine+decode passing `>= 40 dB` RGB gate; old `< 0.01` latent gate fails |
| Wild themes | [Depth-ControlNet / LCM](docs/results/pandaset-controlnet-unreality-512-retry1/README.md) | On RTX 3090: `202.5–258.8 ms` 4-step teacher; uniform geometry preservation with per-frame flicker |
| Geometry diagnostics | [Orbit geometry & reference](docs/results/pandaset-orbit-geometry-diag-512/README.md) | On RTX 3090: `0.12` log-depth filter reduces grazing-angle adjacent-car smearing |
| Current showcase | [v3 camera-only orbit + styles](docs/results/pandaset-unrealityview-demo-512-v3/README.md) | All media complete; CPU targets missed; compiled parity rejected |
| Current showcase | [v3 initial setup failure](docs/results/pandaset-unrealityview-demo-512-v3/attempts/initial-setup-failure/README.md) | Missing setuptools; later [Colab CUDA smoke test](docs/results/pandaset-unrealityview-demo-512-v3/triton_colab_smoke.json) passed |
| Current showcase | [v2](docs/results/pandaset-unrealityview-demo-512-v2/README.md) | All media complete; Triton unavailable for compilation |
| Current showcase | [Initial showcase](docs/results/pandaset-unrealityview-demo-512/README.md) | Theme media returned; orbit stopped at a missing import |
| Flying-view training | [Difix sharp recipe](docs/results/pandaset-difix-taesd-sharp-512/README.md) | 1,000 updates; visual override selected step 700; metrics regressed |
| Flying-view training | [Difix resumed on Vast](docs/results/pandaset-difix-taesd-flying-512/vast-resume300/README.md) | 1,500 total updates; full 136-frame evaluation; best step 600 |
| Flying-view training | [Difix Colab recovery](docs/results/pandaset-difix-taesd-flying-512/colab-partial-step300/README.md) | Verified step-300 recovery; incomplete remote run |
| Flying-view training | [Difix pipeline parity diagnosis](docs/results/pandaset-difix-taesd-flying-512/parity-debug/README.md) | Exact target-latent parity in the diagnostic |
| Flying-view training | [Initial Difix attempt](docs/results/pandaset-difix-taesd-flying-512/README.md) | Failed initial runtime/compatibility attempt; preserved |
| Flying-view training | [PixArt-LCM / Hybrid P2.5 v2](docs/results/pandaset-hybrid-p25-flying-512-v2/README.md) | 3,000-update polishing pilot, compared with frozen v1 |
| Flying-view training | [PixArt-LCM / Hybrid P2.5 v1](docs/results/pandaset-hybrid-p25-flying-512/README.md) | Completed 2,000-update residual-refiner pilot |
| Offline teachers | [12-scene paired export](docs/results/pandaset-flying-teacher-12scenes/README.md) | All 12 caches verified; user visual approval recorded |
| Geometry diagnostics | [Scene 040 two-timestamp FP16](docs/results/pandaset-explicit3d-040-2ts-fast/README.md) | Lower hole fraction; speed target not met |
| Geometry diagnostics | [Scene 040 explicit 3D proof](docs/results/pandaset-explicit3d-040-proof/README.md) | Camera-only / LiDAR-anchored comparisons; holes remain |
| Geometry diagnostics | [Scene 040 paired-pose refit](docs/results/chase-3dgs-040-v2-diagnostic/README.md) | Improved native-view score; pose-B cleanup candidate |
| Geometry diagnostics | [Scene 040 Difix replacement](docs/results/chase-3dgs-040-difix/README.md) | All 80 frames returned; distorted cars / floaters remain |
| Geometry diagnostics | [Scene 040 3DGS smoke](docs/results/chase-3dgs-040-smoke/README.md) | Reconstruction completed; novel-view visual review failed |
| Geometry diagnostics | [Scene 040 native build](docs/results/chase-3dgs-040-build-check/README.md) | CUDA build passed; output-path failure before reconstruction |

<details>
<summary><strong>Earlier native-front and Phase-1 experiments</strong></summary>

These tasks and validation protocols differ from the flying-view table above.

| Track | Experiment / preserved report | Recorded outcome |
| --- | --- | --- |
| Native-front PixArt | [Stateless v2](docs/results/pandaset-p2-pixart-stateless-v2-2000/README.md) | Improved matched reconstruction; weak detail / temporal consistency remain |
| Native-front PixArt | [Stateless v1](docs/results/pandaset-p2-pixart-stateless-2000/README.md) | Completed baseline; visible smoothing |
| Phase-1 MeanFlow | [Arm E](docs/results/pandaset-v3-arme-5000/README.md) | More conditioning sensitivity; no quality improvement |
| Phase-1 MeanFlow | [Blur diagnosis](docs/results/pandaset-v2-pilot-5000/diagnosis/README.md) | Saved checkpoint reproduced the frozen validation baseline |
| Phase-1 MeanFlow | [Corrected 5,000-step pilot](docs/results/pandaset-v2-pilot-5000/README.md) | Numerical gate passed; visual quality insufficient |
| Phase-1 MeanFlow | [Single-window overfit](docs/results/pandaset-v2-overfit/README.md) | Implementation/memorization check passed |
| Phase-1 MeanFlow | [10×16 UVE ablation](docs/results/pandaset-v2-ablation-uve10x16/README.md) | Stopped at input parity; no trained ablation result |
| Phase-1 MeanFlow | [Local UVE parity diagnosis](docs/results/pandaset-uve-parity-local/README.md) | Batching/precision did not explain the discrepancy |
| Phase-1 MeanFlow | [Initial 5,000-step pilot](docs/results/pandaset-pilot-5000/README.md) | Completed with a negative quality result |

</details>

Verified per-scene export strips: [040](docs/results/pandaset-flying-teacher-12scenes/scenes/040/inspection.png), [006](docs/results/pandaset-flying-teacher-12scenes/scenes/006/inspection.png), [067](docs/results/pandaset-flying-teacher-12scenes/scenes/067/inspection.png), [047](docs/results/pandaset-flying-teacher-12scenes/scenes/047/inspection.png), [034](docs/results/pandaset-flying-teacher-12scenes/scenes/034/inspection.png), [011](docs/results/pandaset-flying-teacher-12scenes/scenes/011/inspection.png), [084](docs/results/pandaset-flying-teacher-12scenes/scenes/084/inspection.png), [073](docs/results/pandaset-flying-teacher-12scenes/scenes/073/inspection.png), [027](docs/results/pandaset-flying-teacher-12scenes/scenes/027/inspection.png), [024](docs/results/pandaset-flying-teacher-12scenes/scenes/024/inspection.png), [099](docs/results/pandaset-flying-teacher-12scenes/scenes/099/inspection.png), [074](docs/results/pandaset-flying-teacher-12scenes/scenes/074/inspection.png).

## Attribution and licenses

This repository's code is [MIT-licensed](LICENSE). Dataset, model and upstream reconstruction terms apply separately; the code license does not grant rights to all pretrained components or generated derivatives.

| Source | Use and terms |
| --- | --- |
| [PandaSet · Hesai Technology / Scale AI](https://github.com/scaleapi/pandaset-devkit) | Real driving logs. The [download mirror](https://huggingface.co/datasets/georghess/pandaset) declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/); preserve attribution and check the original dataset terms. [Dataset paper](https://arxiv.org/abs/2112.12610). |
| [DriveStudio / OmniRe](https://github.com/ziyc/drivestudio) | Offline dynamic 3DGS implementation; its upstream license and dependencies apply. |
| [NVIDIA Difix / Difix3D+](https://huggingface.co/nvidia/difix_ref) | Teacher cleanup and pretrained Reality base. The model card restricts use to research/development and non-commercial purposes; NVIDIA and linked upstream terms apply. |
| [SD-Turbo · Stability AI](https://huggingface.co/stabilityai/sd-turbo) | Frozen theme model. See the [license pinned by this experiment](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md), including use, distribution and attribution conditions. **Powered by Stability AI.** |
| [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) | The pinned [Metric VKITTI Small model](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small) declares Apache-2.0; other model sizes have different terms. |
| [TAESD · madebyollin](https://huggingface.co/madebyollin/taesd) | Frozen compact latent codec; MIT model card. |
| [PixArt-LCM](https://huggingface.co/PixArt-alpha/PixArt-LCM-XL-2-1024-MS) | Pretrained backbone for earlier refiners; CreativeML Open RAIL++-M terms. |
| [DINOv2-S/14](https://huggingface.co/timm/vit_small_patch14_dinov2.lvd142m) | Frozen encoder in the legacy Phase-1 path; consult its model card and upstream terms. |

Model revisions and source hashes are pinned in [Difix contract](configs/difix_taesd_contract.json), [depth pins](configs/depth_metric_pins.json), [TAESD / PixArt pins](configs/pixart_stateless_pins.json), and [SD-Turbo pins](configs/sd_turbo_demo_pins.json).
