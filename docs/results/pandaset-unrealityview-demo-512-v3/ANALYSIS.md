# V3 retry: completed media, faster overlays, rejected compiled path

The retry completed all136 four-theme validation frames, both68-frame orbit GIFs, the five-angle contact sheet and HTML viewer. The canonical return was verified and published. The workload took approximately7.4minutes. Reported retry cost was $0.0703 and instance destruction was verified. No new paid job remains active under this run. No training updates, reserved-test access or native archive downloads occurred.

The original setup-failure cost was $0.0475, making the two v3 Vast attempts approximately$0.1178 in total. Its records are preserved under [initial-setup-failure](attempts/initial-setup-failure/ANALYSIS.md). The intervening [Colab smoke test](triton_colab_smoke.json) reproduced and fixed the missing-setuptools error. The retry passed setup and reached actual full-model compilation, so that dependency issue is resolved for the observed runtime.

## Overlay performance

| CPU path | Median ms | P95 ms | Target |
| --- | ---: | ---: | --- |
| Fresh dynamic painter rasterization + blend | 8.731 | 8.805 | <5ms: missed |
| Warm cached RGBA lookup + blend | 0.779 | 0.800 | <0.5ms: missed |
| Operational mix of cache hits/misses | 0.865 | 9.273 | Descriptive only |

This substantially reduces the previous approximately629ms CPU-overlay bottleneck, but neither remote target was achieved. Renderer changes and different host CPUs confound a precise algorithm-only speedup claim. Cached timings exclude rasterization by design; dynamic timings freshly project, sort and draw each sample. The painter approximation produces more faceted shading than the previous per-pixel-normal renderer and does not provide physical scene occlusion.

## Eager GPU timing

RTX3090, BF16, batch1, warmed CUDA events:

| Component | Median ms | P95 ms | Component FPS |
| --- | ---: | ---: | ---: |
| Difix + TAESD | 68.04 | 68.75 | 14.70 |
| Style pass + decode | 62.74 | 63.28 | 15.94 |
| Combined refiner + style | 125.50 | 125.75 | 7.97 |

The explicit orbit front end measured approximately102.82ms median wall time separately. These component measurements exclude prompt/reference preparation, native decoding, disk IO and some transfers; they do not establish end-to-end FPS. GPU/CPU performance differs from the v2 host, so a hardware-controlled regression claim would be unwarranted.

## Compilation result

Triton now imports and compiles. The full channels-last/compiled candidate failed the unchanged maximum-absolute latent-difference gate:

| Path | Max absolute latent difference | Required |
| --- | ---: | ---: |
| Difix with TAESD input encoding | 0.3828125 | <0.01 |
| Style pass | 0.078125 | <0.01 |

The compiled path was rejected and optimized FPS was not reported. This is no longer the missing-package error. Because layout and compilation were changed together, the result does not isolate whether layout, BF16 kernel numerics, compiler transformations or their combination caused the difference. A future diagnostic should separate layout-only and compile-only changes and inspect intermediate tensors before considering a precision change. Keep the existing threshold fixed.

## Visual review and limitations

Style calibration selected timestep240. The night hero retains recognizable traffic and lanes, with less dramatic fantasy separation than the high-noise first showcase, but light clusters and cars are still deformed. It does not demonstrate zero hallucinated vehicles or temporal stability. Static hero inspection cannot establish flicker-free video.

Side-by-side review of the same-frame v2/v3 five-angle orbit sheets does not show a convincing elimination of the adjacent silver car's stretched shape: substantial distortion remains. The spatial history filter is implemented and unit-tested, but preserves all current-frame points and deliberately keeps distant/road historical points. It cannot fix single-frame depth/reprojection errors, refiner artifacts or all moving objects. The visible result therefore does not establish the claimed complete de-ghosting. Isolating live-only projection versus filtered history, and rough projection versus refinement, would be a useful next diagnostic if authorized.

The car is grounded in the presentation viewport and inexpensive to composite, but remains an illustrative procedural asset. Ground height and ego position are assumptions in a front-camera-center proxy. Validation scenes047/074 have already been used for selection, and the orbit uses decoded-camera/depth proxies rather than independent flying-camera ground truth.

## Decision

Keep eager inference and the cached overlay as the validated execution path. Retain v3 as a completed showcase with unmet CPU targets, persistent geometric artifacts and a rejected compiled candidate. No further GPU attempt was submitted. Previous v1/v2 results and failed-attempt records remain unchanged.
