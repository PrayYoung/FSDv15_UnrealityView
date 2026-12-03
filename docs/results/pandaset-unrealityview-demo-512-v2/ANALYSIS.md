# V2 outcome and remaining limitations

The single authorized Vast attempt completed successfully: 136 four-theme validation frames, 68-frame Reality and Cyberpunk orbit GIFs, five fixed-angle contact renders, a discrete HTML viewer and eager inference timings. The worker ran for approximately 10.4 minutes. Reported rental cost was $0.0862 and destruction was verified. Approximately 80.7 MB of public critical artifacts were retained; previous result folders remain unchanged. No training updates, reserved-test access or native archive downloads occurred.

Reality uses the sharp step-700 EMA by explicit user visual override. That selection does not undo Prompt A's reported PSNR/VGG regression. The deterministic style rule selected timestep 300 from 180/240/300.

## Visual findings

The inspected day/night heroes show a smaller, lower car with antialiased edges, a continuous slim rear lightbar and improved body shading. The vehicle remains an illustrative procedural mesh; it lacks a production-quality asset, measured ego dimensions and verified occlusion against surrounding traffic. Its ground height and placement are assumptions.

At lower style noise, the day example retains recognizable crosswalks and surrounding traffic compared with the more destructive first showcase. However, stylization still deforms vehicles, lane markings and storefronts, and fantasy-theme separation is weaker. The night variants still merge or reshape lights and cars. This is a qualitative comparison of selected frames, not proof of geometry preservation across all frames. Fixed noise and temporal residual metrics do not establish flicker-free video.

The five-angle orbit contact sheet now exists and shows background viewpoint changes across -25/-12/0/+12/+25 degrees. Distorted nearby cars, stretched surfaces and smooth/invented regions remain visible, particularly toward the frame edges. These camera-latent/depth proxy renders demonstrate an operating orbit pipeline, not accurate reconstruction of unseen surfaces. The background is generated; no real flying-camera ground truth was evaluated.

## Speed

RTX 3090, BF16, batch 1, warmed CUDA-event measurements:

| Component | Median ms | P95 ms |
| --- | ---: | ---: |
| Difix + TAESD | 44.87 | 44.92 |
| Style pass + decode | 30.86 | 31.41 |
| Combined refiner + style | 71.15 | 71.23 |

The combined GPU component corresponds to approximately 14.05 FPS. This is not end-to-end throughput. The camera-only orbit front end measured approximately 82.32 ms median wall time, separately. The supersampled NumPy/Pillow ego overlay costs approximately 629.25 ms median on this host CPU and dominates the presentation pipeline. Prompt/reference preparation, native decoding, disk IO and CPU/GPU transfer are outside the quoted GPU FPS. Optimize the overlay before making real-time presentation claims.

The compilation experiment failed with `Cannot find a working triton installation`. No compiled output was validated and no compiled speedup or numerical-parity success is claimed. This is an environment failure in the optional benchmark branch, not a latent parity rejection. Eager media completed before compilation. A future authorized benchmark needs the Torch-compatible Triton package and an import/compiler preflight before timing.

The automatic GitHub push initially failed with HTTP 400 after local verification and commit. This publication failure did not affect returned artifacts or rental destruction. Recovery retries only the Git upload, never the paid job.

## Decision

Retain these results as a completed media showcase with a failed optional compilation branch. Do not automatically launch another paid attempt. Remaining work is to improve scene geometry/temporal consistency, reduce CPU overlay cost, and validate the compiler environment in a separately authorized experiment. More stylization alone will not repair the orbit's underlying reconstruction errors.
