# Prompt A: sharpness experiment outcome

The run completed 1,000 updates and evaluated all 136 validation frames. The best EMA checkpoint was step 700. Pipeline parity and the three-update CUDA preflight passed. The RTX 3090 workload took approximately 40.5 minutes; provisioning, setup and transfer increased total rental time. Reported cost was $0.2416 and instance destruction was verified.

The new recipe did not establish an improvement over the previous trained Difix checkpoint:

| Scene | Previous VGG ↓ | Sharp VGG ↓ | Previous PSNR ↑ | Sharp PSNR ↑ |
| --- | ---: | ---: | ---: | ---: |
| 047, day | 1.14833 | 1.15360 | 21.080 | 20.379 |
| 074, night | 1.09395 | 1.10251 | 24.132 | 23.629 |

Mean VGG distance worsened by approximately 0.62%; mean PSNR fell by approximately 0.60 dB. These are descriptive differences over the same two validation scenes, not statistical significance claims. Both scenes have already been used for checkpoint selection. Targets are generated 3DGS+Difix teachers, not independently observed flying-camera ground truth. The TAESD-codec row reconstructs those teacher targets and is a codec diagnostic, not an input-equivalent reconstruction competitor.

Visual review of the day/night contact sheets and the previous day comparison does not establish a convincing overall sharpness win. Large holes are filled, but cars remain stretched or merged, road surfaces are smoothed, and fine building/foliage detail remains weak. Some artifacts originate in the rough projection or teacher; these results do not isolate their cause. The GAN/Gram recipe alone has not solved the blur/geometry problem. This is a valid negative research result, not an infrastructure failure.

For Prompt B, retain the previous verified step-600 checkpoint from result commit `9f09d2c`, following the predeclared fallback rule. Do not retrain Prompt A merely because the result is undesirable. Prompt B will test inference-only themes, an illustrative 3D ego-car overlay, camera-only orbit rendering and compilation; those outputs cannot establish geometric accuracy or zero flicker.

Reviewer check: training completion is engineering success, not evidence of better image quality. Validation selection and generated targets limit generalization claims. VGG/PSNR do not fully measure perceived sharpness, so the conservative checkpoint choice combines those measurements with visual inspection rather than claiming that the metrics alone prove greater blur.
