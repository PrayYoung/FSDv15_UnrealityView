# Orbit geometry and reference diagnostic

Execution: **SUCCESS**. Complete return: **True**. Rental destroyed: **True**. Approximate cost: **$0.0585**.

Inference-only validation scenes **047 day / 074 night** with the user-selected sharp step-700 EMA. No training, native archive download, or reserved-test access. Prior PSNR/VGG regression of this visually selected checkpoint remains disclosed. Camera latents are decoded proxies, not original-resolution camera images.

## Evidence

![orbit_decomp_047](orbit_decomp_047.png)

![orbit_decomp_074](orbit_decomp_074.png)

![ref_ablation_047](ref_ablation_047.png)

![ref_ablation_074](ref_ablation_074.png)

![orbit_047_improved](orbit_047_improved.gif)

![orbit_074_night_orbit](orbit_074_night_orbit.gif)

## Interpretation limits

Rows isolate live-only splats, causal v3 history, the 0.12 log-depth neighborhood filter, fixed-front refinement, and angle-matched refinement. The separate reference sheet uses the same filtered rough input for fixed-front V2, cosine-selected V2 and true no-reference V1. Read selected camera indices from diagnostic_metrics.json: angle matching can select the front camera at every tested angle.

Observed coverage and RGB differences are not geometry accuracy. Filter removal can create new holes. Candidate GIF filenames follow the requested naming; “improved” does not establish a visual win. Inspect neighboring cars, road continuity, ghosts and night lanes against the v3 baseline before accepting this candidate.

Compile/layout variants are isolated from the contiguous eager baseline. Both include the Tiny encoder in the latent chain. The strict maxabs <0.01 gate is unchanged; failed parity is a scientific finding, not infrastructure failure. Reference preparation and explicit frontend work are excluded from refiner component timings and reported separately.

## Models and terms

[Difix research/non-commercial model terms](https://huggingface.co/nvidia/difix_ref) · [TAESD model card](https://huggingface.co/madebyollin/taesd) · [Metric Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small).

[Frozen protocol](../../ORBIT_CONTROLNET_PROTOCOL.md)
