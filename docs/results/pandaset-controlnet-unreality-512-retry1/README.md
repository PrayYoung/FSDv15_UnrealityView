# Depth-ControlNet / LCM wild themes

Execution: **SUCCESS**. Complete return: **True**. Rental destroyed: **True**. Approximate cost: **$0.0561**.

Inference-only validation scenes **047 day / 074 night** with the user-selected sharp step-700 EMA. No training, native archive download, or reserved-test access. Prior PSNR/VGG regression of this visually selected checkpoint remains disclosed. Camera latents are decoded proxies, not original-resolution camera images.

## Evidence

![calibration_047](calibration_047.png)

![calibration_074](calibration_074.png)

![canny_condition_047](canny_condition_047.png)

![canny_condition_074](canny_condition_074.png)

![depth_condition_047](depth_condition_047.png)

![depth_condition_074](depth_condition_074.png)

![hero_047_wild_4styles](hero_047_wild_4styles.png)

![hero_047_wild_4styles_ego](hero_047_wild_4styles_ego.png)

![hero_074_wild_4styles](hero_074_wild_4styles.png)

![hero_074_wild_4styles_ego](hero_074_wild_4styles_ego.png)

![two_vs_four_steps](two_vs_four_steps.png)

![unreality_047_wild_4styles](unreality_047_wild_4styles.gif)

![unreality_047_wild_4styles_ego](unreality_047_wild_4styles_ego.gif)

![unreality_074_wild_4styles](unreality_074_wild_4styles.gif)

![unreality_074_wild_4styles_ego](unreality_074_wild_4styles_ego.gif)

## Interpretation limits

SD1.5 + LCM-LoRA uses four actual denoising updates; Comic adds Canny at 0.30. The 2/98 percentile inverse-depth map comes from DAv2 predictions on generated Reality, so it is not geometry ground truth. Per-frame normalization and deterministic noise do not guarantee temporal consistency, vehicle replacement or lane preservation. The wild .85/.80 and Comic .70/.75 settings are user-predeclared defaults; they have not been claimed visually selected from the six-cell grids.

Each scene includes world-only and neutral-white-ego outputs. The illustrative grounded ego overlay is composited after generation and does not establish scene-aware occlusion. Timing measures CN image encoding, denoising and Tiny decoding, with conditioning extraction reported separately; it is not complete camera-to-display latency.

Inspect jets/saucers, traffic placement, night lane lines and temporal flicker before deciding whether to train or scale. Metrics relative to Reality do not establish correct object swaps.

## Models and terms

[Difix research/non-commercial model terms](https://huggingface.co/nvidia/difix_ref) · [TAESD model card](https://huggingface.co/madebyollin/taesd) · [Metric Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small).

[SD1.5 model card and CreativeML OpenRAIL-M terms](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [LCM-LoRA model card](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) · [Depth ControlNet](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) · [Canny ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_canny). Base/LoRA/ControlNet lineage and file hashes are frozen in configs/controlnet_unreality_pins.json. This is a research visualization, not a driving-control system.

[Frozen protocol](../../ORBIT_CONTROLNET_PROTOCOL.md)
