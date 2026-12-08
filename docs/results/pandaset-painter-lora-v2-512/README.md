# Painter LoRA v2: Reality-anchored brushwork

Execution **WORKLOAD_FAILED**. Complete **False**. Session release verified **True**. Vast RTX 3090 rental cap **$0.75**. Estimated cost **$0.0735**.

Only the existing train/validation compact caches and pinned sharp step700 model were accessed. No native PandaSet archives, reserved test access or prior-result changes. All targets and references are generated/proxy views, not real novel-view ground truth.

## Scope

Fresh rank16/alpha32 style LoRAs train400updates each after an excluded3update preflight. The base Reality UNet, mask and Tiny remain frozen. All structure/light/luma/latent/temporal anchors use a detached frozen Reality forward on the same pair-augmented inputs. Shallow Gram/AdaIN weights and layers follow the frozen v2 config. Initial weighted style sum must be<=3.0, with step100 term diagnostics. Teacher-relative lights are reported separately.

StageA measures saved v1 at alpha.4 on this same host, including its compiled merged benchmark. StageC renders v2 blends, world/ego media and constant+25degree orbits at alpha.7. Compiled merged timing uses the decodedRGB>=40dB/L1<=.01 gate; switching/merge time is separate. Media are rendered merged eager; parity does not establish semantic correctness. Zero-hallucination, perfect-light or instant-slider claims are not assumed.

## Evidence

![hero_047_v1_alpha04_4panel](hero_047_v1_alpha04_4panel.png)

![hero_047_v1_alpha04_4panel_ego](hero_047_v1_alpha04_4panel_ego.png)

![hero_074_v1_alpha04_4panel](hero_074_v1_alpha04_4panel.png)

![hero_074_v1_alpha04_4panel_ego](hero_074_v1_alpha04_4panel_ego.png)

![unreality_047_v1_alpha04_4panel](unreality_047_v1_alpha04_4panel.gif)

![unreality_047_v1_alpha04_4panel_ego](unreality_047_v1_alpha04_4panel_ego.gif)

![unreality_074_v1_alpha04_4panel](unreality_074_v1_alpha04_4panel.gif)

![unreality_074_v1_alpha04_4panel_ego](unreality_074_v1_alpha04_4panel_ego.gif)

[Frozen protocol](../../BRUSHWORK_DEPTH_PROTOCOL.md) · [Pinned artwork and rights](../../../configs/painter_style_pins.json) · [Difix research terms](https://huggingface.co/nvidia/difix_ref)
