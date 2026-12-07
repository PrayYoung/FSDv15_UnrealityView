# Single-pass painter style LoRAs on frozen Reality

Backend: **Colab L4**. Complete: **True**. Session released: **True**. Classification: **SUCCESS**.

All previous results are unchanged. These are validation scenes047/074, previously used for model selection; reserved tests and original PandaSet archives were not accessed. Hardware is recorded in the timing JSON; this is not an RTX3090 benchmark unless that exact hardware was assigned.

Only fresh rank16/alpha32 attention/FFN LoRAs were optimized. The fused sharp Reality UNet base, mask embedding and TAESD stayed frozen. Each style uses600updates after an excluded three-update CUDA preflight; validation EMA at200/400/600. A throughput gate can stop before full training if the measured schedule cannot fit the unit lease.

Targets are cached generated3DGS/Difix teacher views, not real novel-view photographs. VGG/luma/light/latent constraints are soft losses; no zero-hallucination, perfect-light, object-count or geometry-truth guarantee is established. The light mask selects bright saturated teacher pixels and is not a traffic-signal detector.

Fixed slider settings are merged before inference for one UNet pass. Weight-merge/switch time is measured separately; an instantaneous zero-cost dynamic slider is not claimed. BF16 merge differences and warmed per-style latency are measured rather than assumed identical. Private returned adapters remain outside Git.

Temporal metrics use active rows6:313 and the same Reality reference as the prior ControlNet and SD-Turbo diagnostics. Different GPU hosts and generated-teacher quality limit comparisons. Inspect car placement, crosswalks, lights and flicker before judging utility.

## Evidence

![blend_047](blend_047.png)

![blend_074](blend_074.png)

![hero_047_painter_4panel](hero_047_painter_4panel.png)

![hero_047_painter_4panel_ego](hero_047_painter_4panel_ego.png)

![hero_074_painter_4panel](hero_074_painter_4panel.png)

![hero_074_painter_4panel_ego](hero_074_painter_4panel_ego.png)

![progression_ukiyoe_047](progression_ukiyoe_047.png)

![progression_ukiyoe_074](progression_ukiyoe_074.png)

![progression_vangogh_047](progression_vangogh_047.png)

![progression_vangogh_074](progression_vangogh_074.png)

![orbit_047_vangogh](orbit_047_vangogh.gif)

![orbit_074_vangogh](orbit_074_vangogh.gif)

![unreality_047_painter_4panel](unreality_047_painter_4panel.gif)

![unreality_047_painter_4panel_ego](unreality_047_painter_4panel_ego.gif)

![unreality_074_painter_4panel](unreality_074_painter_4panel.gif)

![unreality_074_painter_4panel_ego](unreality_074_painter_4panel_ego.gif)

## References and terms

[Frozen protocol](../../REALITY_V4_PAINTER_PROTOCOL.md) · [Difix model/research terms](https://huggingface.co/nvidia/difix_ref) · [TAESD](https://huggingface.co/madebyollin/taesd).

[Van Gogh, The Starry Night](https://commons.wikimedia.org/wiki/File:VanGogh-starry_night_ballance1.jpg) · [Hokusai, The Great Wave off Kanagawa](https://commons.wikimedia.org/wiki/File:Katsushika_Hokusai_-_The_Great_Wave_off_the_Coast_of_Kanagawa.jpg). Public-domain2D artwork references are pinned in configs/painter_style_pins.json.
