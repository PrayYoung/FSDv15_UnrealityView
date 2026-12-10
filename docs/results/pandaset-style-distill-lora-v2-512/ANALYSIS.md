# Conv+Linear dual-view ControlNet-distilled single-pass style LoRAs v2: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. Visual inspection is still required before promoting any default.

## cuda_preflight.json

```json
{
  "status": "passed",
  "seconds_per_update": 4.6407766259999335,
  "peak_vram_bytes": 5852846592,
  "estimated_remaining_seconds": 4412.621300799947,
  "available_seconds": 4988.914413050465,
  "preflight_updates_excluded": 3
}
```

## summary.json

```json
{
  "status": "completed",
  "completed_training_updates": 800,
  "styles": [
    "comic",
    "ukiyoe"
  ],
  "updates_per_style": 400,
  "preflight_updates_excluded": 3,
  "train_scenes": 10,
  "validation_frames": 136,
  "total_seconds": 5388.147816577,
  "visual_review_required": true,
  "semantic_truthfulness_guaranteed": false,
  "teacher": "Dual-view 4-step Depth+Canny ControlNet/LCM generated offline on Reality + front reference"
}
```

## Inference timing

| Variant | Eager median ms | Compiled median ms | RGB gate |
| --- | ---: | ---: | --- |
| reality | 64.19 | 36.28544044494629 | True |
| comic_distill_v2 | 64.93 | 36.07040023803711 | False |
| ukiyoe_distill_v2 | 62.07 | 36.211198806762695 | False |

## Distillation & preservation diagnostics

| Variant | PSNR vs teacher | L1 vs teacher | SSIM vs teacher | Content vs Reality | Lights/Reality L1 | Frame delta | Motion residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| comic_teacher_4step | — | — | — | 1.4889 | 0.2894 | 0.1169 | 0.1197 |
| comic_distill_v2_alpha_0.4 | 14.9050 | 0.1313 | 0.3242 | 0.6486 | 0.0787 | 0.0415 | 0.0308 |
| comic_distill_v2_alpha_0.7 | 14.6405 | 0.1325 | 0.3102 | 0.9945 | 0.1268 | 0.0539 | 0.0482 |
| comic_distill_v2_alpha_1.0 | 14.2699 | 0.1373 | 0.2872 | 1.2064 | 0.1722 | 0.0659 | 0.0633 |
| ukiyoe_teacher_4step | — | — | — | 1.4757 | 0.2998 | 0.0792 | 0.0844 |
| ukiyoe_distill_v2_alpha_0.4 | 17.6287 | 0.0978 | 0.4091 | 0.6363 | 0.0864 | 0.0368 | 0.0277 |
| ukiyoe_distill_v2_alpha_0.7 | 17.7441 | 0.0954 | 0.3916 | 0.9980 | 0.1404 | 0.0437 | 0.0409 |
| ukiyoe_distill_v2_alpha_1.0 | 17.7433 | 0.0947 | 0.3711 | 1.2264 | 0.1827 | 0.0484 | 0.0498 |
