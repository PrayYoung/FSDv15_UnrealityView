# Paired ControlNet-distilled single-pass style LoRAs: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. Visual inspection is still required before promoting any default.

## cuda_preflight.json

```json
{
  "status": "passed",
  "seconds_per_update": 3.298171772000046,
  "peak_vram_bytes": 4932529664,
  "estimated_remaining_seconds": 3238.537417600037,
  "available_seconds": 3791.883241236249,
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
  "total_seconds": 4073.703979448,
  "visual_review_required": true,
  "semantic_truthfulness_guaranteed": false,
  "teacher": "4-step Depth+Canny ControlNet/LCM generated offline on Reality"
}
```

## Inference timing

| Variant | Eager median ms | Compiled median ms | RGB gate |
| --- | ---: | ---: | --- |
| reality | 64.95 | 36.717567443847656 | True |
| comic_distill | 65.34 | 36.757503509521484 | True |
| ukiyoe_distill | 64.71 | 36.47999954223633 | True |

## Distillation & preservation diagnostics

| Variant | PSNR vs teacher | L1 vs teacher | SSIM vs teacher | Content vs Reality | Lights/Reality L1 | Frame delta | Motion residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| comic_teacher_4step | — | — | — | 1.4886 | 0.2896 | 0.1169 | 0.1198 |
| comic_distill_alpha_0.4 | 15.1252 | 0.1298 | 0.3381 | 0.4517 | 0.0308 | 0.0281 | 0.0159 |
| comic_distill_alpha_0.7 | 15.1781 | 0.1253 | 0.3463 | 0.7461 | 0.0485 | 0.0277 | 0.0216 |
| comic_distill_alpha_1.0 | 15.1841 | 0.1232 | 0.3500 | 0.9365 | 0.0627 | 0.0266 | 0.0248 |
| ukiyoe_teacher_4step | — | — | — | 1.4758 | 0.3002 | 0.0791 | 0.0843 |
| ukiyoe_distill_alpha_0.4 | 17.7039 | 0.0967 | 0.4322 | 0.4767 | 0.0355 | 0.0272 | 0.0172 |
| ukiyoe_distill_alpha_0.7 | 17.9200 | 0.0937 | 0.4388 | 0.7721 | 0.0533 | 0.0257 | 0.0234 |
| ukiyoe_distill_alpha_1.0 | 18.0357 | 0.0922 | 0.4429 | 0.9694 | 0.0701 | 0.0242 | 0.0273 |
