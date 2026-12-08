# Painter LoRA v2: Reality-anchored brushwork: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. This report awaits direct visual inspection; execution success is not scientific acceptance.

## initial_style_gate.json

```json
{
  "weighted_style_sum": {
    "vangogh": 1.6963177919387817,
    "ukiyoe": 1.6509952545166016
  },
  "limit": 3.0,
  "passed": true
}
```

## cuda_preflight.json

```json
{
  "status": "passed",
  "seconds_per_update": 4.779707914683968,
  "peak_vram_bytes": 5000746496,
  "estimated_remaining_seconds": 4723.766331747174,
  "available_seconds": 6113.496697714087,
  "preflight_updates_excluded": 3
}
```

## Inference timing

| Variant | Eager median ms | Compiled median ms | RGB gate |
| --- | ---: | ---: | --- |
| v1_vangogh_alpha_.4 | 143.04 | 35.83846473693848 | False |
| reality_v2 | 151.52 | 36.162559509277344 | True |
| vangogh_v2 | 147.49 | 36.0709114074707 | False |
| ukiyoe_v2 | 150.52 | 35.89524841308594 | False |

## Preservation diagnostics

Averages across047/074; per-scene metrics remain in evaluation.json. These are soft diagnostics, not annotations proving car/light correctness.

| Variant | Content | Hole luma L1 | Lights/Reality L1 | Lights/teacher L1 | Frame delta | Motion residual |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| vangogh_v1_alpha_.4 | 1.03893 | 0.06867 | 0.16658 | 0.23719 | 0.08152 | 0.07622 |
| vangogh_v2_alpha_0.4 | 0.15779 | 0.01251 | 0.05394 | 0.24193 | 0.03732 | 0.01560 |
| vangogh_v2_alpha_0.7 | 0.28870 | 0.02214 | 0.08815 | 0.24553 | 0.04920 | 0.03070 |
| vangogh_v2_alpha_1.0 | 0.40155 | 0.03793 | 0.10017 | 0.25056 | 0.06343 | 0.04801 |
| ukiyoe_v1_alpha_.4 | 0.91690 | 0.06031 | 0.17301 | 0.22758 | 0.07814 | 0.07233 |
| ukiyoe_v2_alpha_0.4 | 0.12831 | 0.00969 | 0.05511 | 0.23522 | 0.03538 | 0.01310 |
| ukiyoe_v2_alpha_0.7 | 0.23773 | 0.01629 | 0.09344 | 0.23992 | 0.04446 | 0.02466 |
| ukiyoe_v2_alpha_1.0 | 0.31249 | 0.03230 | 0.11452 | 0.25264 | 0.05536 | 0.03750 |

Next decision: inspect vehicles, hole luminance, night lights and temporal artifacts against the matched baselines. No follow-up training or default promotion has been launched.