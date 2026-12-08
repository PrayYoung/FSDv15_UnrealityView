# Painter LoRA v2: Reality-anchored brushwork: execution analysis

Verification: `{'complete': False, 'reason': 'No terminal summary'}`. This report awaits direct visual inspection; execution success is not scientific acceptance.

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

## Inference timing

| Variant | Eager median ms | Compiled median ms | RGB gate |
| --- | ---: | ---: | --- |
| v1_vangogh_alpha_.4 | 69.60 | 29.751952171325684 | False |

Next decision: inspect vehicles, hole luminance, night lights and temporal artifacts against the matched baselines. No follow-up training or default promotion has been launched.