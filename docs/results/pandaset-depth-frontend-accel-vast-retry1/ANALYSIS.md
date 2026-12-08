# Camera-only depth frontend acceleration: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. This report awaits direct visual inspection; execution success is not scientific acceptance.

## summary.json

```json
{
  "status": "completed",
  "training_updates": 0,
  "validation_frames": 136,
  "candidate": "baseline_6cam_392_eager",
  "temporal_gate_passed": true,
  "default_promoted": false,
  "visual_review_required": true,
  "total_seconds": 1369.9417314119637
}
```


## Synchronized pipeline

Candidate: `baseline_6cam_392_eager`. Full-sequence numerical gate passed: **True**. Production default remains unchanged.

| Scene | Path | Median ms | P95 ms | Component-loop FPS |
| --- | --- | ---: | ---: | ---: |
| 047 | baseline | 240.69 | 251.60 | 4.15 |
| 047 | candidate | 240.67 | 1815.99 | 4.16 |
| 074 | baseline | 248.54 | 261.75 | 4.02 |
| 074 | candidate | 243.51 | 250.28 | 4.11 |

Synchronized loop includes current camera-proxy decode/depth/alignment, causal history reprojection/filter/close, compiled refiner, GPU-to-CPU image transfer and cached OpenCV ego lookup/blend; excludes front-reference preparation, nativeJPEG/pose ingest and display. First8frames excluded; no sum-of-components FPS claim.

Inspect stride2 comparison GIFs for car lag/ghosting; the stride2 variant is never automatically selected.

Next decision: inspect vehicles, hole luminance, night lights and temporal artifacts against the matched baselines. No follow-up training or default promotion has been launched.