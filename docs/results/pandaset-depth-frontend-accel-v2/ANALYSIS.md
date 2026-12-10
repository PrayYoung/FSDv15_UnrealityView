# Sync-free depth frontend v2 acceleration: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. Visual inspection is still required before promoting any default.

## summary.json

```json
{
  "status": "completed",
  "training_updates": 0,
  "validation_frames": 136,
  "candidate": "fast_6cam_392_eager",
  "fastest_compiled": "fast_6cam_336_compiled",
  "temporal_gate_passed": true,
  "default_promoted": false,
  "visual_review_required": true,
  "total_seconds": 540.115153676
}
```

## Frontend matrix

| Variant | Status | Median ms | Min PSNR dB | Max L1 | Approved |
| --- | --- | ---: | ---: | ---: | --- |
| baseline_6cam_392_eager | completed | 151.12 | 120.00 | 0.0000 | True |
| fast_6cam_392_eager | completed | 123.12 | 120.00 | 0.0000 | True |
| fast_5cam_392_noback_eager | completed | 102.72 | 29.84 | 0.0176 | False |
| fast_6cam_392_compiled | completed | 70.02 | 29.57 | 0.0181 | False |
| fast_5cam_392_noback_compiled | completed | 57.70 | 28.94 | 0.0200 | False |
| fast_6cam_336_compiled | completed | 49.47 | 25.19 | 0.0322 | False |

## Synchronized pipeline

Candidate: `fast_6cam_392_eager`. Fastest compiled: `fast_6cam_336_compiled`. Temporal gate passed: **True**.

| Scene | Path | Variant | Median ms | P95 ms | Loop FPS |
| --- | --- | --- | ---: | ---: | ---: |
| 047 | baseline | baseline_6cam_392_eager | 185.29 | 187.75 | 5.40 |
| 047 | candidate | fast_6cam_392_eager | 158.86 | 159.86 | 6.30 |
| 047 | fastest_compiled_diag | fast_6cam_336_compiled | 85.43 | 86.16 | 11.71 |
| 074 | baseline | baseline_6cam_392_eager | 187.83 | 190.54 | 5.32 |
| 074 | candidate | fast_6cam_392_eager | 159.91 | 160.98 | 6.25 |
| 074 | fastest_compiled_diag | fast_6cam_336_compiled | 85.59 | 86.38 | 11.68 |

Synchronized loop includes current camera-proxy decode/depth/alignment, causal history reprojection/filter/close, compiled refiner, GPU-to-CPU image transfer and cached OpenCV ego lookup/blend; excludes front-reference preparation, native JPEG/pose ingest and display. First 8 frames excluded.
