# Native 1920x1080 JPEG camera ingest vs 256x160 TAESD proxy: execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. Visual inspection is still required before promoting any default.

## summary.json

```json
{
  "status": "completed",
  "training_updates": 0,
  "validation_frames": 136,
  "default_promoted": false,
  "visual_review_required": true,
  "total_seconds": 766.151243967
}
```

## Stage timings (ms)

| Scene | Native JPEG decode+resize (CPU) | Proxy TAESD cam decode | Native front-ref encode | Proxy front-ref encode | Compiled refiner |
| --- | ---: | ---: | ---: | ---: | ---: |
| 047 | 39.00 | 9.73 | 4.38 | 7.75 | 36.54 |
| 074 | 58.77 | 9.97 | 4.47 | 8.24 | 37.22 |

## Steady-state synchronized loop (60 frames + live front-ref encode)

| Scene | Arm | Median ms | P95 ms | Loop FPS | Overlay ms |
| --- | --- | ---: | ---: | ---: | ---: |
| 047 | proxy_eager_392 | 173.04 | 211.61 | 5.78 | 1.14 |
| 047 | native_jpeg_eager_392 | 226.61 | 232.80 | 4.41 | 1.15 |
| 047 | native_jpeg_compiled_336 | 154.94 | 163.96 | 6.45 | 1.01 |
| 074 | proxy_eager_392 | 177.19 | 179.90 | 5.64 | 0.97 |
| 074 | native_jpeg_eager_392 | 225.60 | 232.58 | 4.43 | 1.01 |
| 074 | native_jpeg_compiled_336 | 153.49 | 162.14 | 6.51 | 1.12 |

## Teacher fidelity (Pose-B yaw=0, 68 frames/scene)

| Scene | Arm | PSNR dB | VGG | Hole L1 |
| --- | --- | ---: | ---: | ---: |
| 047 | proxy_eager_392 | 19.80 | 1.2051 | 0.0741 |
| 047 | native_jpeg_eager_392 | 19.94 | 1.1756 | 0.0842 |
| 047 | native_jpeg_compiled_336 | 19.98 | 1.1927 | 0.0809 |
| 074 | proxy_eager_392 | 23.54 | 1.1614 | 0.0401 |
| 074 | native_jpeg_eager_392 | 23.89 | 1.1232 | 0.0390 |
| 074 | native_jpeg_compiled_336 | 23.79 | 1.1262 | 0.0390 |
