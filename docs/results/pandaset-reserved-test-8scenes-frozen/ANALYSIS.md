# Strictly frozen 8-scene reserved test evaluation (544 unseen frames): execution analysis

Verification: `{'complete': True, 'visual_review_required': True}`. Visual inspection is still required before promoting any default.

## summary.json

```json
{
  "status": "completed",
  "training_updates": 0,
  "scenes_evaluated": 8,
  "unseen_frames_evaluated": 544,
  "test_split_locked": true,
  "visual_review_required": true,
  "total_seconds": 3069.097866616
}
```

## Reserved 8-scene out-of-sample evaluation (544 unseen frames, zero 3DGS teacher)

Programmatic highlight selection (`mean_front_camera_luminance`): brightest day `051` (0.4106), darkest night `065` (0.2179).

| Scene | Luma | ObsRatio | HoleRatio | ConnFrac | Obs PSNR | Obs L1 | R-392 Delta | R-336 Delta | Comic VGG / Delta | Ukiyo-e VGG / Delta |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| 001 | 0.378 | 0.785 | 0.107 | 1.000 | 20.18 | 0.0631 | 0.0386 | 0.0382 | 1.187 / 0.0810 | 1.190 / 0.0579 |
| 005 | 0.374 | 0.765 | 0.134 | 1.000 | 19.11 | 0.0728 | 0.0339 | 0.0335 | 1.128 / 0.0826 | 1.103 / 0.0516 |
| 008 | 0.351 | 0.786 | 0.116 | 0.985 | 18.94 | 0.0745 | 0.0438 | 0.0436 | 1.165 / 0.1005 | 1.184 / 0.0756 |
| 020 | 0.390 | 0.753 | 0.146 | 0.941 | 17.86 | 0.0832 | 0.0397 | 0.0400 | 1.096 / 0.0798 | 1.115 / 0.0565 |
| 035 | 0.332 | 0.752 | 0.149 | 0.985 | 20.99 | 0.0611 | 0.0351 | 0.0349 | 1.222 / 0.0880 | 1.214 / 0.0527 |
| 051 | 0.411 | 0.794 | 0.098 | 1.000 | 19.47 | 0.0648 | 0.0354 | 0.0351 | 1.199 / 0.0882 | 1.158 / 0.0548 |
| 055 | 0.402 | 0.819 | 0.084 | 1.000 | 20.36 | 0.0605 | 0.0368 | 0.0361 | 1.187 / 0.0890 | 1.161 / 0.0560 |
| 065 | 0.218 | 0.730 | 0.176 | 0.985 | 21.63 | 0.0520 | 0.0193 | 0.0194 | 1.240 / 0.0497 | 1.247 / 0.0376 |
| **Macro avg (8)** | **0.357** | **0.773** | **0.126** | **0.987** | **19.82** | **0.0665** | **0.0353** | **0.0351** | **1.178 / 0.0824** | **1.171 / 0.0553** |

## Reserved 8-scene native-JPEG synchronized latency (60 steady-state frames)

| Scene | R-392 Eager ms (FPS) | R-336 Compiled ms (FPS) | JPEG decode ms | Depth ms | Scale align ms | Splat ms | Front ref ms | Refiner ms | Overlay ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 001 | 224.1 (4.46) | 154.4 (6.48) | 59.3 | 34.3 | 3.4 | 8.0 | 4.5 | 33.5 | 1.0 |
| 005 | 225.1 (4.44) | 154.3 (6.48) | 59.0 | 34.3 | 3.4 | 7.9 | 4.5 | 33.6 | 1.1 |
| 008 | 224.9 (4.45) | 155.1 (6.45) | 59.8 | 34.4 | 3.4 | 7.9 | 4.5 | 33.7 | 1.0 |
| 020 | 224.0 (4.47) | 154.1 (6.49) | 58.6 | 34.3 | 3.4 | 8.1 | 4.5 | 33.7 | 1.1 |
| 035 | 224.6 (4.45) | 153.3 (6.52) | 55.9 | 34.4 | 3.4 | 8.1 | 4.5 | 33.7 | 1.1 |
| 051 | 224.9 (4.45) | 155.1 (6.45) | 59.6 | 34.3 | 3.3 | 8.0 | 4.5 | 33.6 | 1.1 |
| 055 | 224.2 (4.46) | 153.5 (6.51) | 58.2 | 34.3 | 3.4 | 8.0 | 4.5 | 33.7 | 1.1 |
| 065 | 224.3 (4.46) | 153.6 (6.51) | 58.1 | 34.4 | 3.4 | 8.0 | 4.5 | 33.6 | 1.1 |
| **Macro avg (8)** | **224.5 (4.45)** | **154.2 (6.49)** | **58.6** | **34.3** | **3.4** | **8.0** | **4.5** | **33.6** | **1.1** |

## Scene-by-scene visual audit (uncurated `test_8scenes_overview_frame55.png` & `test_8scenes_orbits_5yaw.png`)

- **001 (sunny urban corridor):** Clean lane markings, facades, and foliage across all modes and `±25°` yaws; small occlusion holes behind distant cars fill smoothly.
- **005 (multi-lane construction corridor):** Preserves orange jersey barriers, transit canopy, and lead cars cleanly (`ConnFrac = 1.000`); the close right-front sedan stretches slightly under negative orbit yaws.
- **008 (bike-lane urban canyon):** Preserves green bike lane and planters well (`ConnFrac = 0.985`); fine curbside trees show subtle flickering in `comic_v2_a1` (`frame_delta_l1 = 0.1005`, highest among the 8 scenes).
- **020 (sunlit wide arterial — hardest geometric case):** Strong sun glare and dark wet-looking reflection produce the lowest scale connectivity (`0.941`) and observed PSNR (`17.86 dB`), with visible left-lane adjacent-car stretching and slight glare ghosting across `-12°..+25°` yaw.
- **035 (residential hill corridor):** Clean parked-vehicle rows on sloped street geometry (`Obs PSNR = 20.99 dB`) with minor grazing distortion on the closest curb car.
- **051 (`brightest_day`, mean luma `0.411`):** Crisp gore stripes, cones, and surrounding traffic across all 4 modes; a passing car seen primarily by side cameras (`front_right` / `right`) is recovered cleanly in Reality/Comic/Ukiyo-e (`hero_051_test_4panel_ego.png`), with mild grazing elongation on close flank motion.
- **055 (wide commercial avenue):** Highest observed coverage (`0.819`) and lowest hole fraction (`0.084`, `ConnFrac = 1.000`); lane markings and buildings remain steady across all 5 orbit angles.
- **065 (`darkest_night`, mean luma `0.218`):** Highest observed-pixel PSNR (`21.63 dB`) and lowest temporal delta (`0.0193` Reality, `0.0376` Ukiyo-e, `0.0497` Comic) with legible `KEEP CLEAR` pavement markings; however, the large silhouette occlusion behind the dark center SUV (`HoleRatio = 0.176`, highest of all 8) leaves a noticeable dark vertical smear above the SUV cabin in `Reality v4`, `Comic v2`, and `Ukiyo-e v2` (`hero_065_test_4panel_ego.png`).

