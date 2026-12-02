# Difix refiner with a TAESD compatibility gate

Execution: **SUCCESS**. Full training completed: **True**. Prior PixArt result folders remain unchanged. Weights and prompt embeddings stay private.

Selected codec: `taesd`. Compatibility gate passed: **True**.

| Zero-shot codec | Fixed16 PSNR dB | Fixed16 VGG | Warmed batch1 ms |
| --- | ---: | ---: | ---: |
| taesd | 19.796 | 1.26995 | 136.89 |
| native_vae | 19.081 | 1.25883 | 206.51 |

A failed quality/compatibility/latency gate is a scientific stop, not an infrastructure failure. No automatic threshold changes or second paid attempt.

| Scene | Method | PSNR dB | VGG | Hole L1 |
| --- | --- | ---: | ---: | ---: |
| 047 | difix_taesd_lora | 21.080 | 1.14833 | 0.04760907590389252 |
| 047 | difix_taesd_lora_dropref | 20.894 | 1.15435 | 0.05012480914592743 |
| 047 | difix_full_vae_zeroshot | 18.535 | 1.28172 | 0.18616096675395966 |
| 047 | difix_taesd_zeroshot | 19.098 | 1.30896 | 0.14360198378562927 |
| 047 | raw_rough | 18.406 | 1.29036 | 0.23191657662391663 |
| 047 | taesd_codec | 25.238 | 0.64167 | 0.026589855551719666 |
| 047 | pixart_v1 | 20.638 | 1.25527 | 0.05445295199751854 |
| 047 | pixart_v2 | 20.789 | 1.19557 | 0.0520029217004776 |
| 074 | difix_taesd_lora | 24.132 | 1.09395 | 0.028296533972024918 |
| 074 | difix_taesd_lora_dropref | 23.648 | 1.11205 | 0.03229411691427231 |
| 074 | difix_full_vae_zeroshot | 19.478 | 1.24682 | 0.14603814482688904 |
| 074 | difix_taesd_zeroshot | 20.468 | 1.23681 | 0.14724117517471313 |
| 074 | raw_rough | 19.682 | 1.24855 | 0.15066032111644745 |
| 074 | taesd_codec | 28.667 | 0.64291 | 0.02429189160466194 |
| 074 | pixart_v1 | 23.938 | 1.16844 | 0.03894646093249321 |
| 074 | pixart_v2 | 24.287 | 1.13009 | 0.03045760467648506 |

Best selected variant: `difix_taesd_lora`. The step0 baseline was eligible to win checkpoint selection. Temporal and region metrics, BF16 fusion differences and component timings are in evaluation.json.

![step0_val_047.png](step0_val_047.png)

![step0_val_074.png](step0_val_074.png)

![val_047_comparison.png](val_047_comparison.png)

![val_074_comparison.png](val_074_comparison.png)

![val_047_day_difix.gif](val_047_day_difix.gif)

![val_074_night_difix.gif](val_074_night_difix.gif)

All scores compare against generated dynamic3DGS+Difix teachers, not real novel-view ground truth. These validation scenes also select checkpoints; no independent-test claim. M1 includes pinhole-filled pixels. Reference/prompt encoding and the explicit reconstruction front end are excluded from measured refiner latency. No reserved scenes, native archives, style training or orbit training.

[Frozen protocol](https://github.com/PrayYoung/FSDv15_UnrealityView/blob/main/docs/DIFIX_TAESD_TRAINING.md)
