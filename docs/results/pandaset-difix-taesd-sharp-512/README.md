# Prompt A: Difix sharpness experiment

Execution: **SUCCESS**. Full training completed: **True**. Prior PixArt result folders remain unchanged. Weights and prompt embeddings stay private.

Selected codec: `taesd`. Pipeline parity gate passed: **True**.

| Scene | Method | PSNR dB | VGG | Hole L1 |
| --- | --- | ---: | ---: | ---: |
| 047 | difix_taesd_sharp | 20.379 | 1.15360 | 0.051823753863573074 |
| 047 | difix_taesd_sharp_dropref | 20.333 | 1.15970 | 0.05322761461138725 |
| 047 | taesd_codec | 25.238 | 0.64169 | 0.026588859036564827 |
| 047 | raw_rough | 18.406 | 1.29036 | 0.23191657662391663 |
| 047 | pixart_v2 | 20.789 | 1.19557 | 0.0520029217004776 |
| 047 | difix_taesd_lora | 21.080 | 1.14833 | 0.04760907590389252 |
| 074 | difix_taesd_sharp | 23.629 | 1.10251 | 0.028681904077529907 |
| 074 | difix_taesd_sharp_dropref | 23.280 | 1.12022 | 0.03481164202094078 |
| 074 | taesd_codec | 28.667 | 0.64292 | 0.02429218217730522 |
| 074 | raw_rough | 19.682 | 1.24855 | 0.15066032111644745 |
| 074 | pixart_v2 | 24.287 | 1.13009 | 0.03045760467648506 |
| 074 | difix_taesd_lora | 24.132 | 1.09395 | 0.028296533972024918 |

Within this new run, the selected variant is `difix_taesd_sharp`; it did not outperform the previous trained Difix baseline. [Outcome and checkpoint decision](ANALYSIS.md). The step0 baseline was eligible to win checkpoint selection. Temporal and region metrics, BF16 fusion differences and component timings are in evaluation.json.

![val_047_comparison.png](val_047_comparison.png)

![val_074_comparison.png](val_074_comparison.png)

![val_047_day_difix.gif](val_047_day_difix.gif)

![val_074_night_difix.gif](val_074_night_difix.gif)

![progression_val_047.png](progression_val_047.png)

![progression_val_074.png](progression_val_074.png)

All scores compare against generated dynamic3DGS+Difix teachers, not real novel-view ground truth. These validation scenes also select checkpoints; no independent-test claim. M1 includes pinhole-filled pixels. Reference/prompt encoding and the explicit reconstruction front end are excluded from measured refiner latency. No reserved scenes, native archives, style training or orbit training.

[Frozen protocol](https://github.com/PrayYoung/FSDv15_UnrealityView/blob/main/docs/DIFIX_SHARP_PROTOCOL.md)
