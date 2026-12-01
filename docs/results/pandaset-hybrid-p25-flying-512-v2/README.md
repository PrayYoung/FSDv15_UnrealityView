# Hybrid P2.5 v2: timestep200 polishing

Outcome: **SUCCESS**; completed3000-updatepilot: **True**. Best adapter stays in the private runner return, outside Git.

V2 uses the pinned epsilon scheduler at timestep200, scheduler-scaled rough/noise input, a clean rough/mask conditioning adapter, rank32LoRA and a native one-step clean-latent estimate. It has no separate rough output skip or res_head. This bundled experiment does not isolate one cause of v1 blur.

Step0 sanity gate: **True**; PSNR=15.832413911819458. This rejects gross failures; it does not prove exact latent semantics or image quality.

| Scene | Method | PSNR dB | VGG | Hole L1 |
| --- | --- | ---: | ---: | ---: |
| 047 | raw_rough | 18.406 | 1.29036 | 0.23191657662391663 |
| 047 | v1 (0c2dfb5) | 20.638 | 1.25527 | 0.05445295199751854 |
| 047 | v2 | 20.789 | 1.19557 | 0.0520029217004776 |
| 047 | v2 drop_all_6_cams | 20.653 | 1.21580 | 0.05793140083551407 |
| 047 | taesd_codec | 25.238 | 0.64166 | 0.026595905423164368 |
| 074 | raw_rough | 19.682 | 1.24855 | 0.15066032111644745 |
| 074 | v1 (0c2dfb5) | 23.938 | 1.16844 | 0.03894646093249321 |
| 074 | v2 | 24.287 | 1.13009 | 0.03045760467648506 |
| 074 | v2 drop_all_6_cams | 21.435 | 1.18463 | 0.10573171824216843 |
| 074 | taesd_codec | 28.666 | 0.64291 | 0.024300578981637955 |

Targets are generated3DGS+Difix views, not real novel-view ground truth. Both versions selected checkpoints using the same two validation scenes; these are not independent test scores. M includes filled pixels; truly observed metrics are separate. Fused model+decode latency excludes the explicit front end and camera encoding.

![v2 validation047 comparison](val_047_comparison.png)

![v2 validation047 fixed noise](val_047_day_hybrid.gif)

![v2 validation074 comparison](val_074_comparison.png)

![v2 validation074 fixed noise](val_074_night_hybrid.gif)

Native-front panels retain cached inspection previews; no native archives or reserved scenes were opened. No style or orbit training was launched.

[Frozen v2 protocol](../../HYBRID_P25_V2.md) · [Preserved v1](../pandaset-hybrid-p25-flying-512/README.md)
