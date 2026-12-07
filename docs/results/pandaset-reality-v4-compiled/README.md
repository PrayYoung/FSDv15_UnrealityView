# Reality View v4: filtered orbit and decoded-RGB compile gate

Backend: **Colab L4**. Complete: **True**. Session released: **True**. Classification: **SUCCESS**.

All previous results are unchanged. These are validation scenes047/074, previously used for model selection; reserved tests and original PandaSet archives were not accessed. Hardware is recorded in the timing JSON; this is not an RTX3090 benchmark unless that exact hardware was assigned.

The 0.12 log-depth neighborhood filter is now the default orbit path, with explicit `None` opt-out. The refiner retains V2 with live front reference. Candidate white-ego media are illustrative camera-only depth reprojections, not measured novel-view truth.

The user requested a new decoded-RGB approval gate: PSNR>=40dB and L1<=0.01 across both scenes and five yaws. Latent max/mean differences and the old strict <0.01 gate remain reported. This explicitly changes the approval criterion; earlier failures remain unchanged. BF16 rounding alone has not been proven to explain divergence. Compile FPS is measured even for rejected paths and labeled with approval status.

The two-stream probe overlaps independent next-frame depth and previous-frame refinement. It does not remove same-frame dependencies or measure native ingest, projection, pose/JPEG decoding, IO or complete display latency.

## Evidence

![compile_parity_diff](compile_parity_diff.png)

![orbit_v4_047_angles](orbit_v4_047_angles.png)

![orbit_v4_074_angles](orbit_v4_074_angles.png)

![reality_v4_orbit_047](reality_v4_orbit_047.gif)

![reality_v4_orbit_074](reality_v4_orbit_074.gif)

## References and terms

[Frozen protocol](../../REALITY_V4_PAINTER_PROTOCOL.md) · [Difix model/research terms](https://huggingface.co/nvidia/difix_ref) · [TAESD](https://huggingface.co/madebyollin/taesd).

[Van Gogh, The Starry Night](https://commons.wikimedia.org/wiki/File:VanGogh-starry_night_ballance1.jpg) · [Hokusai, The Great Wave off Kanagawa](https://commons.wikimedia.org/wiki/File:Katsushika_Hokusai_-_The_Great_Wave_off_the_Coast_of_Kanagawa.jpg). Public-domain2D artwork references are pinned in configs/painter_style_pins.json.
