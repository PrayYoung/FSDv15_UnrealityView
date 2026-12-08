# Camera-only depth frontend acceleration

Execution **SUCCESS**. Complete **True**. Session release verified **True**. Vast RTX 3090 rental cap **$0.30**. Estimated cost **$0.1132**.

Only the existing train/validation compact caches and pinned sharp step700 model were accessed. No native PandaSet archives, reserved test access or prior-result changes. All targets and references are generated/proxy views, not real novel-view ground truth.

## Scope

Baseline is the original six-camera392eagerFP16 frontend, filter.12, evaluated through a separate compiled v4 refiner. The eager camera Tiny copy is isolated from the compiled refiner Tiny, so the frontend baseline stays unchanged. Coverage counts exact z-buffer winning-camera provenance across causal history, excluding pinhole-fill pixels.

Depth variants have a90second compilation/measurement allowance and lease-headroom skips are reported. All10scene/yaw probes must pass decodedRGB>=40dB/L1<=.01 before numerical selection; every frame of the candidate temporal sequence is then checked. Stride2 is diagnostic only and never automatically selected because moving-car lag needs visual review. Fast GIFs revert to baseline if temporal parity fails. Camera-subset graph connectivity and scales are recorded, not assumed.

Actual depth preprocessing is rectangular:392x630,336x532,280x448. Square-token estimates from the screenshot are not the actual native-proxy tensor shapes. Full synchronized latency includes CPU transfer and cached OpenCV overlay; reference prep/nativeJPEG/pose ingest/display are excluded. No production default or README hero promotion occurs before visual review.

## Evidence

![variant_compare_047](variant_compare_047.png)

![variant_compare_074](variant_compare_074.png)

![fast_orbit_047](fast_orbit_047.gif)

![fast_orbit_074](fast_orbit_074.gif)

![stride2_compare_047](stride2_compare_047.gif)

![stride2_compare_074](stride2_compare_074.gif)

[Frozen protocol](../../BRUSHWORK_DEPTH_PROTOCOL.md) · [Pinned artwork and rights](../../../configs/painter_style_pins.json) · [Difix research terms](https://huggingface.co/nvidia/difix_ref)
