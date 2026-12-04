# Six input cameras → Reality View

![Synchronized real camera inputs beside the rendered elevated view](input-vs-reality-047.gif)

[Higher-quality MP4](input-vs-reality-047.mp4) · [Full-size poster](poster.png) · [Source / alignment receipt](comparison.json)

A **6.8-second, 68-frame** clip from PandaSet scene **047**, covering source frames **12–79** at **10 FPS**. This is playback at source cadence, not a measurement of model generation speed.

| Input mosaic, left | Render, right |
| --- | --- |
| Six native camera JPEGs, timestamp-aligned and resized while preserving aspect ratio | The matching Reality quadrant from the verified v3 output |
| Top: front left · front · front right | Trained sharp step-700 Difix + TAESD adapter |
| Bottom: left · rear · right | One neutral white procedural ego-car overlay |

The camera JPEGs were retrieved through selected ZIP HTTP ranges from the pinned dataset revision. Only 408 matching camera/frame samples (407 distinct JPEG members) and six timestamp JSONs were read; no complete native archive, LiDAR, annotations or reserved-scene data were extracted. Source JPEG payloads total approximately **85.28 MiB**; this excludes HTTP range/ZIP-index overhead. Original JPEG files were decoded in memory, then only small display previews were kept privately.

Nearest camera timestamps are within **50.03 ms** of the front-camera anchor. One native camera sample is reused at two neighboring anchors by nearest-timestamp matching; no camera frames are synthesized or interpolated. Their offsets were checked against the verified v3 input cache. Selected ZIP members passed CRC checks and their source SHA256 values are recorded. This does not claim a new SHA256 verification of the entire 44.5 GB archive.

The render is reused from [the preserved v3 showcase](../../results/pandaset-unrealityview-demo-512-v3/README.md). There was **no new GPU rental, training, or model inference**. The original input images are camera observations; the elevated output is generated and is not real flying-camera ground truth. Visible distortions, including the adjacent silver car, are retained.

The GIF is a compact **960 × 302** preview with a fixed 256-color palette. The **1312 × 412** H.264 MP4 and PNG poster preserve a larger presentation. Display resizing, GIF quantization and video compression are media-format transformations, not new model results.

To regenerate from the verified private scene-047 cache and matching v3 output:

```bash
PYTHONPATH=src:. uv run --no-sync python scripts/render_input_output_comparison.py
```

Run from the repository root with FFmpeg available. The command reuses checksum-verified display previews when available. It accepts only the fixed scene/frame selection in the script and limits selected source JPEGs to 128 MiB.

PandaSet attribution: **Hesai Technology and Scale AI**; [official devkit](https://github.com/scaleapi/pandaset-devkit). The [pinned download mirror](https://huggingface.co/datasets/georghess/pandaset) declares [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The generated output also remains subject to the [Difix model terms](https://huggingface.co/nvidia/difix_ref) and other [upstream attribution/licenses](../../../README.md#attribution-and-licenses).
