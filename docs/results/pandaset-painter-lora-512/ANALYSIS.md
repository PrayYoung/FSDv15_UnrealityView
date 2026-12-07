# Measured outcome

Both adapters completed **600 updates each**, excluding three CUDA preflight updates, on10train scenes with validation047/074. Final adapters remain in the private local return; media and metrics are published here. The cached targets are generated3DGS/Difix teachers, not real novel-view photographs.

## Latency hypothesis

Warmed BF16 batch1 measurements on **NVIDIA L4**, including rough encoding, one merged UNet pass and Tiny decoding:

| Fixed merged setting | Median ms | P95 ms |
| --- | ---: | ---: |
| Reality |64.20|65.39|
| Van Gogh |64.59|65.68|
| Ukiyo-e |64.58|65.47|

The measured style overhead is approximately **0.6%**, supporting the practical single-pass latency hypothesis on this host. This does not prove exactly identical latency. Switching/merging a style cost **33.1/33.8ms** separately. These are eager-style timings; the v4 compiled base's36.6ms result is not a measured compiled painter result. BF16 adapter fusion also changes latents: maxabs0.1367/0.1074, reported in [latency_benchmark.json](latency_benchmark.json).

## Style and content hypothesis

The day hero shows strong recognizable painting texture and broad preservation of the road/crosswalk layout. It also shows excessive swirls and wave-like structures covering cars, trees and buildings. This is not evidence of zero hallucinations or strict geometric preservation. The original promise of a truthfulness lock is **not established**.

| Scene | Variant | Frame delta L1 | Motion residual vs Reality |
| --- | --- | ---: | ---: |
|047 day|Reality|.04018|.00000|
|047 day|Van Gogh.7|.11920|.11893|
|047 day|Van Gogh1|.12490|.12684|
|047 day|Ukiyo-e1|.11528|.11847|
|074 night|Reality|.01694|.00000|
|074 night|Van Gogh.7|.09137|.09035|
|074 night|Van Gogh1|.10112|.10076|
|074 night|Ukiyo-e1|.09640|.09688|

Full-strength painter frame changes are roughly3×Reality by day and6×at night. These photometric metrics include intended style/contrast and moving content, so they are not pure flicker scores. They nevertheless do not support a stability-equivalent-to-Reality claim. Neither do they establish a uniform win over ControlNet/SD-Turbo; their original temporal receipts are included in [evaluation.json](evaluation.json), with different hardware and generated baselines disclosed.

Teacher-masked light L1 is mixed. Ukiyo-e improves the day aggregate from.2358 to.1520, but worsens night from.2445 to.3000. The mask is a bright-saturated-pixel heuristic, not a traffic-signal annotation. Perfect light preservation is not supported.

## Diagnosis and proposed next experiment

The first preflight's weighted Gram/AdaIN terms sum to **8.03 of9.29 total loss (about86%)**, versus1.16content and roughly.094combined luma/light/latent terms. This imbalance is consistent with the observed heavy texture transfer; term magnitudes alone do not prove gradient dominance or causation. The recipe remained frozen, as requested, rather than being tuned mid-run.

Validation Gram/AdaIN losses fell strongly by step600, while teacher-content loss rose: Van Gogh1.307→1.561 and Ukiyo-e1.307→1.489. This is evidence of a style/content tradeoff, not a failed execution.

A sensible next experiment is a small, predeclared style-weight ablation with a stronger structural anchor, before another full training schedule. Compare matched frames, light diagnostics and temporal residuals at early checkpoints. Consider anchoring to the frozen Reality output as an additional constraint while preserving a separate generated-teacher evaluation. Do not silently relabel these targets as real truth or scale training on the basis of this run alone. **No new training job has been launched.**

## Artifact recovery and usage

Total shared Colab campaign usage was **3.69 units**; session release was verified. The combined211.36MiB return contains requested media, JSON/log receipts and the two adapters, with no downloaded model caches, original datasets or successful-run optimizer dump. Publication was recovered locally after a nested-seal bug; see the [v4 recovery analysis](../pandaset-reality-v4-compiled/ANALYSIS.md). Original archive and payload hashes were verified, without another GPU rental.
