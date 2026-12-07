# Measured outcome

Completed on **NVIDIA L4**, BF16, batch1. These are warmed encode/refine/decode component timings, not camera-to-display latency or RTX3090 measurements.

| Variant | Median ms | P95 ms | Component FPS | New RGB gate | Old latent gate |
| --- | ---: | ---: | ---: | --- | --- |
| Eager NCHW |61.18|62.55|16.34|Pass|Pass|
| Eager channels-last |59.64|64.17|16.77|Pass|Fail|
| Compile-only NCHW |42.14|43.53|23.73|Pass|Fail|
| Compile + channels-last |36.63|38.01|27.30|Pass|Fail|

Compile plus channels-last reduces the measured median by approximately **40%** relative to eager NCHW, or **1.67× component throughput**. All ten scene/yaw probes passed the user-requested decoded-RGB criterion. The old strict latent criterion still fails for every accelerated variant; the criterion change is explicit and does not prove numerical identity or semantic correctness. See [parity](compile_parity.json), [timings](latency_benchmark.json) and [amplified differences](compile_parity_diff.png).

The two-stream probe measured **149.23ms sequential versus149.17ms overlapped**, with p95 values150.33/151.22ms. This is no meaningful measured improvement. It does not support an overlap speedup claim. Depth decoding/alignment and full projection/history work are separate from the refiner table.

Both68frame filtered orbit GIFs and five-angle strips completed. The filter removes boundary samples and can create holes; monocular-depth errors and illustrative ego placement remain. These artifacts require visual review before claiming that all stretched cars or ghosts are resolved.

## Return recovery and cost

Both this experiment and the painter training ran in one Colab session. Total campaign usage was **3.69 compute units**, from75.18 to71.49; this is not a separately metered per-experiment cost. Session release was verified, with no active assignments at completion.

The original downloaded return was **221,623,955 bytes** (about211.36MiB), SHA256 `4295bf8499e79386ed2c64753b033bb4bece9a51ee3e312d4d613b6e5b608fe1`. A sealing bug excluded the two child manifest files from the parent manifest and blocked automatic publication. Recovery verified the full original archive hash, every parent-listed payload hash, and each child's complete manifest. Only the two known child manifests were allowed as parent extras. Original returned manifests and payloads were not modified, and no GPU rerun or additional download was needed. The sealer and compatibility validator now have regression coverage.
