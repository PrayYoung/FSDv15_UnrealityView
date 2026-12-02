# Difix step300 continuation on Vast

The user requested switching from Colab to Vast or RunPod. The project default is the global `vast-run` backend; no repo-local runtime profile exists. Colab was checked and has no active session and0.00compute units/hour. No Colab job is left running alongside the Vast continuation.

The verified private step300 checkpoint is preserved. Source staging includes only tracked source/configuration, two small frozen PixArt metric reports, the12verified compact caches and five resume/provenance files. No native archive, reserved scenes, model caches or personal runtime configuration is uploaded. Checksum manifests cover all transferred files.

The target is a24GB RTX3090 under the existing$0.35/hour ceiling and$1.50total-attempt cap. The canonical runner owns offer selection, CUDA preflight, upload, setup, remote execution, artifact sync and verified destruction. No manual SSH, provider API requests or separate instance lifecycle are used. The continuation uses no automatic paid workload retry.

After fresh setup/parity/quality and disposable CUDA preflight checks, the loader restores current weights, AdamW, EMA and RNG state and continues at301 through1500. All original validation points and the trained best adapter from the first300updates are retained. The model/configuration/data hashes and codec must match. Changing GPU architecture can change floating-point behavior; this is state/schedule continuity, not a claim of bitwise-identical cross-GPU execution. Latency is labeled for the measured GPU.

The Vast-specific job disables Colab HTTP recovery chunk generation. It still saves one latest full resumable training state every300updates plus the best adapter. The canonical runner retrieves the sealed critical return; no dataset/model caches or redundant chunk generations are returned. The verified source step300 backup remains local throughout. Private tensors stay out of Git; reports/media are published separately under `docs/results/pandaset-difix-taesd-flying-512/vast-resume300/`, preserving earlier partial results and diagnostics.

A PID-bound macOS idle-sleep assertion protects the local owner process; keep the Mac lid open. Provider identity, source/checkpoint fingerprints, terminal classification and verified cleanup receipts are persisted privately. Infrastructure failures remain distinct from workload failures and scientific gate stops.
