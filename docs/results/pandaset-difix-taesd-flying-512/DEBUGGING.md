# Parity failure investigation

The original job stopped before zero-shot quality evaluation or any optimizer update: maximum absolute post-scheduler target-latent difference0.006742358 exceeded the unchanged0.001 limit. CUDA initialization and model loading succeeded. Cost was$0.039; destruction and the217,891-byte sealed return were verified. This is an implementation equivalence failure, not evidence against Difix reconstruction quality or TAESD zero-shot quality. No trained adapter or image samples were produced.

## What was changed

The manual path used a broadcast prompt with a zero batch stride, whereas the upstream pipeline materializes concatenated prompt embeddings. It also passed the Python integer199 where upstream passes the scheduler's scalar timestep tensor. The manual path now materializes contiguous prompt embeddings and uses the actual scheduled tensor for the UNet and scheduler. Values, timestep199, posterior sampling test, model revision and0.001 gate are unchanged.

These differences are concrete discrepancies in the execution paths. Prompt layout can affect CUDA BF16 kernel selection; it remains a candidate explanation, not a confirmed cause of the original failure. The original return lacked intermediate tensors or stage diagnostics, so it cannot retrospectively identify the first divergent stage.

`unrealityview.pipeline2.difix_parity` now temporarily captures normalized VAE inputs, sampled/scaled VAE latents, prompt layout, UNet epsilon predictions and scheduler outputs. It compares a second manual pass using the exact oracle input latent and oracle post-encoding RNG state to isolate encoder versus UNet/scheduler discrepancies. Temporary wrappers preserve function signatures (including scheduler generator detection) and are removed even on exceptions. Only compact stage statistics are returned, not full tensors or weights.

## Local evidence

An isolated environment now matches the failed job's Torch2.5.1, torchvision0.20.1 and diffusers0.25.1. The smoke executes SHA256-verified custom UNet/VAE sources and the exact pinned pipeline source, using a small randomly initialized custom UNet, the native custom VAE architecture, and a tiny random CLIP model with a supplied prompt embedding. It downloads no pretrained model weights.

Both FP32 and BF16 produced maximum absolute difference **0.0** at every captured stage, including the shared-latent scheduler comparison. VAE RNG states and materialized prompt strides matched. The native VAE's rough skip context and differentiable decoder, checkpointed adapter gradients and FP32 LoRA fusion were also exercised. All25 relevant contract, publisher, lifecycle and PixArt regression tests passed.

This establishes local semantic equivalence for the tested untrained components. It does **not** establish equivalence for the full pretrained CUDA model at512x320 or prove that prompt layout caused the original failure. The old path also passed a local CPU reproduction; CPU success alone cannot settle a CUDA discrepancy.

## Smallest next GPU check

`scripts/difix_parity_job.sh` calls the training entry with `--parity-only`. It loads only the047/074 validation caches, pinned Difix and TAESD, performs the strict staged parity check and codec statistics, seals a separate `outputs/difix_parity_return`, then exits. It does not load training caches, download VGG weights, run quality selection or create an optimizer. Failure still exits nonzero with a summary and stage diagnostics. The original result directory is preserved.

Proposed new attempt: canonical `vast-run`, one attempt, no retries,24GB CUDA GPU, hourly ceiling$0.35 and total ceiling$0.10. No new rental has been launched as part of this CPU debugging work. The original experiment's one-paid-attempt allowance has already been consumed; a new diagnostic attempt requires a renewed instruction. Full training must not be relaunched before the parity-only CUDA check passes.
