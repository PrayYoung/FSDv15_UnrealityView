# Difix flying-view refiner: frozen protocol

The IMG0338/0339 plan tests whether the pinned image restoration model can refine the existing twelve PandaSet flying caches more effectively than the preserved PixArt pilots. No native archive, reserved test scene, style training or orbit training is involved. Frozen baselines are PixArt v1 `0c2dfb5` and v2 `ff9562c`; neither result directory nor private adapter is overwritten.

## Exact model contract

`configs/difix_taesd_contract.json` records the SHA256 fingerprints of the model configuration and executable custom code at `nvidia/difix_ref@d4830559772a5795c9d136302c5b197d6418d3fb`. The verified upstream pipeline is pinned separately in `configs/difix_runtime_pins.json`. The isolated runtime uses diffusers0.25.1, Torch2.5.1/cu118 and the existing working Difix setup, without changing the project's PixArt runtime.

Difix uses epsilon prediction and the actual DDPM scheduler at timestep199, without adding diffusion noise to the rough input. Its transformer joins adjacent two-view entries: training explicitly interleaves target0/reference0, target1/reference1. The native KL VAE scales by0.18215 and has four trained decoder skip convolutions plus a frozen pretrained decoder adapter. Decoder skip features always come from the rough input; encoding teacher or reference images cannot replace them.

The cached prompt is `remove degradation`. Front camera latents are decoded by the pinned TAESD, resized to512x307 and padded to512x320 (active rows6:313). Each codec encodes reference and clean-target latents once into CPU RAM. Production uses KL posterior mode for deterministic cached references. The upstream pipeline uses posterior sampling: the parity test separately supplies identical sampled native latents/generator state and requires maximum absolute post-scheduler target-latent difference below0.001. This verifies the differentiable UNet/scheduler path; it does not claim that posterior mode and sampling are identical.

## Gates before optimization

The run records latent channel means/std and rough RGB roundtrip PSNR for both codecs. It compares native-VAE and TAESD zero-shot outputs on the fixed16 validation frames, saves both eight-row comparison strips, and measures warmed BF16 batch1 CUDA latency. Reference and prompt encoding are excluded. The timing inputs are preloaded on CUDA; disk loading and host transfers are excluded.

TAESD must be finite, achieve at least17dB and lose no more than2.5dB relative to native VAE. A gap above2.5dB allows native fallback only if native output is finite, at least17dB and native encode/UNet/decode median latency is at most80ms. Otherwise the attempt stops with diagnostics and zero optimizer updates. The output labels explicitly state the selected codec. Thresholds are not changed after seeing results.

## Training and validation

The selected codec and base UNet are frozen. New rank16/alpha32 LoRA targets all attention q/k/v/out and FF projections. A zero-initialized2-channel3x3 mask convolution adds to target conv_in features; reference features receive exactly zero mask contribution. Step0 must preserve the baseline. Pixel holes occur with probability0.30, evenly split between bottom-center ego boxes and random boxes, setting RGB to black before encoding and updating both mask channels. Reference latents are dropped with probability0.15.

Three real CUDA optimizer preflight updates use batch4 x accumulation4, finite/nonzero LoRA-B and mask gradients, then pristine adapters, optimizer and RNG are restored. Measured throughput must plausibly fit the fixed cost cap, including setup/evaluation headroom. The run then uses1500updates, AdamW1e-4/weight_decay0.01,100warmup, cosine floor1e-5, clip1, EMA0.992. Loss is0.5PseudoHuber(c0.1)+2Charbonnier(eps0.001)+0.8channel-normalizedVGG16. Image losses crop to rows6:313; decoded RGB is clamped to[-0.25,1.25], with VGG internally clamping to[0,1].

EMA validation runs at0,150,...1500 on the same fixed16frames. Minimum VGG selects the best adapter, including the untouched step0 candidate if finetuning never improves it. Full final validation covers all136frames from047/074: trained with/drop reference, both zero-shot codecs, raw rough and TAESD codec. Both PixArt baselines are included from their frozen reports. Metrics include active PSNR/VGG/Sobel, M1/M0/actually-observed PSNR/L1, and temporal delta/residual L1. This is teacher-relative validation, not real novel-view ground truth or an independent test.

All zero-shot comparisons finish before merging LoRA into base weights. CPU FP32 fusion equivalence is tested separately; BF16 rounding differences and warmed UNet/codec component timings are reported. The return includes four-frame panels and two68-frame10Hz GIFs. Best weights and prompt embedding remain private; Git receives reports and media only.

## Execution and transfer

One canonical `vast-run` attempt, no automatic infrastructure/workload retry, maximum$1.50 and$0.35/hour,24GB GPU. The runner owns provisioning, monitoring, verified artifact sync and destruction. No manual SSH or instance polling. Upload uses only source/configuration, two baseline metric files and existing compact caches (549,583,822bytes); models download directly on the remote GPU. The returned folder is sealed with SHA256 checksums. The local CPU publisher verifies checkpoint shapes, best-step selection, complete validation/media and unchanged prior baselines before publishing into `docs/results/pandaset-difix-taesd-flying-512/`.

Local checks: six contract unit tests plus preserved PixArt tests; isolated execution of the exact custom UNet (including checkpointed backward and FP32 fusion) and native custom VAE (rough skip preservation and differentiable decode). CUDA parity, quality and latency are measured remotely before training.

## Pre-experiment critic review

Potential confounders remain: this bundles a different restoration backbone, reference interface and codec; it cannot attribute quality changes to one component alone. Native fallback sacrifices the tiny-codec objective and is labeled accordingly. Finetuning and checkpoint selection use two validation scenes, so generalization is unresolved. The tiny codec may be incompatible with the native VAE's trained skip path; the frozen zero-shot gates specifically test that risk. A scientific gate failure is a retained result and does not authorize another paid attempt.

## Parity debugging follow-up

The first attempt failed the unchanged parity gate before training. [Investigation](results/pandaset-difix-taesd-flying-512/DEBUGGING.md) distinguishes confirmed local checks from the still-unverified CUDA correction. The optional `--parity-only` entry point accepts only the validation caches and skips VGG/training; its separate job script does not resubmit the original training attempt.
