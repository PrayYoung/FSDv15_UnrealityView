# Hybrid P2.5: 512×320 flying-view pilot

The user requested implementation and training using IMG0334/IMG0335. Those
attachments supersede the earlier 320×192 / 4000-update plan. They declare all
12 scenes visually approved, including flagged scenes084 and099. This is recorded
as **user-declared approval**, not a new claim of independent visual verification.
The quoted corporate GCP side question authorizes no action.

Use only the twelve verified local compact caches: ten training scenes and
validation047(day),074(night), frames12–79. Each cache is loaded through
`load_scene(recipe_hash=None,verify_rgb=True)`; differing implementation hashes
across export chunks are retained. No reserved test scenes or native archive are
opened. Lossless target and rough RGB are512×320, with active rows6:313. Camera
latents are6×4×20×32 from native JPEGs resized to256×160.

For every frame, derive world-from-ego from front_camera(index0): rotation is
front rotation times CV_TO_FLU transpose; translation is the front camera origin.
Transform all camera and target poses into that local frame before computing
four-band Plücker rays. Camera image sizes are(height160,width256), target sizes
(height320,width512); patch grids are10×16 per camera and20×32 for the target.
The front-origin ego convention follows the attached formula; it is not a claim
that camera origin equals the vehicle's physical reference point.

The pinned frozen PixArt-LCM611M backbone receives640target+960camera tokens.
The target latent is40×64. Area pooling produces fractional latent M and
observed_M. With probability0.30, a rectangular latent hole is removed from both
masks: half bottom-center, half random. The **same augmented mask** gates target
input and residual skip. Additive Gaussian rough-input noise has independently
sampled per-example std in[0,0.06], multiplied by the mask; it never alters the
skip or clean target. Single-camera latent dropout probability is0.10.

Input is rough*M_aug + input_noise*M_aug + eps*(1-M_aug). A zero-initialized
Conv2d(6,1152,kernel2,stride2) embeds eps*(1-M_aug),M_aug,observed_aug. Seven role
embeddings and the final ray-MLP layer start at zero. The single null caption is
learned. The output is rough*M_aug + res_head(dit_out), with a4→4 head initialized
to0.1identity and zero bias. **dit_out means the first four raw unpatchified
backbone output channels**, not a scheduler sample. This explicit residual
initialization allows immediate upstream gradients; it does not make holes
exactly zero or guarantee sharp pixels before training.

Rank16/alpha32 LoRA targets q,k,v,out in attn1 and both FF projections in all
28blocks. proj_out,adaln_single,scale_shift_table,conditioning/residual/ray/role
parameters and null_caption are trainable. The remaining backbone and TAESD stay
frozen. Use t999, resolution[320,512], aspect320/512, BF16 autocast, gradient
checkpointing, and Flash/efficient/math SDPA enabled.

Train2000updates, batch4×accumulation4, AdamW lr1e-4,weight_decay0.02,150-update
linear warmup followed by cosine, grad clip1.0, EMA0.992. The clean loss is
0.5PseudoHuber(c0.1) +2Charbonnier(eps0.001) +0.8channel-normalizedVGG16.
Latent loss uses the complete latent; image losses use active rows6:313 only.
Decode training clamp[-0.25,1.25]; VGG clamps internally to[0,1]. No Sobel training
term or adversarial discriminator.

Before training, run three **actual effective-batch16 optimizer updates**, check
finite loss/gradients and all28blocks' LoRA-B gradients, and record peak VRAM and
update timings. Restore pristine adapters, reset optimizer/RNG, and exclude these
three updates from the2000 schedule. A conservative throughput estimate can stop
an infeasible job before the long run. This is a numerical/API/resource check,
not evidence of model quality. One paid attempt only, at most$1.50 and$0.35/hour;
the canonical Vast runner owns spending enforcement, return sync and destruction.

At250-update intervals evaluate EMA on sixteen fixed validation frames:
12,22,32,42,52,62,72,79 in each scene. Log training VGG,validation VGG and PSNR;
retain the minimum-validation-VGG EMA, including an early peak. No automatic
research retry is triggered by undesirable scores. Only the best adapter is
returned, not base models, training data, environments or every checkpoint.

Evaluate all136validation frames with the selected EMA, fused LoRA, against the
generated teacher and raw rough baseline. Report active-frame PSNR,VGG,Sobel;
M=1 covered and M=0 hole PSNR/L1, plus truly observed-mask metrics separately.
Post-fill M includes inferred colors, not just actual observations. Report a
TAESD target reconstruction reference and a rough-latent codec baseline.
Drop-all-camera ablation keeps rays and rough input unchanged; it tests camera
tokens' incremental contribution. Fixed/fresh noise temporal metrics are
frame_delta_l1 and motion_residual_l1 relative to teacher deltas.

The selected checkpoint has seen the fixed16-frame validation subset; evaluation
on the same two scenes is **validation, not an independent test**. Scores are
relative to generative3DGS+Difix targets, not real novel-view ground truth. A codec
reference is not a guaranteed mathematical upper bound on image metrics.

Measure batch1 warmed CUDA-event fused-model and model+TAESD-decode latency;
exclude JPEG/camera encoding/depth/projection/IO/network. Do not claim full-system
FPS. Save512×320 comparison panels at12/35/55/75 and two68-frame fixed-noise GIFs.
Native-front panel pixels come from320×192 inspection previews with calibrated
letterboxing on enlargement; full native JPEGs are absent from compact caches.

Publish compact reports/media under
`docs/results/pandaset-hybrid-p25-flying-512/`; keep best_val_ema.safetensors only
in the private local runner return. Verify manifests, checkpoint shapes/finite
tensors, selected step, media resolution/duration and rental destruction before
accepting execution as complete. Scientific assessment compares both validation
scenes' full-frame VGG and hole L1 against raw rough and separately reports camera
ablation. Success is not assumed; worse scores are a valid research result.
Stop after reporting. No style or orbit training is authorized by this request.
