# Hybrid P2.5 v2: timestep200 polishing

The user adopted IMG0336/IMG0337 as a replacement next-experiment plan. This is a
new pilot, not a repeat of v1. Preserve every file in
`docs/results/pandaset-hybrid-p25-flying-512/` and its privately retained adapter
from result commit0c2dfb5. Reuse exactly the same twelve verified compact caches,
ten training scenes and validation047/074, frames12–79, active rows6:313. No test
scene, native archive, teacher refit, style job, orbit job or corporate GCP action.

V1 improved holes and teacher-relative scores but retained visible softness,
triangular seams and warped objects. The screenshot's proposed explanations are
hypotheses. A0.1 output head does scale an upstream gradient by0.1, but AdamW
normalization means this alone does not establish ten-times-smaller parameter
updates. Changing timestep, mixing, output parameterization, rank, LR and duration
together cannot identify one causal root cause.

Load LCMScheduler from the exact existing PixArt-LCM revision, subfolder scheduler.
Assert epsilon prediction. Derive alpha_bar from alphas_cumprod[200], then
a=sqrt(alpha_bar),b=sqrt(1-alpha_bar). The locally verified pinned configuration
gives alpha_bar0.65634703636,a0.81015247723,b0.58621921125. Record actual runtime
constants, revision, timestep and prediction type in run_config.json. The small
reference JSON is the normalized configuration loaded from that pinned revision;
the remote run still loads its own scheduler from the pinned repository.

Use z_in=M*(a*rough+b*eps)+(1-M)*eps at t200. Only the conditioning copy receives
train-time rough jitter: conditions=cat((rough+noise)*M,M,observed), where per-example
noise std is uniform[0,0.06]. Jitter never changes z_in or the clean target. At
evaluation the copy is clean. The target is still40×64latent pixels/640tokens,
plus960camera tokens, ego-local four-band Plücker rays, zero initial role/ray
adapters, learned null caption and zero-initialized6→1152,stride2 conditioning.
The same0.30hole augmentation zeros both M and observed masks; camera dropout0.10.

There is no res_head or separate rough output skip. Unpatchify the raw backbone
output dynamically, take its first four channels as predicted epsilon, and return
(z_in.float()-b*epsilon.float())/a. This contains the noisy input as required by
epsilon parameterization; “no skip” means no extra hard-coded rough residual path.
The covered branch uses the scheduler's noise level; the requested hole branch
intentionally retains unit noise. Do not claim every input is a native pretrained
sample distribution or that this matches every LCMScheduler boundary operation.

Train rank32/alpha64 LoRA on the same six attn1/FF projections in all28blocks, plus
proj_out,adaln_single,scale_shift_table,cond_embed,ray_mlp,role_emb,null_caption.
Freeze other backbone weights and TAESD. Use3000updates,4×4effectivebatch16,BF16,
AdamW lr2e-4,wd0.01,150-update linear warmup, cosine to1e-5 floor,grad clip1.0,
EMA0.992,gradient checkpointing and enabled SDPA backends. Preserve the exact clean
0.5PseudoHuber(c0.1)+2Charbonnier(eps0.001)+0.8normalizedVGG16 loss, with RGB/VGG
restricted to active rows and training decode clamp[-0.25,1.25]. No Sobel training
term or discriminator. V1's default code path and LR schedule remain available.

Before any optimizer step, verify zero effective LoRA/conditioning deltas and
evaluate pristine v2 on the same fixed16validation frames. Save step0_sanity.json;
require finite latents/decoded outputs and mean PSNR>=15dB. This is a gross sanity
gate, not proof that latent scaling, sign or image quality are universally correct.
Failure stops this paid attempt without tuning the threshold.

Then run three actual effective-batch16 CUDA updates. Require finite losses and
nonzero finite LoRA-B gradients across all28blocks and cond_embed.weight. Record
unclipped gradient norms, peak VRAM and update timings. Check conservative budget
feasibility, restore pristine adapters and reset optimizer/RNG before update1.
These three updates do not count toward the3000 schedule.

Validate EMA every250updates on the fixed16frames and select minimum validation
VGG, including an early peak. Evaluate the best EMA with the unchanged136-frame
protocol: raw rough, rough codec, target codec,with-six-camera,drop-all-camera,
fresh noise; full active and covered/hole/truly observed metrics; fixed/fresh
temporal metrics; measured fused model and model+decode latency and BF16 fusion
differences. Preserve both512×320panels and68-frame fixed-noise GIFs. Front panels
remain honestly labeled cached inspection previews, not native full-resolution
JPEGs. Scores are teacher-relative; the two validation scenes are not independent
test data because they also select the checkpoint.

Publish only to `docs/results/pandaset-hybrid-p25-flying-512-v2/`. The table directly
compares raw rough,v1(0c2dfb5),v2,v2drop-all-camera,andTAESDcodec, importing v1's
frozen measured results rather than rerunning it. Verify raw-baseline agreement
and all v1 file hashes before publishing. Retain one best adapter privately;
return no base models, environments, native archives or dataset caches.

One paid Vast attempt, max_cost_usd2.00,hourly ceiling0.35,RTX3090or suitable24GB
CUDA>=12.4. The canonical runner owns provisioning, return verification and
destruction. No automatic research or engineering retry. The CPU postprocessor
verifies best-step selection, all12validation checkpoints, finite adapter tensors,
media and destruction before publishing. Negative quality results are retained.
Stop after reporting for review; do not launch styles or orbit work.
