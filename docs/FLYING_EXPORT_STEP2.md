# Updated Step2:12-scene paired flying-view dataset export

The user explicitly approved IMG0328 after the partial Step1 result. This
supersedes the earlier wait-before-export decision;it does not approve training.
Generate exactly10train/2val scenes from the existing split,never open or list
reserved test scenes,and stop for visual approval before Step3.

## Frozen selection and execution

Selection is frozen before any fit in `configs/flying_export_selection.json`.
Only existing train/val metadata and frame40previews were inspected. Tags describe
visual sampling,not official semantic ground truth. Scene IDs are never selected
or replaced based on later fit scores.

| Chunk | Train | Val | Intended diversity |
| --- | --- | --- | --- |
| 1 | 040,006,067 | 047 | Hills,day intersections,night avenue |
| 2 | 034,011,084,073 | — | Dusk hill,waterfront,multi-lane,night intersection |
| 3 | 027,024,099 | 074 | Hill,dusk/glare,avenue,night validation |

Each chunk has a **$2maximum rental budget**,aggregate **$6**,and **$0.35/hour
maximum**. The global Vast owner performs each canonical foreground job,CUDA/
transfer preflight,sync and exact destruction. A durable CPU campaign driver waits
for that terminal result,verifies the completed caches and destroyed instance,
publishes the chunk's summary/strips,then submits the next authorized chunk.
It never provisions via raw APIs,manages SSH,or polls instance readiness.
No concurrent chunk leases or automatic paid infrastructure retries are used.

Hard scene gates are held-out native PSNR>=22dB and minimum poseB lower-band raw
alpha>=0.85 across68targets. Scores22–24dB are explicitly flagged for visual
review;the stated hard cutoff is not silently raised to24. A failed hard gate,
runtime/integrity failure,unverified cleanup or budget violation stops later
chunks. No replacement scenes or negative-result retries are automatic.

The driver records each canonical run ID immediately. A file lock prevents two
campaign controllers. Resume reuses validated same-recipe completed scenes and
deducts recorded prior costs from both the chunk and aggregate limits;unknown
cost or an existing run not recorded destroyed prevents a duplicate submission.
It does not guarantee recovery of an unfinished fit after host loss. Four-scene
chunk returns and finalizer recovery reduce loss;no promise of zero lost work.

## Teacher and camera-only student pairing

Each rental downloads and SHA256-verifies the44.5GBpinned archive remotely once.
Extract only the current selected scene once using the verified native extractor;
remove native/processed/fitting scratch after its cache passes validation,and
delete the archive at chunk completion. Request120GBscratch to accommodate the
archive plus build environments,fitting and one scene at a time. No native source
archive or fitting checkpoint returns to the laptop.

For each scene,fit the pinned dynamic OmniRe model with all6cameras,800kLiDAR
initialization,near_randoms10000 (far_randoms100000unchanged),20000configured
iterations (the upstream inclusive loop can record20001updates),and the original
native held-out split. Render **poseB only**,back5.5m,height3.0m,pitch17deg,FOV75,
frames12–79 at640x384. Check native PSNR and raw alpha gates before any paired
feature export. Pinned Difix,timestep199,guidance0,seed42,cleans these renders at
640x384 with full native front images directly resized as references.

Student rough features use **only** current/past cameras,FP16 metric Small at
input392,and batched GPU RGB preprocessing. Pre-roll source frames2–11. At each
targett,infer one new six-camera depth batch,then reuse cached t−5and t−10RGB,
depth and calibration. Project all three groups into the same current full6DoF
poseB,and compose with strict priority **t>t−5>t−10**. The ten-frame pre-roll is
extra startup work;steady state has no additional depth inference versus Step1.
No LiDAR scale anchors or previous generated latent enter student features.

Apply one snapshot-based3x3pass:an uncovered pixel with at least4of8originally
valid neighbors receives their average. Do not iterate or use newly filled
neighbors. Preserve all original covered RGB values exactly. Eligible concave
hole boundaries can move by one pixel;large-hole interiors remain zero. This is
a local threshold rule,not a semantic guarantee about true3Docclusions.

Store **M=pinhole_closed_M** and a separate **observed_M** for the raw3timestamp
union. The former includes interpolated pixels;it must not be described as
entirely real source observation. Runtime checks verify exact current-covered
pixel identity. Historical stale objects and current projection seams remain
possible;neither priority nor averaging proves zero moving-object ghosting.

## Calibrated compact cache

Teacher rendering uses the external normalized world frame. Convert its target
pose back through the first native ego world pose and assert agreement with the
student's native-world poseB. Current native6DoF poses,intrinsics,timestamps and
target poses are stored. Each original native JPEG is decoded once per source
frame/camera,then resized directly to640x384for depth and256x160for camera TAESD;
the old224x140recovery-cache images are used only for selection previews,not export.

Save canonical target and post-close rough PNGs remotely at512x320and320x192.
The512x320pair uses a shared calibrated letterbox (512x307content,top6/bottom7),
with intrinsics updated for actual resize and padding. RGB uses Lanczos;masks use
nearest neighbor and stay binary. No target/rough alignment is silently stretched.

The frozen pinned TAESD encoder yields these FP16 cache fields for68frames:

| Field | Per-frame shape |
| --- | --- |
| target/rough latent512 | 4x40x64 |
| target/rough latent320 | 4x24x40 |
| Six native-source camera latents | 6x4x20x32 |
| M and observed_M | Binary512x320and320x192,bit-packed on width |

Compact gzip/safetensors also retains **lossless WebP paired RGB at both sizes**.
This preserves exact pixel/perceptual-loss and raw-rough evaluation targets for
later training instead of substituting codec-decoded target latents. Every RGB
roundtrip is pixel-checked;no lossy quantization is used to force the original
150–300MBestimate. Actual cache size is measured and reported and may be larger.
Only this critical cache,masks,metadata,receipts and inspection strips return.
No raw source JPEGs,native tables,model weights,optimizer or fit checkpoints are
downloaded. Public Git receives only compact receipts/metrics and strips,not the
dataset cache itself or private rental-access/machine metadata.

Each scene has a manifest binding compressed and uncompressed cache checksums,
metadata/quality/inspection hashes,and the frozen recipe. Loaders verify all
latent shapes/finiteness,frame/split identity,RBGpixel checksums,mask containment,
calibrations and rigid rotations. The dataset format never deserializes pickle.
Before archive download/fitting,actual-weight depth FP16 and TAESD shape/numerical
checks plus a lossless RGB codec check run in the paid rental.

## Reporting and stop

After each chunk,verify its artifact manifest,all completed scene caches,and
instance absence before publishing to
`docs/results/pandaset-flying-teacher-12scenes/`. Each strip uses12/35/55/75:
native front,3timestamp+pinhole rough,closed M,poseB Difix teacher. Report per-stage
hole fractions before/after each timestamp and closing,live-priority checks,
teacher PSNR/alpha,flags,actual artifact size and approximate rental costs.

Numerical passes are not human visual approval,real flying-camera ground truth,
or proof of real-time deployment. All12scenes require visual approval before
Step3. No Hybrid P2.5,style training or GCP action is launched by this campaign.

CPU reviewer checks:strict priority and immutable observed pixels;single-pass
neighbor fill with no large-hole flood;correct letterbox calibration;frozen split
composition;codec/latent/manifest corruption rejection;terminal cleanup checks;
per-chunk and aggregate accounting;public report contains no dataset/private data.

## First chunk and infrastructure recovery

Chunk 1 exported all four scenes and passed every numeric gate in 3 h 56 min, with estimated rental cost $0.9196. Native held-out PSNR was 26.438 (040), 24.844 (006), 30.124 (067), and 25.584 dB (047). Minimum raw lower-band alpha was at least 0.993575. Across the four scenes, mean whole-image holes decreased from 30.87% (single timestamp), to 14.60% (two), 8.38% (three), and 2.54% (after pinhole fill). Filled pixels are inferred colors, not additional observations; rough-view warping and seams remain visible. Native-view PSNR does not establish novel-view geometry correctness.

Chunk 2's first rental timed out during provider startup without running a workload. The runner verified its destruction and estimated cost at $0.0492. The campaign incorrectly required the status label `DESTROYED`, although the runner preserves `INFRA_FAILURE` alongside a destruction timestamp and verified absence. The controller now treats classification and cleanup separately, tests both status cases, and still refuses advance without canonical verified absence. One bounded infrastructure retry excludes the failed host and deducts the failed attempt from the original $2 chunk / $6 aggregate caps. The scientific recipe and completed caches are unchanged.

## Recovery after the slow scene 034 attempt

The replacement host's scene 034 fit completed all 20,001 updates in 4 h 42 min; the previous five-hour timeout covered the entire four-scene workload, and expired during post-fit work. No final weights were included in the old return allowlist, so that fit cannot be recovered from the destroyed rental. Logs alone are not a usable scene export. Both host and scene changed relative to Chunk 1; the data does not establish which caused the slowdown.

The revised execution excludes the startup-failed and slow hosts, limits CPU math pools to four threads, and measures actual fitting throughput after optimizer updates. At steps 1000, 2500, 5000, 10000 and 15000, a median of recent 100-update wall-time windows must be at most 0.25 s/update. Warmup is excluded. GPU utilization, clocks, power and temperature are diagnostic receipts, not claims of cause. Rejection is an engineering outcome; scenes and scientific gates are never replaced to obtain a pass.

A workload supervisor stops a teacher process group after ten minutes without optimizer receipts, or twenty minutes without preparation-phase progress. The eight-hour workload timeout is a backstop, subordinate to the runner's independent spending watchdog. It does not authorize unbounded billing. No cloud lifecycle polling is performed by the workload supervisor.

Immediately after a completed fit, one final reconstruction checkpoint and its configuration are compressed and checksummed inside the return directory. The shell finalizer also captures a final fit if evaluation was interrupted. On recovery, checksums and model/trainer settings must match; preprocessing is regenerated against current paths, then evaluation/rendering skips fitting. This supports final-model recovery, not exact resumption of a partial optimizer trajectory. A failed fit without a final checkpoint is not represented as recoverable. Once a paired cache fully verifies, its temporary recovery checkpoint is removed. No native archive, base model or environment is returned.

The user subsequently authorized realistic spending rather than a fixed total limit. Operational safeguards remain: no more than $2.50 for each next chunk attempt, $0.35/hour, and $8 estimated aggregate for this recovery campaign, including prior attempts. These are conservative stopping safeguards, not expected charges or a user-required lifetime ceiling. Additional paid attempts after an engineering failure require another explicit recovery decision. Chunk 1's four verified caches are retained unchanged. The new implementation recipe hash records the recovery changes; scene selection, 20,001 updates, teacher settings, student input recipe and quality thresholds remain fixed. Step 3 still requires visual approval of all twelve scenes.

The first guarded search found no eligible host under the temporarily tightened $0.30/hour ceiling; no offer was selected and no rental was created. The ceiling returned to the original $0.35/hour. Search rejection is recorded as zero cost only when canonical metadata confirms no selected offer and no created instance; uncertain creation still blocks retries.

Final local format verification reproduced the upstream NumPy-int64 checkpoint step. Recovery now allows precisely that scalar encoding while retaining restricted tensor loading; its checkpoint round-trip test uses the actual step type. A just-provisioned rental was cancelled before fitting when this compatibility gap was caught, with verified destruction and approximately $0.0057 rental cost.

## First guard runtime failure and corrected preflight

Run `vast-20261129T023145Z-31499-dc4f69` stopped at the first speed check because the diagnostic JSON payload contained the trainer's NumPy int64 step. This was our instrumentation error, not a measured speed rejection or a quality-gate result. The rental was verified destroyed; estimated cost $0.2060 and campaign spend $2.8265. No completed checkpoint or additional paired cache was produced.

The hook now normalizes the step to a Python int at entry. Regression tests invoke both passing and rejecting windows with np.arange/np.int64, matching the pinned trainer. A new preflight runs the actual guard in the trainer environment, tests both decisions and receipt serialization with synthetic timings, and must succeed before archive download. Synthetic timings validate instrumentation only, not GPU performance. Source/model settings and quality gates remain fixed.

The failed run's first 500 fitting updates took about 28 seconds after the initial warmup, versus about 193 seconds on the earlier slow attempt. This supports improvement from the new host and thread settings together, without isolating either cause or proving later-stage speed.

## Chunk 2 completed; retry scope is Chunk 3 only

Run `vast-20261129T041637Z-33412-c51bf1` successfully exported scenes 034, 011, 084 and 073 in about 4 h 5 min for $1.0703 estimated rental cost. Scene 034 fit in 2418 s (40.3 min), and its step-15000 throughput receipt measured 0.126 s/update. All four passed the fixed numeric gates. Scene 084 scored 23.209 dB and retains the predeclared <24 dB visual-review flag; its hard gate remains 22 dB. Eight verified scenes are now preserved.

Chunk 3 began automatically but setup could not connect to Ubuntu package servers over HTTP port 80. No fitting or paired export started. Its rental was verified destroyed for $0.0371; aggregate recorded rental estimate is $3.9339. The runner's ARTIFACT_FAILED label accompanied setup exit code 100 and no workload artifacts; the primary cause in the log is package-network failure, not a scene quality result.

Only Chunk 3 is retried. Disposable-container setup now rewrites official Ubuntu source URIs to HTTPS, preserving suites, components, signing keys and signature verification. A bounded probe of signed release endpoints runs before Python environments or models are prepared. APT connection timeouts and retries are bounded. Source-rewrite tests and a live HTTPS probe passed locally; remote connectivity must still pass on the rented machine. Chunks 1 and 2 are never refitted by this retry.

## Chunk 3 capacity failures after the HTTPS correction

The next rental entered a provider terminal startup state before setup, and was verified destroyed after approximately one minute ($0.0058). The one bounded replacement request then received HTTP 400 `no_such_ask`: the selected offer was no longer available. Canonical metadata records no instance creation, so that rejected request costs zero. Neither attempt ran a scene workload. Eight verified scenes remain intact, estimated aggregate rental spend is $3.9397, and the campaign is waiting for another capacity decision with no active rental. A definitive expired-offer rejection is distinguished from an ambiguous create-request timeout; the latter still blocks resubmission until reconciled.
