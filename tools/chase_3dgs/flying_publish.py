"""Publish only compact reports/strips, never the dataset cache or private state."""
import json,shutil,subprocess
from pathlib import Path
from unrealityview.data.cache import atomic_json


def publish(repo,campaign):
    repo=Path(repo);relative=Path('docs/results/pandaset-flying-teacher-12scenes');out=repo/relative;out.mkdir(parents=True,exist_ok=True)
    selection=json.loads((Path(campaign['template_root'])/'configs/flying_export_selection.json').read_text())
    atomic_json(out/'selection.json',selection)
    rows=[];executions=[]
    for chunk in campaign['chunks']:
        if not chunk.get('result_dir'):continue
        root=Path(chunk['result_dir']);summary_path=root/'chunk_summary.json'
        if summary_path.exists():
            summary=json.loads(summary_path.read_text())
            for scene in summary['scenes']:
                seq=scene['sequence'];source=root/'scenes'/seq;public=out/'scenes'/seq;public.mkdir(parents=True,exist_ok=True)
                strip=source/'inspection.png'
                if not strip.exists():strip=source/'raw_inspection.png'
                if strip.exists():shutil.copy2(strip,public/'inspection.png')
                row={k:scene[k] for k in ('sequence','split','tags','complete')};row['chunk']=chunk['id'];row['quality']=scene.get('quality');row['cache_bytes']=scene.get('cache_bytes',0);row['recipe_hash']=summary.get('recipe_hash')
                if (source/'manifest.json').exists():
                    receipt=json.loads((source/'manifest.json').read_text());atomic_json(public/'cache_receipt.json',receipt)
                if (source/'feature_metrics.json').exists():
                    features=json.loads((source/'feature_metrics.json').read_text());frames=features['frames']
                    row['holes_mean']={stage:{band:sum(f[stage][band] for f in frames)/len(frames) for band in ('whole','lower_band')} for stage in ('single','two_timestamp','three_timestamp','pinhole_closed')}
                    row['all_live_identity_checks_passed']=features['all_live_identity_checks_passed']
                    atomic_json(public/'feature_summary.json',dict(holes=row['holes_mean'],live_identity_verified=row['all_live_identity_checks_passed'],depth_forward_calls=features['depth_forward_calls'],target_frames=68,preroll_frames=10,depth_input_size=392))
                atomic_json(public/'quality.json',scene.get('quality',{}));rows.append(row)
        executions.append(dict(chunk=chunk['id'],state=chunk['state'],attempts=[{k:a.get(k) for k in ('run_id','classification','approx_cost_usd','destroyed_verified','source_commit')} for a in chunk.get('attempts',[])]))
    report=dict(schema='unrealityview.flying.export.report.v1',source_commit=campaign['source_commit'],recipe_hash=campaign['recipe_hash'],planned_scenes=12,completed_scenes=sum(r['complete'] for r in rows),planned_train_val=[10,2],scenes=rows,chunks=executions,total_estimated_rental_cost_usd=sum(float(a.get('approx_cost_usd') or 0) for c in campaign['chunks'] for a in c.get('attempts',[])),maximum_total_budget_usd=campaign.get('max_total_budget_usd',6),reported_cost_is_provider_invoice=False,visual_approval=False,training_launched=False,dataset_cache_in_git=False)
    atomic_json(out/'summary.json',report)
    lines=['# PandaSet flying teacher / paired explicit3D export','',f"**{report['completed_scenes']}/12 scenes exported.** Three resumable four-scene chunks;10train/2val from the existing split. No reserved scene is opened or listed. Training remains gated by visual approval of all scenes.",'','| Chunk | Scene | Split | Native PSNR | Ground alpha min | Status |','| --- | --- | --- | ---: | ---: | --- |']
    for row in rows:
        q=row.get('quality') or {};status='exported' if row['complete'] else 'incomplete / gated'
        if q.get('flag_psnr_below24'):status+=';PSNR<24 review flag'
        label=f"[{row['sequence']}](scenes/{row['sequence']}/inspection.png)" if (out/'scenes'/row['sequence']/'inspection.png').exists() else row['sequence']
        lines.append(f"| {row['chunk']} | {label} | {row['split']} | {q.get('heldout_psnr_db',0):.3f} | {q.get('ground_alpha_min',0):.4f} | {status} |")
    lines+=['','Pose B teacher uses six cameras, 800k LiDAR initialization, near_randoms=10000 and 20000 configured iterations. Held-out native PSNR must be >=22 dB (flag <24), and minimum lower-band raw alpha >=0.85. Difix runs at 640x384 with native front references. Numerical pass does not establish correct novel geometry.','', 'The student frontend uses FP16 metric Small at 392, causal t>t-5>t-10 projection and one-pass pinhole fill. M includes inferred fills; observed_M records actual projection coverage. Current-covered identity does not establish universal ghost rejection.','', 'Caches contain paired lossless RGB and FP16 TAESD latents at 512x320 and 320x192, binary masks, native-JPEG camera features and full calibration/timestamps. Shared letterboxing preserves paired alignment.','', 'Only reports, receipts and inspection strips are in Git. Compact dataset caches stay in private runner returns. After the timeout failure, one final reconstruction checkpoint may also return for a scene whose export failed; it is retained only until that scene has a verified cache. Native archives, base models and environments are not downloaded. Each scene records its own implementation recipe hash; recovery/throughput safeguards changed after Chunk 1, while selection, model settings and quality gates stayed fixed.','',f"Estimated rental cost recorded so far: **${report['total_estimated_rental_cost_usd']:.4f}**. The current operational aggregate safeguard is ${report['maximum_total_budget_usd']:.2f}; attempt/chunk allowances are recorded in campaign receipts. These estimates are not provider invoices. Every rental must be verified destroyed before advancing.",'','[Frozen protocol](../../FLYING_EXPORT_STEP2.md) · [Full summary](summary.json) · [Selection](selection.json)','']
    for row in rows:
        if (out/'scenes'/row['sequence']/'inspection.png').exists():lines += [f"![Scene {row['sequence']}:front,3-ts rough,M,teacher](scenes/{row['sequence']}/inspection.png)",'']
    (out/'README.md').write_text('\n'.join(lines))
    branch=subprocess.check_output(['git','-C',str(repo),'branch','--show-current'],text=True).strip()
    if branch!='main':raise RuntimeError('Refusing automatic report commit on a changed branch')
    subprocess.run(['git','-C',str(repo),'add',str(relative)],check=True,timeout=30)
    diff=subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet','--',str(relative)])
    if diff.returncode:
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m',f"Publish flying export progress: {report['completed_scenes']}/12 scenes",'--',str(relative)],check=True,timeout=60)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=52428800','push','origin','main'],check=True,timeout=120)
    return subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
