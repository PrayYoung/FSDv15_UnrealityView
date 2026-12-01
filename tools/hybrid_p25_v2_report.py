"""Publish v2 only; preserve the frozen v1 result folder byte-for-byte."""
import hashlib,json,shutil,subprocess
from pathlib import Path
from unrealityview.data.cache import atomic_json


def verify_v1(repo,expected):
    for name,digest in expected.items():
        if hashlib.sha256((Path(repo)/name).read_bytes()).hexdigest()!=digest:raise ValueError('Frozen v1 baseline changed: '+name)


def publish_v2(repo,root,state,verification):
    repo=Path(repo);root=Path(root);verify_v1(repo,state['baseline_files'])
    relative=Path('docs/results/pandaset-hybrid-p25-flying-512-v2');out=repo/relative;out.mkdir(parents=True,exist_ok=True)
    names=('summary.json','evaluation.json','training_curve.json','validation_curve.json','best_checkpoint.json','cuda_preflight.json','step0_sanity.json','parameters.json','run_config.json','val_047_comparison.png','val_074_comparison.png','val_047_day_hybrid.gif','val_074_night_hybrid.gif')
    for name in names:
        if (root/name).is_file():shutil.copy2(root/name,out/name)
    receipt={k:state.get(k) for k in ('run_id','source_commit','classification','approx_cost_usd','destroyed_verified')};receipt.update(verification=verification,baseline_result_commit='0c2dfb54d61053eed2856e65f5b474d72fba43c0',v1_files_unchanged=True);atomic_json(out/'execution.json',receipt)
    lines=['# Hybrid P2.5 v2: timestep200 polishing','',f"Outcome: **{state['classification']}**; completed3000-updatepilot: **{verification.get('complete',False)}**. Best adapter stays in the private runner return, outside Git.",'', 'V2 uses the pinned epsilon scheduler at timestep200, scheduler-scaled rough/noise input, a clean rough/mask conditioning adapter, rank32LoRA and a native one-step clean-latent estimate. It has no separate rough output skip or res_head. This bundled experiment does not isolate one cause of v1 blur.','']
    if (root/'step0_sanity.json').exists():
        sanity=json.loads((root/'step0_sanity.json').read_text());lines += [f"Step0 sanity gate: **{sanity.get('passed',False)}**; PSNR={sanity.get('step0_val_psnr','unavailable')}. This rejects gross failures; it does not prove exact latent semantics or image quality.",'']
    if (root/'evaluation.json').exists():
        current=json.loads((root/'evaluation.json').read_text());prior=json.loads((repo/'docs/results/pandaset-hybrid-p25-flying-512/evaluation.json').read_text());old={r['sequence']:r for r in prior['scene_reports']}
        table=[];lines+=['| Scene | Method | PSNR dB | VGG | Hole L1 |','| --- | --- | ---: | ---: | ---: |']
        for scene in current['scene_reports']:
            previous=old[scene['sequence']]
            if abs(previous['variants']['raw_rough']['psnr_db']-scene['variants']['raw_rough']['psnr_db'])>.001:raise ValueError('Raw baseline mismatch;v1/v2 comparison not matched')
            for label,metric in [('raw_rough',scene['variants']['raw_rough']),('v1 (0c2dfb5)',previous['variants']['with_6_cams']),('v2',scene['variants']['with_6_cams']),('v2 drop_all_6_cams',scene['variants']['drop_all_6_cams']),('taesd_codec',scene['variants']['taesd_codec'])]:
                hole=metric['holes_M0']['l1'];lines.append(f"| {scene['sequence']} | {label} | {metric['psnr_db']:.3f} | {metric['vgg_distance']:.5f} | {hole if hole is not None else 'empty'} |")
                table.append(dict(sequence=scene['sequence'],method=label,metrics=metric))
        atomic_json(out/'v1_v2_comparison.json',dict(rows=table,baseline_result_commit=receipt['baseline_result_commit'],same_validation_frames=True,v1_rerun=False))
        lines+=['','Targets are generated3DGS+Difix views, not real novel-view ground truth. Both versions selected checkpoints using the same two validation scenes; these are not independent test scores. M includes filled pixels; truly observed metrics are separate. Fused model+decode latency excludes the explicit front end and camera encoding.','']
    for seq,tag in (('047','day'),('074','night')):
        if (out/f'val_{seq}_comparison.png').exists():lines += [f'![v2 validation{seq} comparison](val_{seq}_comparison.png)','']
        if (out/f'val_{seq}_{tag}_hybrid.gif').exists():lines += [f'![v2 validation{seq} fixed noise](val_{seq}_{tag}_hybrid.gif)','']
    lines+=['Native-front panels retain cached inspection previews; no native archives or reserved scenes were opened. No style or orbit training was launched.','', '[Frozen v2 protocol](../../HYBRID_P25_V2.md) · [Preserved v1](../pandaset-hybrid-p25-flying-512/README.md)','']
    (out/'README.md').write_text('\n'.join(lines));verify_v1(repo,state['baseline_files'])
    if subprocess.check_output(['git','-C',str(repo),'branch','--show-current'],text=True).strip()!='main':raise RuntimeError('Automatic report publishing requires main')
    subprocess.run(['git','-C',str(repo),'add',str(relative)],check=True)
    if subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet','--',str(relative)]).returncode:
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish Hybrid P2.5 v2 polishing pilot results','--',str(relative)],check=True)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=52428800','push','origin','main'],check=True,timeout=120)
