"""Single canonical Vast attempt, validated critical returns and isolated report."""
import argparse,fcntl,hashlib,json,os,re,shutil,subprocess,sys
from datetime import datetime,timezone
from pathlib import Path
import torch
from PIL import Image
from safetensors.torch import load_file
from unrealityview.data.cache import atomic_json
from tools.chase_3dgs.flying_campaign import terminal_receipt
from tools.remote_runner.artifact_sync import validate_return
from tools.hybrid_p25_v2_report import verify_v1

RESULT=Path('docs/results/pandaset-difix-taesd-flying-512')
RETURN='outputs/difix_taesd_return'


def verify(root,classification,expected_steps=1500,validation_interval=150):
    if not (root/'artifact_manifest.json').is_file():raise ValueError('Missing sealed return manifest')
    validate_return(root);report=dict(complete=False,classification=classification)
    summary=json.loads((root/'summary.json').read_text()) if (root/'summary.json').exists() else {}
    sanity=json.loads((root/'step_sanity.json').read_text()) if (root/'step_sanity.json').exists() else {}
    if summary.get('status')=='stopped_at_compatibility_gate':
        if sanity.get('passed') or summary['completed_updates']!=0:raise ValueError('Gate stop receipt inconsistent')
        report.update(scientific_gate_stop=True,optimizer_updates=0)
    weight=root/'best_val_ema.safetensors'
    if weight.exists():
        shapes=json.loads((root/'parameters.json').read_text())['shapes'];state=load_file(str(weight))
        if set(state)!=set(shapes) or any(list(v.shape)!=shapes[k] or not torch.isfinite(v).all() for k,v in state.items()):raise ValueError('Checkpoint contract')
        curve=json.loads((root/'validation_curve.json').read_text());best=json.loads((root/'best_checkpoint.json').read_text())
        if best['step']!=min(curve,key=lambda r:r['val_vgg'])['step']:raise ValueError('Best checkpoint selection')
        report.update(checkpoint_verified=True,checkpoint_bytes=weight.stat().st_size,best_step=best['step'])
    if summary.get('status')=='completed':
        if classification!='SUCCESS' or not sanity['passed'] or not sanity['parity']['passed'] or not report.get('checkpoint_verified'):raise ValueError('Incomplete success contract')
        if [r['step'] for r in curve]!=list(range(0,expected_steps+1,validation_interval)) or summary['completed_updates']!=expected_steps:raise ValueError('Validation schedule')
        evaluation=json.loads((root/'evaluation.json').read_text())
        if {r['sequence'] for r in evaluation['scene_reports']}!={'047','074'} or any(r['frames']!=68 for r in evaluation['scene_reports']):raise ValueError('Final validation scenes')
        for identity,tag in (('047','day'),('074','night')):
            with Image.open(root/f'val_{identity}_comparison.png') as im:
                if im.size!=(2560,1376):raise ValueError('Panel shape')
                im.verify()
            with Image.open(root/f'val_{identity}_{tag}_difix.gif') as im:
                if im.size!=(512,320):raise ValueError('GIF shape')
                duration=0
                for i in range(im.n_frames):im.seek(i);duration+=im.info.get('duration',0)
                if duration!=6800:raise ValueError('GIF duration')
        report.update(complete=True,validation_frames=136)
    return report


def publish(repo,root,state,verification):
    repo=Path(repo);verify_v1(repo,state['baseline_files']);relative=Path(state.get('result_relative_path',str(RESULT)));out=repo/relative;out.mkdir(parents=True,exist_ok=True)
    allow=('summary.json','evaluation.json','training_curve.json','validation_curve.json','best_checkpoint.json','cuda_preflight.json','step_sanity.json','parameters.json','run_config.json','data_receipt.json','resume_receipt.json','step0_val_047.png','step0_val_074.png','val_047_comparison.png','val_074_comparison.png','val_047_day_difix.gif','val_074_night_difix.gif','progression_val_047.png','progression_val_074.png')
    for name in allow:
        if (root/name).is_file():shutil.copy2(root/name,out/name)
    receipt={k:state.get(k) for k in ('run_id','source_commit','classification','approx_cost_usd','destroyed_verified','resumed_from_step','resume_checkpoint_sha256','backend')};receipt['verification']=verification;atomic_json(out/'execution.json',receipt)
    lines=['# Difix refiner with a TAESD compatibility gate','',f"Execution: **{state['classification']}**. Full training completed: **{verification.get('complete',False)}**. Prior PixArt result folders remain unchanged. Weights and prompt embeddings stay private.",'']
    if (root/'step_sanity.json').exists():
        sanity=json.loads((root/'step_sanity.json').read_text());gate_label='Pipeline parity' if sanity.get('gate_type')=='pipeline_parity_only' else 'Compatibility';lines += [f"Selected codec: `{sanity.get('selected_codec')}`. {gate_label} gate passed: **{sanity.get('passed',False)}**.",'']
        if sanity.get('zero_shot'):
            lines += ['| Zero-shot codec | Fixed16 PSNR dB | Fixed16 VGG | Warmed batch1 ms |','| --- | ---: | ---: | ---: |']
            for key,row in sanity['zero_shot'].items():lines.append(f"| {key} | {row['psnr']:.3f} | {row['vgg']:.5f} | {sanity['latency'][key]['median_ms']:.2f} |")
            lines += ['','A failed quality/compatibility/latency gate is a scientific stop, not an infrastructure failure. No automatic threshold changes or second paid attempt.','']
    if (root/'evaluation.json').exists():
        data=json.loads((root/'evaluation.json').read_text());lines+=['| Scene | Method | PSNR dB | VGG | Hole L1 |','| --- | --- | ---: | ---: | ---: |']
        for row in data['scene_reports']:
            for name,m in row['variants'].items():lines.append(f"| {row['sequence']} | {name} | {m['psnr_db']:.3f} | {m['vgg_distance']:.5f} | {m['holes_M0']['l1']} |")
        lines+=['',f"Best selected variant: `{data['trained_variant']}`. The step0 baseline was eligible to win checkpoint selection. Temporal and region metrics, BF16 fusion differences and component timings are in evaluation.json.",'']
    for name in ('step0_val_047.png','step0_val_074.png','val_047_comparison.png','val_074_comparison.png','val_047_day_difix.gif','val_074_night_difix.gif','progression_val_047.png','progression_val_074.png'):
        if (out/name).exists():lines += [f'![{name}]({name})','']
    lines+=['All scores compare against generated dynamic3DGS+Difix teachers, not real novel-view ground truth. These validation scenes also select checkpoints; no independent-test claim. M1 includes pinhole-filled pixels. Reference/prompt encoding and the explicit reconstruction front end are excluded from measured refiner latency. No reserved scenes, native archives, style training or orbit training.','', '[Frozen protocol](https://github.com/PrayYoung/FSDv15_UnrealityView/blob/main/docs/DIFIX_TAESD_TRAINING.md)','']
    (out/'README.md').write_text('\n'.join(lines));verify_v1(repo,state['baseline_files'])
    if subprocess.check_output(['git','-C',str(repo),'branch','--show-current'],text=True).strip()!='main':raise RuntimeError('Publishing requires main')
    subprocess.run(['git','-C',str(repo),'add',str(relative)],check=True)
    if subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet','--',str(relative)]).returncode:
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish gated Difix flying-view pilot results','--',str(relative)],check=True)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=52428800','push','origin','main'],check=True,timeout=120)


def run(path):
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s=json.loads(path.read_text())
        if s.get('run_id') or s['state']!='ready':raise RuntimeError('Single paid attempt already consumed or not ready')
        def save():s['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,s)
        if sys.platform=='darwin' and shutil.which('caffeinate'):
            guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);s['idle_sleep_guard_pid']=guard.pid
        s.update(state='launching',controller_pid=os.getpid());save()
        try:
            argv=['vast-run','run','--project-root',s['staging_root'],'--gpu-model','RTX 3090','--min-reliability','.99','--min-cuda-version','12.4','--preferred-price','.20','--max-price',str(s.get('hourly_ceiling_usd',.35)),'--disk-gb','50','--max-infra-retries','0','--max-cost-usd',str(s.get('max_cost_usd',1.5)),'--remote-setup-command-file','scripts/difix_setup.sh','--sync-path',RETURN,'--command-file',s.get('job_file','scripts/difix_taesd_job.sh'),'--discard-snapshot-after-upload']
            for h in (102063,47374,78246,173122,108684,558902,302421):argv+=['--exclude-host-id',str(h)]
            with path.with_suffix('.log').open('a',buffering=1) as log:
                process=subprocess.Popen(argv,cwd=s['staging_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1);s['owner_cli_pid']=process.pid;save()
                for line in process.stdout:
                    log.write(line);print(line.rstrip(),flush=True);match=re.search(r'run_id=(vast-[A-Za-z0-9-]+)',line)
                    if match and not s.get('run_id'):s.update(run_id=match[1],state='submitted');save()
                s['cli_exit_code']=process.wait()
                if not s.get('run_id'):raise RuntimeError('Runner did not return a run identity')
                mp,meta,cost=terminal_receipt('vast-run',s['run_id'],log)
                s.update(metadata_path=str(mp),classification=meta.get('final_classification'),approx_cost_usd=cost,destroyed_verified=True,result_dir=str(Path(meta['outputs_dir'])/RETURN));save()
            root=Path(s['result_dir']);check=verify(root,s['classification'],s.get('expected_steps',1500),s.get('validation_interval',150)) if root.exists() else dict(complete=False,reason='No workload return')
            s.update(state='complete' if check.get('complete') or check.get('scientific_gate_stop') else 'needs_review',verification=check);save()
            publish(s['repo_root'],root,s,check);s['published']=True;save()
        except Exception as error:s.update(state='stopped',error=str(error));save();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);a=p.parse_args();run(a.state.resolve())
