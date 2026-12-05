"""Two separately capped inference trials; canonical vast-run owns each lifecycle."""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image
from unrealityview.data.cache import atomic_json
from tools.colab_difix_pilot import prepare, sha
from tools.chase_3dgs.flying_campaign import terminal_receipt
from tools.hybrid_p25_v2_report import verify_v1
from tools.remote_runner.artifact_sync import validate_return

SPECS = {
    'geometry': dict(result='docs/results/pandaset-orbit-geometry-diag-512',
        output='outputs/orbit_geometry_return', job='scripts/orbit_geometry_job.sh', cap=.60),
    'controlnet': dict(result='docs/results/pandaset-controlnet-unreality-512',
        output='outputs/controlnet_unreality_return', job='scripts/controlnet_unreality_job.sh', cap=.80),
    'controlnet_retry1': dict(result='docs/results/pandaset-controlnet-unreality-512-retry1',
        output='outputs/controlnet_unreality_return', job='scripts/controlnet_unreality_job.sh', cap=.80),
}


def stage(repo, kind, state_path):
    repo=Path(repo).resolve(); state_path=Path(state_path); spec=SPECS[kind]
    if state_path.exists() or (repo/spec['result']).exists():
        raise ValueError('Never replace a previous trial or consume a second attempt')
    previous=json.loads((repo/'.private/difix_sharp_state.json').read_text())
    adapter=Path(previous['result_dir'])/'best_val_ema.safetensors'
    if sha(adapter)!='8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8':
        raise ValueError('Unexpected selected sharp checkpoint')
    package=prepare(repo,make_parts=False,backend='vast',allowed_splits=('val',))
    root=Path(package['stage'])
    (root/'.gitignore').write_text('.venv/\n.cache/\noutputs/\n__pycache__/\n')
    selection=dict(source_result_commit='77b3a6a',step=700,adapter_sha256=sha(adapter),adapter_bytes=adapter.stat().st_size,
        visual_review_basis='User-selected sharp step700 EMA; earlier PSNR/VGG regression remains disclosed')
    os.link(adapter,root/'inputs/model_adapter.safetensors')
    atomic_json(root/'inputs/checkpoint_selection.json',selection)
    manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text())
    for name in ('inputs/model_adapter.safetensors','inputs/checkpoint_selection.json'):
        p=root/name;manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    atomic_json(root/'SOURCE_MANIFEST.json',manifest)
    protected={str(p.relative_to(repo)):sha(p) for p in (repo/'docs/results').rglob('*') if p.is_file()}
    state=dict(kind=kind,**spec,state='ready',repo_root=str(repo),staging_root=str(root),backend='vast',
        source_commit=package['source_commit'],checkpoint_selection=selection,baseline_files=protected,
        maximum_paid_attempts=1,hourly_ceiling_usd=.30,cache_upload_bytes=package['cache_upload_bytes'],
        adapter_upload_bytes=adapter.stat().st_size,created_at=datetime.now(timezone.utc).isoformat())
    atomic_json(state_path,state)
    return state


def verify(root, kind, classification):
    validate_return(root)
    if classification!='SUCCESS':return dict(complete=False,classification=classification)
    summary=json.loads((root/'summary.json').read_text())
    if summary['training_updates']!=0 or summary['validation_frames']!=136:
        raise ValueError('Unauthorized scope or missing validation frames')
    images={}; gifs={}
    if kind=='geometry':
        for scene in ('047','074'):
            images[f'orbit_decomp_{scene}.png']=(2560,1720)
            images[f'ref_ablation_{scene}.png']=(2560,1032)
        gifs={'orbit_047_improved.gif':(512,320),'orbit_074_night_orbit.gif':(512,320)}
        isolation=json.loads((root/'compile_isolation.json').read_text())
        for name in ('channels_last_only','compile_only'):
            row=isolation['variants'][name]
            if row['passed'] and row['max_abs_latent_difference']>=.01:raise ValueError('Invalid parity acceptance')
    else:
        for scene in ('047','074'):
            images[f'calibration_{scene}.png']=(3584,1032)
            for suffix in ('','_ego'):
                images[f'hero_{scene}_wild_4styles{suffix}.png']=(1024,640)
                gifs[f'unreality_{scene}_wild_4styles{suffix}.gif']=(1024,640)
        steps=json.loads((root/'timestep_receipt.json').read_text())
        if len(steps['calibration'])!=36:raise ValueError('Missing calibration cells')
        if any(len(row['actual_timesteps'])!=4 for row in steps['calibration']):raise ValueError('Wrong actual step count')
    for name,size in images.items():
        with Image.open(root/name) as im:
            if im.size!=size:raise ValueError('Incorrect image size: '+name)
            im.verify()
    for name,size in gifs.items():
        with Image.open(root/name) as im:
            if im.size!=size:raise ValueError('Incorrect GIF size: '+name)
            duration=0
            for index in range(im.n_frames):im.seek(index);duration+=im.info.get('duration',0)
            if duration!=6800:raise ValueError('Missing GIF frames/duration: '+name)
    return dict(complete=True,classification=classification,media_verified=True,visual_review_required=True)


def publish(state, verification):
    repo=Path(state['repo_root']); root=Path(state['result_dir']); out=repo/state['result']
    verify_v1(repo,state['baseline_files'])
    if out.exists():raise ValueError('Refusing to overwrite published experiment')
    out.mkdir(parents=True)
    if root.exists():
        for source in root.iterdir():
            if source.is_file() and source.suffix in ('.json','.png','.gif'):
                shutil.copy2(source,out/source.name)
    atomic_json(out/'execution.json',dict(**{k:state.get(k) for k in ('run_id','source_commit','classification','approx_cost_usd','destroyed_verified','cap','checkpoint_selection')},verification=verification))
    title='Orbit geometry and reference diagnostic' if state['kind']=='geometry' else 'Depth-ControlNet / LCM wild themes'
    lines=[f'# {title}','',f"Execution: **{state['classification']}**. Complete return: **{verification['complete']}**. Rental destroyed: **{state.get('destroyed_verified',False)}**. Approximate cost: **${state.get('approx_cost_usd',0):.4f}**.",'',
        'Inference-only validation scenes **047 day / 074 night** with the user-selected sharp step-700 EMA. No training, native archive download, or reserved-test access. Prior PSNR/VGG regression of this visually selected checkpoint remains disclosed. Camera latents are decoded proxies, not original-resolution camera images.','',
        '## Evidence','']
    for source in sorted(out.glob('*.png')):lines += [f'![{source.stem}]({source.name})','']
    for source in sorted(out.glob('*.gif')):lines += [f'![{source.stem}]({source.name})','']
    if state['kind']=='geometry':
        lines += ['## Interpretation limits','',
            'Rows isolate live-only splats, causal v3 history, the 0.12 log-depth neighborhood filter, fixed-front refinement, and angle-matched refinement. The separate reference sheet uses the same filtered rough input for fixed-front V2, cosine-selected V2 and true no-reference V1. Read selected camera indices from diagnostic_metrics.json: angle matching can select the front camera at every tested angle.','',
            'Observed coverage and RGB differences are not geometry accuracy. Filter removal can create new holes. Candidate GIF filenames follow the requested naming; “improved” does not establish a visual win. Inspect neighboring cars, road continuity, ghosts and night lanes against the v3 baseline before accepting this candidate.','',
            'Compile/layout variants are isolated from the contiguous eager baseline. Both include the Tiny encoder in the latent chain. The strict maxabs <0.01 gate is unchanged; failed parity is a scientific finding, not infrastructure failure. Reference preparation and explicit frontend work are excluded from refiner component timings and reported separately.']
    else:
        lines += ['## Interpretation limits','',
            'SD1.5 + LCM-LoRA uses four actual denoising updates; Comic adds Canny at 0.30. The 2/98 percentile inverse-depth map comes from DAv2 predictions on generated Reality, so it is not geometry ground truth. Per-frame normalization and deterministic noise do not guarantee temporal consistency, vehicle replacement or lane preservation. The wild .85/.80 and Comic .70/.75 settings are user-predeclared defaults; they have not been claimed visually selected from the six-cell grids.','',
            'Each scene includes world-only and neutral-white-ego outputs. The illustrative grounded ego overlay is composited after generation and does not establish scene-aware occlusion. Timing measures CN image encoding, denoising and Tiny decoding, with conditioning extraction reported separately; it is not complete camera-to-display latency.','',
            'Inspect jets/saucers, traffic placement, night lane lines and temporal flicker before deciding whether to train or scale. Metrics relative to Reality do not establish correct object swaps.']
    lines += ['','## Models and terms','',
        '[Difix research/non-commercial model terms](https://huggingface.co/nvidia/difix_ref) · [TAESD model card](https://huggingface.co/madebyollin/taesd) · [Metric Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Metric-VKITTI-Small).','']
    if state['kind'].startswith('controlnet'):
        lines += ['[SD1.5 model card and CreativeML OpenRAIL-M terms](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) · [LCM-LoRA model card](https://huggingface.co/latent-consistency/lcm-lora-sdv1-5) · [Depth ControlNet](https://huggingface.co/lllyasviel/control_v11f1p_sd15_depth) · [Canny ControlNet](https://huggingface.co/lllyasviel/control_v11p_sd15_canny). Base/LoRA/ControlNet lineage and file hashes are frozen in configs/controlnet_unreality_pins.json. This is a research visualization, not a driving-control system.','']
    lines += ['[Frozen protocol](../../ORBIT_CONTROLNET_PROTOCOL.md)','']
    (out/'README.md').write_text('\n'.join(lines))
    verify_v1(repo,state['baseline_files'])
    subprocess.run(['git','-C',str(repo),'add',state['result']],check=True)
    subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish '+title,'--',state['result']],check=True)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=268435456','-c','http.version=HTTP/1.1','push','origin','main'],check=True,timeout=180)


def run(path):
    path=Path(path).resolve()
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s=json.loads(path.read_text())
        if s['state']!='ready' or s.get('run_id'):raise ValueError('Paid attempt already consumed or not ready')
        if any(s.get(key)!=value for key,value in SPECS[s['kind']].items()):
            raise ValueError('Trial destination, command or authorized cap changed')
        def save():
            s['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,s)
            research_path=Path(s['repo_root'])/'.private/RESEARCH_STATE.json'
            if research_path.exists():
                research=json.loads(research_path.read_text())
                research['project']['updated_at']=s['last_updated_at']
                research['active_experiment']=dict(id=s['kind']+'-pilot',
                    purpose='Frozen inference-only orbit/ControlNet protocol',
                    design='docs/ORBIT_CONTROLNET_PROTOCOL.md',backend='vast',
                    state=('completed' if s['state']=='complete' else 'failed' if s['state'] in ('needs_review','stopped') else 'submitted'),
                    job_ref=s.get('run_id'),output_ref=s['result'],last_checked_at=s['last_updated_at'])
                atomic_json(research_path,research)
        s.update(state='launching',controller_pid=os.getpid());save()
        try:
            argv=['vast-run','run','--project-root',s['staging_root'],'--gpu-model','RTX 3090','--min-reliability','.99','--min-cuda-version','12.4','--preferred-price','.20','--max-price','.30','--disk-gb','50','--max-infra-retries','0','--max-cost-usd',str(s['cap']),'--remote-setup-command-file','scripts/demo_setup.sh','--sync-path',s['output'],'--command-file',s['job'],'--discard-snapshot-after-upload']
            for host in (102063,47374,78246,173122,108684,558902,302421):argv+=['--exclude-host-id',str(host)]
            with path.with_suffix('.log').open('a',buffering=1) as log:
                process=subprocess.Popen(argv,cwd=s['staging_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
                s['owner_cli_pid']=process.pid;save()
                for line in process.stdout:
                    log.write(line);print(line.rstrip(),flush=True)
                    match=re.search(r'run_id=(vast-[A-Za-z0-9-]+)',line)
                    if match and not s.get('run_id'):s.update(run_id=match[1],state='submitted');save()
                s['cli_exit_code']=process.wait()
                if not s.get('run_id'):raise RuntimeError('Runner did not assign an identity; do not resubmit automatically')
                mp,meta,cost=terminal_receipt('vast-run',s['run_id'],log)
                s.update(metadata_path=str(mp),classification=meta.get('final_classification'),approx_cost_usd=cost,
                    destroyed_verified=True,result_dir=str(Path(meta['outputs_dir'])/s['output']));save()
            root=Path(s['result_dir'])
            verification=verify(root,s['kind'],s['classification']) if root.exists() else dict(complete=False,reason='No sealed workload return')
            s.update(state='complete' if verification['complete'] else 'needs_review',verification=verification);save()
            publish(s,verification);s['published']=True;save()
            return verification['complete']
        except Exception as error:
            s.update(state='stopped',error=f'{type(error).__name__}: {error}');save();raise


def main():
    p=argparse.ArgumentParser();p.add_argument('action',choices=('stage','run'));p.add_argument('--states',type=Path,nargs='+',required=True);a=p.parse_args()
    if a.action=='stage':
        if len(a.states)!=2:raise ValueError('Provide geometry then ControlNet state paths')
        for kind,path in zip(SPECS,a.states):stage(Path.cwd(),kind,path)
        return
    if sys.platform=='darwin' and shutil.which('caffeinate'):
        subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    for path in a.states:
        if not run(path):
            print('STOP: incomplete engineering trial; next rental withheld to avoid repeating a shared setup failure',flush=True)
            break


if __name__=='__main__':main()
