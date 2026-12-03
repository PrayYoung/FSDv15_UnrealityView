"""One inference-only showcase rental, sealed media verification and publishing."""
import argparse,fcntl,json,os,re,shutil,subprocess,sys
from pathlib import Path
from datetime import datetime,timezone
from PIL import Image
from unrealityview.data.cache import atomic_json
from tools.chase_3dgs.flying_campaign import terminal_receipt
from tools.remote_runner.artifact_sync import validate_return
from tools.hybrid_p25_v2_report import verify_v1

RESULT=Path('docs/results/pandaset-unrealityview-demo-512-v3')
RETURN='outputs/unrealityview_demo_return'


def verify(root,classification):
    if not (root/'artifact_manifest.json').exists():raise ValueError('Missing sealed return')
    validate_return(root);record=dict(complete=False,classification=classification)
    if classification!='SUCCESS':return record
    summary=json.loads((root/'summary.json').read_text())
    if summary['model_training_updates']!=0 or summary['validation_frames']!=136 or summary['orbit_frames']!=68:raise ValueError('Demo scope mismatch')
    for name,size in (('unreality_047_day_4styles.gif',(1024,640)),('unreality_074_night_4styles.gif',(1024,640)),('unreality_047_orbit_reality.gif',(512,320)),('unreality_047_orbit_cyberpunk.gif',(512,320))):
        with Image.open(root/name) as im:
            if im.size!=size:raise ValueError('Demo GIF size mismatch')
            duration=0
            for i in range(im.n_frames):im.seek(i);duration+=im.info.get('duration',0)
            if duration!=6800:raise ValueError('Demo GIF duration mismatch')
    for name,size in (('hero_047_day_4styles.png',(1024,640)),('hero_074_night_4styles.png',(1024,640)),('orbit_047_angles.png',(2560,344))):
        with Image.open(root/name) as im:
            if im.size!=size:raise ValueError('Demo hero/contact shape mismatch')
            im.verify()
    benchmark=json.loads((root/'latency_benchmark.json').read_text())
    if any(key not in benchmark for key in ('compiled_channels_last','eager','ego_overlay_dynamic_ms','ego_overlay_cached_ms')):raise ValueError('Missing benchmark variants')
    if benchmark['compiled_channels_last'].get('passed') and max(benchmark['compiled_channels_last']['max_abs_latent_difference'],benchmark['compiled_channels_last']['style_max_abs_latent_difference'])>=.01:raise ValueError('Invalid compile parity claim')
    return dict(complete=True,classification=classification,media_verified=True,validation_frames=136,orbit_frames=68,compile_parity_passed=benchmark['compiled_channels_last'].get('passed',False),training_updates=0)


def publish(repo,root,state,verification):
    repo=Path(repo);verify_v1(repo,state['baseline_files']);result=Path(state.get('result_relative_path',str(RESULT)))
    if result!=RESULT:raise ValueError('Refuse to overwrite the partial first showcase')
    out=repo/result;out.mkdir(parents=True,exist_ok=True)
    for file in root.rglob('*'):
        relative=file.relative_to(root)
        if file.is_file() and (file.suffix.lower() in ('.gif','.png','.html') or file.name in ('summary.json','run_config.json','style_probe.json','style_calibration.json','temporal_metrics.json','orbit_calibration.json','latency_benchmark.json','data_receipt.json')):
            target=out/relative;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(file,target)
    atomic_json(out/'execution.json',{**{k:state.get(k) for k in ('run_id','source_commit','classification','approx_cost_usd','destroyed_verified','checkpoint_selection')},'verification':verification})
    lines=['# UnrealityView: four-theme flying-camera research showcase','',f"Execution: **{state['classification']}**. Complete media verification: **{verification.get('complete',False)}**. Model training updates: **0**.",'', 'Reality, Comic, Cyberpunk and Rocket-Alien share the calibrated flying-view background and an explicitly rendered3D ego vehicle. The fantasy modes add a frozen one-step SD-Turbo latent pass; these are generated visualizations, not physical observations. The same per-scene noise is reused, which makes sampling deterministic but does not guarantee zero flicker.','']
    lines += ['V3 uses the sharp step-700 EMA by explicit user visual override, despite the previously reported PSNR/VGG regression. Style calibration uses timesteps200/240 and RGB-distance target0.10. Geometry preservation remains an evaluation question. The supersampled ego mesh uses assumed groundz=-1.60m and centerx=+1.0m in the front-camera proxy; its lower-image viewport and small extremity clipping are presentation choices, not measured vehicle extrinsics.','']
    if (root/'summary.json').exists():
        s=json.loads((root/'summary.json').read_text());lines += [f"Checkpoint selection: `{s['checkpoint']}`. Calibrated SD-Turbo timestep: `{s['selected_style_timestep']}`.",'']
    for identity,tag in (('047','day'),('074','night')):
        for name in (f'hero_{identity}_{tag}_4styles.png',f'unreality_{identity}_{tag}_4styles.gif'):
            if (out/name).exists():lines += [f'![{identity} {tag}: Reality | Comic | Cyberpunk | Rocket-Alien]({name})','']
    lines += ['## Camera orbit','', 'The camera-only orbit uses pinned metric depth and causal nine-timestamp hole filling with a past-only near/elevated-point filter (ego z<-1.15m or horizontal range>18m) from TAESD-decoded256x160 camera-latent proxies. Native PandaSet archives were not downloaded. The first eight frames have shorter history. Camera matrices and intrinsics are recorded. The front-camera-center FLU reference is a proxy, not a measured vehicle/IMU origin; the ego mesh and its lights are illustrative. Cache-only compositing does not establish scene-aware ego-car occlusion. This is a spatial history heuristic, not moving-object segmentation; residual ghosts and distant moving objects can remain.','']
    for name in ('unreality_047_orbit_reality.gif','unreality_047_orbit_cyberpunk.gif','orbit_047_angles.png'):
        if (out/name).exists():lines += [f'![{name}]({name})','']
    if (out/'orbit.html').exists():lines += ['[Offline drag-to-orbit viewer](orbit.html): five discrete rendered camera-angle views, not a continuous interactive3D reconstruction.','']
    if (root/'latency_benchmark.json').exists():
        b=json.loads((root/'latency_benchmark.json').read_text());lines += ['## Measured speed','',f"GPU: `{b['gpu']}`. Batch1BF16, warmed CUDA-event timing; compilation warmup excluded. Compile/channel-layout parity passed: **{b['compiled_channels_last'].get('passed',False)}**. Failed parity is reported rather than hidden or relaxed.",'','| Variant | Median ms | P95 ms | Component FPS |','| --- | ---: | ---: | ---: |']
        for family in ('eager','compiled_channels_last'):
            for name,row in b[family].items():
                if isinstance(row,dict) and 'median_ms' in row:lines.append(f"| {family}/{name} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} | {1000/row['median_ms']:.2f} |")
        lines+=['',f"Ego overlay CPU median: **{b['ego_overlay_cpu']['median_ms']:.2f}ms**. Prompt/reference encoding, diskIO, native camera decoding and explicit depth/projection are excluded from refiner component FPS. Current proxy front-end measurements are separate in the benchmark/orbit receipts; the earlier scene04072ms measurement is not added to claim present end-to-end FPS.",'']
    if (root/'latency_benchmark.json').exists():
        b=json.loads((root/'latency_benchmark.json').read_text());lines += ['','| Ego overlay CPU mode | Median ms | P95 ms |','| --- | ---: | ---: |']
        for mode in ('ego_overlay_dynamic_ms','ego_overlay_cached_ms'):
            row=b[mode];lines.append(f"| {mode} | {row['median_ms']:.3f} | {row['p95_ms']:.3f} |")
        lines += ['',f"Host dynamic5ms target passed: **{b['ego_overlay_host_target']['passed']}**. The cached case measures a warm RGBA lookup/blend; the dynamic case freshly rasterizes the car every time. Historical 629ms and current measurements involve different renderer paths and potentially different host CPUs.",'']
    lines+=['## Scope and licenses','', 'Scenes047/074 were held out from gradient training but have been used for checkpoint selection, so they are not unseen evaluation scenes. All eight reserved test scenes remain untouched. Orbit angles are inference-only; no style/orbit model training occurred.','', '[NVIDIA Difix model card and research/non-commercial terms](https://huggingface.co/nvidia/difix_ref) · [Pinned SD-Turbo license](https://huggingface.co/stabilityai/sd-turbo/blob/b261bac6fd2cf515557d5d0707481eafa0485ec2/LICENSE.md). This is a research visualization, not a vehicle perception/control system.','', '[Showcase protocol](../../UNREALITYVIEW_DEMO_PROTOCOL.md)','']
    (out/'README.md').write_text('\n'.join(lines));verify_v1(repo,state['baseline_files']);subprocess.run(['git','-C',str(repo),'add',str(RESULT)],check=True)
    if subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet','--',str(RESULT)]).returncode:
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish UnrealityView four-theme and camera-orbit showcase','--',str(RESULT)],check=True)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=268435456','push','origin','main'],check=True,timeout=120)


def run(path):
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);s=json.loads(path.read_text())
        if s.get('run_id') or s['state']!='ready':raise RuntimeError('Showcase paid attempt already consumed/not ready')
        def save():s['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,s)
        if sys.platform=='darwin' and shutil.which('caffeinate'):guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL);s['idle_sleep_guard_pid']=guard.pid
        s.update(state='launching',controller_pid=os.getpid());save()
        try:
            argv=['vast-run','run','--project-root',s['staging_root'],'--gpu-model','RTX 3090','--min-reliability','.99','--min-cuda-version','12.4','--preferred-price','.20','--max-price','.30','--disk-gb','50','--max-infra-retries','0','--max-cost-usd','1.00','--remote-setup-command-file','scripts/demo_setup.sh','--sync-path',RETURN,'--command-file','scripts/unrealityview_demo_job.sh','--discard-snapshot-after-upload']
            for host in (102063,47374,78246,173122,108684,558902,302421):argv+=['--exclude-host-id',str(host)]
            with path.with_suffix('.log').open('a',buffering=1) as log:
                process=subprocess.Popen(argv,cwd=s['staging_root'],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1);s['owner_cli_pid']=process.pid;save()
                for line in process.stdout:
                    log.write(line);print(line.rstrip(),flush=True);m=re.search(r'run_id=(vast-[A-Za-z0-9-]+)',line)
                    if m and not s.get('run_id'):s.update(run_id=m[1],state='submitted');save()
                s['cli_exit_code']=process.wait()
                if not s.get('run_id'):raise RuntimeError('Runner did not assign identity')
                mp,meta,cost=terminal_receipt('vast-run',s['run_id'],log);s.update(metadata_path=str(mp),classification=meta.get('final_classification'),approx_cost_usd=cost,destroyed_verified=True,result_dir=str(Path(meta['outputs_dir'])/RETURN));save()
            root=Path(s['result_dir']);verification=verify(root,s['classification']) if root.exists() else dict(complete=False,reason='No workload return');s.update(state='complete' if verification['complete'] else 'needs_review',verification=verification);save();publish(s['repo_root'],root,s,verification);s['published']=True;save()
        except Exception as error:s.update(state='stopped',error=str(error));save();raise


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);a=p.parse_args();run(a.state.resolve())
