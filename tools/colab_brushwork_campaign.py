"""Two isolated Colab L4 campaigns with per-task unit caps and critical returns."""
import argparse,fcntl,json,os,re,shutil,subprocess,sys,tarfile,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from safetensors.torch import load_file
from unrealityview.data.cache import atomic_json
from tools.colab_difix_pilot import prepare,Parts,sha
from tools.colab_recovery import download_archive,download_json
from tools.colab_reality_painter import check_gif
from tools.hybrid_p25_v2_report import verify_v1
from tools.remote_runner.artifact_sync import validate_return

SPECS={
 'painter_v2':dict(result='docs/results/pandaset-painter-lora-v2-512',units=4.5,max_seconds=7200),
 'depth_accel':dict(result='docs/results/pandaset-depth-frontend-accel',units=1.5,max_seconds=2100)}


def result_path(kind, retry=False, *, backend='colab'):
    path = SPECS[kind]['result']
    if not retry:
        return path
    if backend not in ('colab', 'vast'):
        raise ValueError('Unknown retry backend')
    return f'{path}-{backend}-retry1'


def package(repo,kind,backend='colab'):
    split=('train','val') if kind=='painter_v2' else ('val',)
    prepared=prepare(repo,make_parts=False,backend=backend,allowed_splits=split);root=Path(prepared['stage'])
    prior=json.loads((repo/'.private/difix_sharp_state.json').read_text());adapter=Path(prior['result_dir'])/'best_val_ema.safetensors'
    if sha(adapter)!='8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8':raise ValueError('Wrong frozen Reality adapter')
    os.link(adapter,root/'inputs/model_adapter.safetensors')
    atomic_json(root/'inputs/checkpoint_selection.json',dict(source_result_commit='77b3a6a',step=700,adapter_sha256=sha(adapter),adapter_bytes=adapter.stat().st_size,visual_review_basis='User-selected sharp EMA; earlier PSNR/VGG regression remains disclosed'))
    extra=['inputs/model_adapter.safetensors','inputs/checkpoint_selection.json']
    if kind=='painter_v2':
        previous=json.loads((repo/'.private/colab_reality_v4_painter_retry1_state.json').read_text());painter=Path(previous['result_dir'])/'painter'
        sealed=json.loads((painter/'artifact_manifest.json').read_text())['files']
        for name in ('vangogh','ukiyoe'):
            source=painter/(name+'_lora.safetensors')
            if sha(source)!=sealed[source.name]['sha256']:raise ValueError('Saved v1 adapter checksum changed')
            target=root/'inputs/v1'/source.name;target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target);extra.append(str(target.relative_to(root)))
        baselines={'controlnet':'docs/results/pandaset-controlnet-unreality-512-retry1/temporal_metrics.json','sd_turbo':'docs/results/pandaset-unrealityview-demo-512-v3/temporal_metrics.json','painter_v1':'docs/results/pandaset-painter-lora-512/evaluation.json'}
        for name,relative in baselines.items():
            target=root/f'inputs/baselines/{name}_temporal.json';target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(repo/relative,target);extra.append(str(target.relative_to(root)))
    manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text())
    for name in extra:
        p=root/name;manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    atomic_json(root/'SOURCE_MANIFEST.json',manifest)
    if backend=='vast':return prepared
    directory=Path(tempfile.mkdtemp(prefix='uv-brushwork-upload-',dir='/private/tmp'));writer=Parts(directory)
    try:
        with tarfile.open(fileobj=writer,mode='w|') as archive:
            for name in sorted([*manifest['files'],'SOURCE_MANIFEST.json']):archive.add(root/name,arcname=name,recursive=False)
    finally:writer.close()
    return dict(**prepared,parts_dir=str(directory),parts=[str(p) for p in writer.paths],upload_bytes=writer.total,archive_sha256=writer.digest.hexdigest())


def extract(archive,directory):
    with tarfile.open(archive,'r:gz') as source:
        for member in source:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or name.parts[0]!='science_return' or not (member.isfile() or member.isdir()):raise ValueError('Unsafe scientific return archive')
            source.extract(member,directory,filter='data')
    root=directory/'science_return';validate_return(root);return root


def verify(root,kind):
    validate_return(root);s=json.loads((root/'summary.json').read_text())
    if s['status'].startswith('stopped_at_'):return dict(complete=False,scientific_gate_stop=True,summary=s)
    if s['status']!='completed':return dict(complete=False,summary=s)
    if kind=='painter_v2':
        if s['completed_training_updates']!=800 or s['updates_per_style']!=400:raise ValueError('Wrong v2 training scope')
        for name in ('vangogh','ukiyoe'):
            weights=load_file(str(root/f'{name}_v2_lora.safetensors'))
            if not weights or any('lora_' not in key or not value.isfinite().all() for key,value in weights.items()):raise ValueError('Invalid v2 adapter')
        for scene in ('047','074'):
            for prefix in ('v1_alpha04_4panel','painter_v2_4panel'):
                for suffix in ('','_ego'):check_gif(root/f'unreality_{scene}_{prefix}{suffix}.gif',(1024,640))
            for name in ('vangogh','ukiyoe'):check_gif(root/f'orbit_{scene}_{name}_v2.gif',(512,320))
    else:
        if s['training_updates']!=0 or s['default_promoted']:raise ValueError('Depth campaign changed frozen scope')
        for scene in ('047','074'):check_gif(root/f'fast_orbit_{scene}.gif',(512,320))
        for name in ('camera_coverage.json','frontend_matrix.json','end_to_end_latency.json'):
            if not (root/name).exists():raise ValueError('Missing depth evidence:'+name)
    return dict(complete=True,visual_review_required=True)


def publish(repo,root,s):
    verify_v1(repo,s['baseline_files']);kind=s['kind'];verification=verify(root,kind) if (root/'summary.json').exists() else dict(complete=False,reason='No terminal summary')
    relative=result_path(kind,s.get('retry',False),backend=s['backend'])
    destination=repo/relative
    if destination.exists():raise ValueError('Refuse to overwrite any prior result')
    destination.mkdir(parents=True)
    for p in root.iterdir():
        if p.is_file() and p.suffix in ('.json','.png','.gif'):shutil.copy2(p,destination/p.name)
    balances=[re.search(r'Current balance:\s*([0-9.]+)',s.get(k,'')) for k in ('usage_before','usage_after')]
    used=round(float(balances[0][1])-float(balances[1][1]),2) if all(balances) else None
    fields=('backend','session','source_commit','classification','gpu','unit_ceiling','unit_rate_per_hour','released_verified','returned_bytes','run_id','max_cost_usd','approx_cost_usd')
    atomic_json(destination/'execution.json',dict(**{k:s[k] for k in fields if k in s},compute_units_used=used,verification=verification))
    title='Painter LoRA v2: Reality-anchored brushwork' if kind=='painter_v2' else 'Camera-only depth frontend acceleration'
    budget=(f"Vast {s['gpu']} rental cap **${s['max_cost_usd']:.2f}**. Estimated cost **${s['approx_cost_usd']:.4f}**." if s['backend']=='vast' else f"Colab L4 unit ceiling **{s['unit_ceiling']}**.")
    lines=[f'# {title}','',f"Execution **{s['classification']}**. Complete **{verification.get('complete',False)}**. Session release verified **{s['released_verified']}**. {budget}",'',
        'Only the existing train/validation compact caches and pinned sharp step700 model were accessed. No native PandaSet archives, reserved test access or prior-result changes. All targets and references are generated/proxy views, not real novel-view ground truth.','',
        '## Scope','']
    if kind=='painter_v2':
        lines += ['Fresh rank16/alpha32 style LoRAs train400updates each after an excluded3update preflight. The base Reality UNet, mask and Tiny remain frozen. All structure/light/luma/latent/temporal anchors use a detached frozen Reality forward on the same pair-augmented inputs. Shallow Gram/AdaIN weights and layers follow the frozen v2 config. Initial weighted style sum must be<=3.0, with step100 term diagnostics. Teacher-relative lights are reported separately.','',
            'StageA measures saved v1 at alpha.4 on this same host, including its compiled merged benchmark. StageC renders v2 blends, world/ego media and constant+25degree orbits at alpha.7. Compiled merged timing uses the decodedRGB>=40dB/L1<=.01 gate; switching/merge time is separate. Media are rendered merged eager; parity does not establish semantic correctness. Zero-hallucination, perfect-light or instant-slider claims are not assumed.']
    else:
        lines += ['Baseline is the original six-camera392eagerFP16 frontend, filter.12, evaluated through a separate compiled v4 refiner. The eager camera Tiny copy is isolated from the compiled refiner Tiny, so the frontend baseline stays unchanged. Coverage counts exact z-buffer winning-camera provenance across causal history, excluding pinhole-fill pixels.','',
            'Depth variants have a90second compilation/measurement allowance and lease-headroom skips are reported. All10scene/yaw probes must pass decodedRGB>=40dB/L1<=.01 before numerical selection; every frame of the candidate temporal sequence is then checked. Stride2 is diagnostic only and never automatically selected because moving-car lag needs visual review. Fast GIFs revert to baseline if temporal parity fails. Camera-subset graph connectivity and scales are recorded, not assumed.','',
            'Actual depth preprocessing is rectangular:392x630,336x532,280x448. Square-token estimates from the screenshot are not the actual native-proxy tensor shapes. Full synchronized latency includes CPU transfer and cached OpenCV overlay; reference prep/nativeJPEG/pose ingest/display are excluded. No production default or README hero promotion occurs before visual review.']
    lines += ['','## Evidence','']
    for p in sorted(destination.glob('*.png')):lines += [f'![{p.stem}]({p.name})','']
    for p in sorted(destination.glob('*.gif')):lines += [f'![{p.stem}]({p.name})','']
    lines += ['[Frozen protocol](../../BRUSHWORK_DEPTH_PROTOCOL.md) · [Pinned artwork and rights](../../../configs/painter_style_pins.json) · [Difix research terms](https://huggingface.co/nvidia/difix_ref)','']
    (destination/'README.md').write_text('\n'.join(lines))
    analysis=[f'# {title}: execution analysis','',f"Verification: `{verification}`. This report awaits direct visual inspection; execution success is not scientific acceptance.",'']
    for name in (('initial_style_gate.json','cuda_preflight.json') if kind=='painter_v2' else ('summary.json',)):
        p=root/name
        if p.exists():
            data=json.loads(p.read_text())
            if name=='cuda_preflight.json':data={k:data.get(k) for k in ('status','seconds_per_update','peak_vram_bytes','estimated_remaining_seconds','available_seconds','preflight_updates_excluded')}
            analysis += [f'## {name}','', '```json',json.dumps(data,indent=2),'```','']
    if (root/'latency_benchmark.json').exists():
        data=json.loads((root/'latency_benchmark.json').read_text());analysis += ['## Inference timing','','| Variant | Eager median ms | Compiled median ms | RGB gate |','| --- | ---: | ---: | --- |']
        for name,row in data['variants'].items():analysis.append(f"| {name} | {row['eager']['median_ms']:.2f} | {row.get('compiled',{}).get('median_ms','unavailable')} | {row.get('compiled',{}).get('passed',False)} |")
    if (root/'evaluation.json').exists():
        data=json.loads((root/'evaluation.json').read_text());analysis += ['','## Preservation diagnostics','','Averages across047/074; per-scene metrics remain in evaluation.json. These are soft diagnostics, not annotations proving car/light correctness.','','| Variant | Content | Hole luma L1 | Lights/Reality L1 | Lights/teacher L1 | Frame delta | Motion residual |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
        names=data['scenes'][0]['variants']
        for name in names:
            keys=('vgg_content_vs_reality','luma_hole_l1_vs_reality','signal_light_l1_vs_reality','signal_light_l1_vs_teacher','frame_delta_l1','motion_residual_l1')
            numbers=[sum(scene['variants'][name][k] for scene in data['scenes'])/len(data['scenes']) for k in keys]
            analysis.append('| '+name+' | '+' | '.join(f'{x:.5f}' for x in numbers)+' |')
    if (root/'end_to_end_latency.json').exists():
        data=json.loads((root/'end_to_end_latency.json').read_text());analysis += ['','## Synchronized pipeline','','Candidate: `'+data['candidate']+'`. Full-sequence numerical gate passed: **'+str(data['temporal_gate_passed'])+'**. Production default remains unchanged.','','| Scene | Path | Median ms | P95 ms | Component-loop FPS |','| --- | --- | ---: | ---: | ---: |']
        for scene in data['scenes']:
            for name,row in scene['variants'].items():analysis.append(f"| {scene['scene']} | {name} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} | {row['fps']:.2f} |")
        analysis += ['',data['scope'],'','Inspect stride2 comparison GIFs for car lag/ghosting; the stride2 variant is never automatically selected.']
    analysis += ['','Next decision: inspect vehicles, hole luminance, night lights and temporal artifacts against the matched baselines. No follow-up training or default promotion has been launched.']
    (destination/'ANALYSIS.md').write_text('\n'.join(analysis));verify_v1(repo,s['baseline_files'])
    subprocess.run(['git','add',relative],check=True)
    subprocess.run(['git','-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish '+title,'--',relative],check=True)
    subprocess.run(['git','-c','http.postBuffer=268435456','-c','http.version=HTTP/1.1','push','origin','main'],check=True,timeout=180)
    return verification

def run(path,kind,*,retry=False):
    spec=SPECS[kind]
    destination=result_path(kind,retry)
    repo=Path.cwd();path=Path(path).resolve()
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists() or (repo/destination).exists():raise ValueError('Existing campaign/results; no duplicate submission')
        guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) if sys.platform=='darwin' else None
        s=dict(state='preparing',backend='colab',gpu='L4',unit_ceiling=spec['units'],kind=kind,retry=retry,controller_pid=os.getpid(),created_at=datetime.now(timezone.utc).isoformat(),baseline_files={str(p.relative_to(repo)):sha(p) for p in (repo/'docs/results').rglob('*') if p.is_file()})
        session='uv-'+kind+'-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S');s['session']=session
        directory=repo/'.private/colab_reality_painter_returns'/session;directory.mkdir(parents=True)
        s['baseline_files']['configs/painter_lora.json']=sha(repo/'configs/painter_lora.json')
        def save():
            s['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,s)
            research_path=repo/'.private/RESEARCH_STATE.json'
            if research_path.exists():
                research=json.loads(research_path.read_text());research['active_experiment']=dict(id=kind,purpose='Frozen brushwork/depth protocol',design='docs/BRUSHWORK_DEPTH_PROTOCOL.md',backend='colab',state='completed' if s['state']=='complete' else 'failed' if s['state'] in ('needs_review','failed') else 'running_remote' if s['state']=='running_remote' else 'submitted',job_ref=s['session'],output_ref=destination,last_checked_at=s['last_updated_at']);atomic_json(research_path,research)
        save();log=path.with_suffix('.log').open('a',buffering=1);allocated=False;root=None;bundle=None;process=None
        def cli(args,timeout=180):
            r=subprocess.run(['colab',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout);log.write(r.stdout);log.flush();return r
        try:
            bundle=package(repo,kind);s['package']=bundle;s['source_commit']=bundle['source_commit'];save()
            s['usage_before']=cli(['usage']).stdout;start=time.monotonic();s['state']='allocating';save()
            created=cli(['new','-s',session,'--gpu','L4'],timeout=300)
            if created.returncode:raise RuntimeError('L4 allocation failed:'+created.stdout[-1500:])
            allocated=True;usage=cli(['usage']);s['usage_allocated']=usage.stdout
            match=re.search(r'Usage rate:\s*([0-9.]+)/hr',usage.stdout)
            if not match or float(match[1])<=0:raise RuntimeError('Cannot establish compute-unit lease')
            rate=float(match[1]);s['unit_rate_per_hour']=rate;lease=min(spec['max_seconds'],.9*spec['units']/rate*3600)
            probe=cli(['exec','-s',session,'-f',str(repo/'scripts/colab_reality_painter_resource.py'),'--timeout','120','--env',f'UV_EARLY_LEASE_SECONDS={lease+120}'],timeout=180)
            if probe.returncode:raise RuntimeError('L4 resource/early-lease preflight failed:'+probe.stdout[-1000:])
            resource=next((json.loads(line.split(' ',1)[1]) for line in probe.stdout.splitlines() if line.startswith('COLAB_RESOURCE_JSON ')),None)
            if not resource:raise RuntimeError('Missing actual GPU resource receipt')
            s['resource_preflight']=resource
            s['state']='uploading';save();print('COLAB_ALLOCATED',session,'L4',rate,'CU/hour; ceiling',spec['units'],flush=True)
            for index,name in enumerate(bundle['parts']):
                result=cli(['upload','-s',session,name,f'/content/uv-input-{index:03d}'],timeout=240)
                if result.returncode:raise RuntimeError('Compact upload failed:'+result.stdout[-800:])
                Path(name).unlink()
            remaining=lease-(time.monotonic()-start)
            if remaining<600:raise TimeoutError('Lease consumed before workload startup')
            s.update(state='running_remote',wall_budget_seconds=remaining);save();print('COLAB_UPLOADED',bundle['upload_bytes'],'bytes;starting two-stage experiment',flush=True)
            args=['colab','exec','-s',session,'-f',str(repo/'scripts/colab_reality_painter_remote.py'),'--timeout','0',
                '--env',f"UV_UPLOAD_PARTS={len(bundle['parts'])}",'--env',f"UV_UPLOAD_SHA256={bundle['archive_sha256']}",
                '--env',f'UV_MAX_SECONDS={remaining}','--env','UV_GPU=L4','--env',f'UV_UNIT_RATE={rate}','--env',f'UV_SCIENCE_KIND={kind}','--env',f"UV_UNIT_CEILING={spec['units']}"]
            with path.with_suffix('.exec.log').open('a',buffering=1) as execution_log:
                process=subprocess.Popen(args,stdout=execution_log,stderr=subprocess.STDOUT,text=True);s['exec_cli_pid']=process.pid;save()
                began=time.monotonic();last_contact=began;last_progress=None
                while time.monotonic()-began<remaining+120:
                    worker=download_json(cli,session,'/content/uv-reality-painter-state.json',directory/'worker_state.json')
                    if worker:
                        last_contact=time.monotonic();s['worker_status']=worker
                        if worker.get('state')=='archive_ready':
                            s['return_archive']=worker['archive'];s['classification']='SUCCESS' if worker['exit_code']==0 else 'WORKLOAD_FAILED';save();break
                        if worker.get('state')=='failed':s.update(classification='WORKLOAD_FAILED',error=worker.get('reason'));save();break
                        progress=worker.get('progress',{});key=(worker.get('stage'),progress.get('style'),progress.get('completed_updates',0)//100)
                        if key!=last_progress:print('COLAB_PROGRESS',json.dumps(worker),flush=True);last_progress=key
                    if time.monotonic()-last_contact>600:raise RuntimeError('Worker HTTP status unavailable for ten minutes')
                    save();time.sleep(60)
                else:raise TimeoutError('Campaign lease reached')
        except Exception as error:
            s.update(state='failed',error=f'{type(error).__name__}: {error}',classification=s.get('classification','INFRASTRUCTURE_FAILED'));save();print('COLAB_CAMPAIGN_ERROR',s['error'],flush=True)
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:process.wait(timeout=10)
                except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)
            if s.get('return_archive'):
                try:
                    archive=directory/'critical_return.tar.gz';download_archive(cli,session,s['return_archive'],archive)
                    root=extract(archive,directory);s['returned_bytes']=archive.stat().st_size;s['result_dir']=str(root);archive.unlink();save()
                except Exception as error:s['artifact_error']=str(error);save()
            s['released_verified']=False
            for _ in range(3):
                try:
                    stopped=cli(['stop','-s',session],timeout=90);s['release_exit_code']=stopped.returncode;s['release_message']=stopped.stdout[-1000:]
                    if stopped.returncode==0:
                        sessions=cli(['sessions'],timeout=60);s['released_verified']=sessions.returncode==0 and session not in sessions.stdout
                except Exception as error:s['release_error']=str(error)
                save()
                if s['released_verified']:break
            try:s['usage_after']=cli(['usage'],timeout=60).stdout
            except Exception as error:s['usage_after_error']=str(error)
            if bundle:
                shutil.rmtree(bundle['stage'],ignore_errors=True);shutil.rmtree(bundle['parts_dir'],ignore_errors=True)
            if guard is not None and guard.poll() is None:guard.terminate();guard.wait(timeout=10)
            log.close();save()
        if root is not None and s['released_verified']:
            s['verification']=publish(repo,root,s);s['state']='complete' if s['verification'].get('complete') or s['verification'].get('scientific_gate_stop') else 'needs_review';save()
        else:s['state']='needs_review';save()
        research_path=repo/'.private/RESEARCH_STATE.json';research=json.loads(research_path.read_text())
        research['active_experiment'].update(state='completed' if s['state']=='complete' else 'failed',job_ref=session,backend='colab',last_checked_at=s['last_updated_at']);atomic_json(research_path,research)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--states',type=Path,nargs='+',required=True);p.add_argument('--kinds',choices=tuple(SPECS),nargs='+',required=True);p.add_argument('--retry',action='store_true');a=p.parse_args()
    if len(a.states)!=len(a.kinds):raise ValueError('Each campaign needs its own state')
    for kind,path in zip(a.kinds,a.states):
        run(path,kind,retry=a.retry);s=json.loads(path.read_text())
        if not s.get('released_verified') or (not a.retry and s.get('classification')!='SUCCESS'):break
