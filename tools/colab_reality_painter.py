"""Named Colab L4 campaign, caffeinate, critical returns, verified session release."""
import argparse,fcntl,json,os,re,shutil,subprocess,sys,tarfile,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from PIL import Image
from unrealityview.data.cache import atomic_json
from tools.colab_difix_pilot import prepare,Parts,sha
from tools.colab_recovery import download_archive,download_json
from tools.hybrid_p25_v2_report import verify_v1
from tools.remote_runner.artifact_sync import validate_return

RESULTS={'reality_v4':Path('docs/results/pandaset-reality-v4-compiled'),
         'painter':Path('docs/results/pandaset-painter-lora-512')}


def package(repo):
    prepared=prepare(repo,make_parts=False,backend='colab');root=Path(prepared['stage'])
    prior=json.loads((repo/'.private/difix_sharp_state.json').read_text());adapter=Path(prior['result_dir'])/'best_val_ema.safetensors'
    if sha(adapter)!='8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8':raise ValueError('Wrong sharp checkpoint')
    os.link(adapter,root/'inputs/model_adapter.safetensors')
    atomic_json(root/'inputs/checkpoint_selection.json',dict(source_result_commit='77b3a6a',step=700,adapter_sha256=sha(adapter),adapter_bytes=adapter.stat().st_size,visual_review_basis='User selected sharp EMA despite previously reported PSNR/VGG regression'))
    manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text())
    for name in ('inputs/model_adapter.safetensors','inputs/checkpoint_selection.json'):
        p=root/name;manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    for tag,relative in (('controlnet','docs/results/pandaset-controlnet-unreality-512-retry1/temporal_metrics.json'),('sd_turbo','docs/results/pandaset-unrealityview-demo-512-v3/temporal_metrics.json')):
        name='inputs/baselines/'+tag+'_temporal.json';p=root/name;p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(repo/relative,p);manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    atomic_json(root/'SOURCE_MANIFEST.json',manifest)
    parts=Path(tempfile.mkdtemp(prefix='unrealityview-painter-upload-',dir='/private/tmp'));writer=Parts(parts)
    try:
        with tarfile.open(fileobj=writer,mode='w|') as archive:
            for name in sorted([*manifest['files'],'SOURCE_MANIFEST.json']):archive.add(root/name,arcname=name,recursive=False)
    finally:writer.close()
    return dict(**prepared,parts_dir=str(parts),parts=[str(p) for p in writer.paths],upload_bytes=writer.total,archive_sha256=writer.digest.hexdigest(),adapter_upload_bytes=adapter.stat().st_size)


def extract(archive,directory):
    with tarfile.open(archive,'r:gz') as source:
        for member in source:
            p=Path(member.name)
            if p.is_absolute() or '..' in p.parts or p.parts[0]!='reality_painter_return' or not (member.isfile() or member.isdir()):raise ValueError('Unsafe return archive')
            source.extract(member,directory,filter='data')
    root=directory/'reality_painter_return';validate_campaign_return(root);return root


def validate_campaign_return(root):
    """Accept the original nested-seal omission only with child verification.

    The first worker excluded every file named artifact_manifest.json from its
    parent manifest. Keep that original evidence intact; permit only the two
    known child manifests and independently validate their complete file sets.
    """
    from tools.remote_runner.artifact_sync import ArtifactError
    try:
        validate_return(root)
        return dict(legacy_nested_seal=False)
    except ArtifactError as error:
        if str(error)!='Artifact manifest file set mismatch':raise
        manifest=root/'artifact_manifest.json';expected=json.loads(manifest.read_text())['files']
        actual={p.relative_to(root).as_posix() for p in root.rglob('*') if p.is_file() and p!=manifest}
        allowed={'reality_v4/artifact_manifest.json','painter/artifact_manifest.json'}
        if set(expected)-actual or actual-set(expected)!=allowed:raise
        for name,record in expected.items():
            p=root/name
            if p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:raise ArtifactError('Artifact checksum mismatch:'+name)
        for child in ('reality_v4','painter'):validate_return(root/child)
        return dict(legacy_nested_seal=True,all_payload_hashes_verified=True,both_child_manifests_verified=True,
                    exception='Original parent omitted only the two known child manifest files; original manifests preserved unchanged')


def check_gif(path,size):
    with Image.open(path) as im:
        if im.size!=size:raise ValueError('Wrong GIF shape:'+path.name)
        duration=0
        for index in range(im.n_frames):im.seek(index);duration+=im.info.get('duration',0)
        if duration!=6800:raise ValueError('Incomplete68frame duration:'+path.name)


def verify(root,kind):
    validate_return(root);summary=json.loads((root/'summary.json').read_text())
    if summary['status']!='completed':return dict(complete=False,scientific_gate_stop=summary['status']=='stopped_at_throughput_gate',summary=summary)
    if kind=='reality_v4':
        if summary['training_updates']!=0 or summary['validation_frames']!=136:raise ValueError('Wrong v4 scope')
        for scene in ('047','074'):check_gif(root/f'reality_v4_orbit_{scene}.gif',(512,320))
        variants=json.loads((root/'compile_parity.json').read_text())['variants']
        if set(variants)!=set(('eager_nchw','eager_channels_last','compile_only_nchw','compile_plus_channels_last')):raise ValueError('Missing compile variants')
        for row in variants.values():
            if row.get('visual_gate_passed') and not all(x['decoded_rgb_psnr_db']>=40 and x['decoded_rgb_l1']<=.01 for x in row['samples']):raise ValueError('Invalid RGB approval')
    else:
        from safetensors.torch import load_file
        if summary['completed_training_updates']!=1200 or summary['updates_per_style']!=600:raise ValueError('Incomplete painter training')
        for name in ('vangogh','ukiyoe'):
            weights=load_file(str(root/f'{name}_lora.safetensors'))
            if not weights or any('lora_' not in key or not value.isfinite().all() for key,value in weights.items()):raise ValueError('Invalid painter adapter')
        for scene in ('047','074'):
            for suffix in ('','_ego'):check_gif(root/f'unreality_{scene}_painter_4panel{suffix}.gif',(1024,640))
            check_gif(root/f'orbit_{scene}_vangogh.gif',(512,320))
    return dict(complete=True,visual_review_required=True)


def publish(repo,root,state):
    verify_v1(repo,state['baseline_files']);published={}
    for kind,relative in RESULTS.items():
        source=root/kind
        if not source.exists() or not any(source.iterdir()):continue
        verification=verify(source,kind) if (source/'summary.json').exists() else dict(complete=False,reason='No terminal experiment summary')
        destination=repo/relative
        if destination.exists():raise ValueError('Never overwrite an existing result folder')
        destination.mkdir(parents=True)
        for p in source.iterdir():
            if p.is_file() and p.suffix in ('.json','.png','.gif'):shutil.copy2(p,destination/p.name)
        atomic_json(destination/'execution.json',dict(**{k:state.get(k) for k in ('session','source_commit','classification','gpu','unit_rate_per_hour','unit_ceiling','released_verified','returned_bytes')},verification=verification))
        title='Reality View v4: filtered orbit and decoded-RGB compile gate' if kind=='reality_v4' else 'Single-pass painter style LoRAs on frozen Reality'
        lines=[f'# {title}','',f"Backend: **Colab {state['gpu']}**. Complete: **{verification.get('complete',False)}**. Session released: **{state['released_verified']}**. Classification: **{state['classification']}**.",'',
            'All previous results are unchanged. These are validation scenes047/074, previously used for model selection; reserved tests and original PandaSet archives were not accessed. Hardware is recorded in the timing JSON; this is not an RTX3090 benchmark unless that exact hardware was assigned.','']
        if kind=='reality_v4':
            lines += ['The 0.12 log-depth neighborhood filter is now the default orbit path, with explicit `None` opt-out. The refiner retains V2 with live front reference. Candidate white-ego media are illustrative camera-only depth reprojections, not measured novel-view truth.','',
                'The user requested a new decoded-RGB approval gate: PSNR>=40dB and L1<=0.01 across both scenes and five yaws. Latent max/mean differences and the old strict <0.01 gate remain reported. This explicitly changes the approval criterion; earlier failures remain unchanged. BF16 rounding alone has not been proven to explain divergence. Compile FPS is measured even for rejected paths and labeled with approval status.','',
                'The two-stream probe overlaps independent next-frame depth and previous-frame refinement. It does not remove same-frame dependencies or measure native ingest, projection, pose/JPEG decoding, IO or complete display latency.']
        else:
            lines += ['Only fresh rank16/alpha32 attention/FFN LoRAs were optimized. The fused sharp Reality UNet base, mask embedding and TAESD stayed frozen. Each style uses600updates after an excluded three-update CUDA preflight; validation EMA at200/400/600. A throughput gate can stop before full training if the measured schedule cannot fit the unit lease.','',
                'Targets are cached generated3DGS/Difix teacher views, not real novel-view photographs. VGG/luma/light/latent constraints are soft losses; no zero-hallucination, perfect-light, object-count or geometry-truth guarantee is established. The light mask selects bright saturated teacher pixels and is not a traffic-signal detector.','',
                'Fixed slider settings are merged before inference for one UNet pass. Weight-merge/switch time is measured separately; an instantaneous zero-cost dynamic slider is not claimed. BF16 merge differences and warmed per-style latency are measured rather than assumed identical. Private returned adapters remain outside Git.','',
                'Temporal metrics use active rows6:313 and the same Reality reference as the prior ControlNet and SD-Turbo diagnostics. Different GPU hosts and generated-teacher quality limit comparisons. Inspect car placement, crosswalks, lights and flicker before judging utility.']
        lines += ['','## Evidence','']
        for p in sorted(destination.glob('*.png')):lines += [f'![{p.stem}]({p.name})','']
        for p in sorted(destination.glob('*.gif')):lines += [f'![{p.stem}]({p.name})','']
        lines += ['## References and terms','',
            '[Frozen protocol](../../REALITY_V4_PAINTER_PROTOCOL.md) · [Difix model/research terms](https://huggingface.co/nvidia/difix_ref) · [TAESD](https://huggingface.co/madebyollin/taesd).','',
            '[Van Gogh, The Starry Night](https://commons.wikimedia.org/wiki/File:VanGogh-starry_night_ballance1.jpg) · [Hokusai, The Great Wave off Kanagawa](https://commons.wikimedia.org/wiki/File:Katsushika_Hokusai_-_The_Great_Wave_off_the_Coast_of_Kanagawa.jpg). Public-domain2D artwork references are pinned in configs/painter_style_pins.json.','']
        (destination/'README.md').write_text('\n'.join(lines));published[kind]=verification
    verify_v1(repo,state['baseline_files'])
    paths=[str(RESULTS[k]) for k in published]
    if paths:
        subprocess.run(['git','-C',str(repo),'add',*paths],check=True)
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish Colab Reality v4 and painter LoRA evidence','--',*paths],check=True)
        subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=268435456','-c','http.version=HTTP/1.1','push','origin','main'],check=True,timeout=180)
    return published


def run(path):
    repo=Path.cwd();path=Path(path).resolve()
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists() or any((repo/p).exists() for p in RESULTS.values()):raise ValueError('Existing campaign/results; no duplicate submission')
        guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL) if sys.platform=='darwin' else None
        s=dict(state='preparing',backend='colab',gpu='L4',unit_ceiling=6.,controller_pid=os.getpid(),created_at=datetime.now(timezone.utc).isoformat(),baseline_files={str(p.relative_to(repo)):sha(p) for p in (repo/'docs/results').rglob('*') if p.is_file()})
        session='uv-reality-painter-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S');s['session']=session
        directory=repo/'.private/colab_reality_painter_returns'/session;directory.mkdir(parents=True)
        def save():s['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,s)
        save();log=path.with_suffix('.log').open('a',buffering=1);allocated=False;root=None;bundle=None;process=None
        def cli(args,timeout=180):
            r=subprocess.run(['colab',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout);log.write(r.stdout);log.flush();return r
        try:
            bundle=package(repo);s['package']=bundle;s['source_commit']=bundle['source_commit'];save()
            s['usage_before']=cli(['usage']).stdout;start=time.monotonic();s['state']='allocating';save()
            created=cli(['new','-s',session,'--gpu','L4'],timeout=300)
            if created.returncode:raise RuntimeError('L4 allocation failed:'+created.stdout[-1500:])
            allocated=True;usage=cli(['usage']);s['usage_allocated']=usage.stdout
            match=re.search(r'Usage rate:\s*([0-9.]+)/hr',usage.stdout)
            if not match or float(match[1])<=0:raise RuntimeError('Cannot establish compute-unit lease')
            rate=float(match[1]);s['unit_rate_per_hour']=rate;lease=min(10800,.9*6./rate*3600)
            probe=cli(['exec','-s',session,'-f',str(repo/'scripts/colab_reality_painter_resource.py'),'--timeout','120','--env',f'UV_EARLY_LEASE_SECONDS={lease+120}'],timeout=180)
            if probe.returncode:raise RuntimeError('L4 resource/early-lease preflight failed:'+probe.stdout[-1000:])
            resource=next((json.loads(line.split(' ',1)[1]) for line in probe.stdout.splitlines() if line.startswith('COLAB_RESOURCE_JSON ')),None)
            if not resource:raise RuntimeError('Missing actual GPU resource receipt')
            s['resource_preflight']=resource
            s['state']='uploading';save();print('COLAB_ALLOCATED',session,'L4',rate,'CU/hour;6CU ceiling',flush=True)
            for index,name in enumerate(bundle['parts']):
                result=cli(['upload','-s',session,name,f'/content/uv-input-{index:03d}'],timeout=240)
                if result.returncode:raise RuntimeError('Compact upload failed:'+result.stdout[-800:])
                Path(name).unlink()
            remaining=lease-(time.monotonic()-start)
            if remaining<600:raise TimeoutError('Lease consumed before workload startup')
            s.update(state='running_remote',wall_budget_seconds=remaining);save();print('COLAB_UPLOADED',bundle['upload_bytes'],'bytes;starting two-stage experiment',flush=True)
            args=['colab','exec','-s',session,'-f',str(repo/'scripts/colab_reality_painter_remote.py'),'--timeout','0',
                '--env',f"UV_UPLOAD_PARTS={len(bundle['parts'])}",'--env',f"UV_UPLOAD_SHA256={bundle['archive_sha256']}",
                '--env',f'UV_MAX_SECONDS={remaining}','--env','UV_GPU=L4','--env',f'UV_UNIT_RATE={rate}']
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
            s['published_results']=publish(repo,root,s);s['state']='complete' if all(v.get('complete') for v in s['published_results'].values()) and len(s['published_results'])==2 else 'needs_review';save()
        else:s['state']='needs_review';save()
        research_path=repo/'.private/RESEARCH_STATE.json';research=json.loads(research_path.read_text())
        research['active_experiment'].update(state='completed' if s['state']=='complete' else 'failed',job_ref=session,backend='colab',last_checked_at=s['last_updated_at']);atomic_json(research_path,research)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);a=p.parse_args();run(a.state)
