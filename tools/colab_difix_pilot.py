"""Colab CLI lifecycle owner for the frozen Difix experiment.

Only named task-owned sessions are stopped. A finally block retrieves critical
artifacts before release; all provider operations go through the installed CLI.
"""
import argparse,fcntl,hashlib,json,os,re,shutil,subprocess,sys,tarfile,tempfile,time
from datetime import datetime,timezone
from pathlib import Path
from unrealityview.data.cache import atomic_json
from tools.difix_taesd_pilot import verify
from tools.hybrid_p25_v2_report import verify_v1

RESULT=Path('docs/results/pandaset-difix-taesd-flying-512/colab-training')
PART_BYTES=16*2**20


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


class Parts:
    """Bounded upload files: CLI's contents API base64-expands each whole file."""
    def __init__(self,directory,size=PART_BYTES):
        self.directory=Path(directory);self.size=size;self.paths=[];self.current=None;self.used=0;self.digest=hashlib.sha256();self.total=0
    def write(self,data):
        self.digest.update(data);self.total+=len(data);view=memoryview(data);written=len(data)
        while view:
            if self.current is None or self.used==self.size:
                if self.current is not None:self.current.close()
                path=self.directory/f'uv-input-{len(self.paths):03d}';self.paths.append(path);self.current=path.open('wb');self.used=0
            n=min(len(view),self.size-self.used);self.current.write(view[:n]);view=view[n:];self.used+=n
        return written
    def close(self):
        if self.current is not None:self.current.close();self.current=None


def prepare(repo,resume=None,make_parts=True,backend='colab',allowed_splits=('train','val')):
    stage=Path(tempfile.mkdtemp(prefix='unrealityview-colab-',dir='/private/tmp'));files={};cache_bytes=0
    tracked=subprocess.check_output(['git','-C',str(repo),'ls-files','-z'],text=True).split('\0')
    for name in tracked:
        if not name or not (name.startswith(('src/','scripts/','tools/','configs/')) or name in ('pyproject.toml','LICENSE','docs/RESERVED_TEST_EVAL_PROTOCOL.md','docs/results/pandaset-hybrid-p25-flying-512/evaluation.json','docs/results/pandaset-hybrid-p25-flying-512-v2/evaluation.json','docs/results/pandaset-difix-taesd-flying-512/vast-resume300/evaluation.json')):continue
        source=repo/name;target=stage/name;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,target)
        files[name]=dict(bytes=source.stat().st_size,sha256=sha(source))
    selection=json.loads((repo/'configs/flying_export_selection.json').read_text())
    for chunk in selection['chunks']:
        for entry in chunk['scenes']:
            if entry['split'] not in allowed_splits:continue
            for name in ('manifest.json','metadata.json','quality.json','inspection.png','cache.safetensors.gz'):
                source=repo/'.private/hybrid_p25_cache_links'/entry['sequence']/name;target=stage/'inputs/flying_scenes'/entry['sequence']/name;target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target);cache_bytes+=source.stat().st_size
                files[str(target.relative_to(stage))]=dict(bytes=source.stat().st_size,sha256=sha(source))
    if resume is not None:
        for name in ('resume_latest.pt','best_val_ema.safetensors','best_checkpoint.json','run_config.json','data_receipt.json'):
            source=Path(resume)/name
            if not source.is_file():raise ValueError('Missing resume artifact: '+name)
            target=stage/'inputs/resume'/name;target.parent.mkdir(parents=True,exist_ok=True);os.link(source,target)
            files[str(target.relative_to(stage))]=dict(bytes=source.stat().st_size,sha256=sha(source))
    expected_bytes=0 if tuple(allowed_splits)==() else (90985832 if tuple(allowed_splits)==('val',) else 549583822)
    if cache_bytes!=expected_bytes:raise ValueError('Unexpected frozen cache transfer size')
    commit=subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip()
    atomic_json(stage/'SOURCE_MANIFEST.json',dict(source_commit=commit,backend=backend,files=files,cache_upload_bytes=cache_bytes))
    if not make_parts:return dict(stage=str(stage),cache_upload_bytes=cache_bytes,source_commit=commit,source_files=len(files))
    parts_dir=Path(tempfile.mkdtemp(prefix='unrealityview-colab-upload-',dir='/private/tmp'));writer=Parts(parts_dir)
    try:
        with tarfile.open(fileobj=writer,mode='w|') as archive:
            for name in sorted([*files,'SOURCE_MANIFEST.json']):archive.add(stage/name,arcname=name,recursive=False)
    finally:writer.close()
    return dict(stage=str(stage),parts_dir=str(parts_dir),parts=[str(p) for p in writer.paths],archive_sha256=writer.digest.hexdigest(),upload_bytes=writer.total,cache_upload_bytes=cache_bytes,source_commit=commit)


def extract_return(archive,directory):
    directory=Path(directory)
    with tarfile.open(archive,'r:gz') as source:
        for member in source:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or name.parts[0]!='difix_taesd_return' or not (member.isfile() or member.isdir()):raise ValueError('Unsafe return member')
            source.extract(member,directory,filter='data')
    return directory/'difix_taesd_return'


def publish(repo,root,state,verification):
    verify_v1(repo,state['baseline_files']);out=repo/RESULT;out.mkdir(parents=True,exist_ok=True)
    names=('summary.json','evaluation.json','training_curve.json','validation_curve.json','best_checkpoint.json','cuda_preflight.json','step_sanity.json','parameters.json','run_config.json','backend.json','data_receipt.json','resume_receipt.json','step0_val_047.png','step0_val_074.png','val_047_comparison.png','val_074_comparison.png','val_047_day_difix.gif','val_074_night_difix.gif')
    for name in names:
        if (root/name).exists():shutil.copy2(root/name,out/name)
    receipt={k:state.get(k) for k in ('source_commit','classification','gpu','unit_rate_per_hour','unit_ceiling','usage_before','usage_after','released_verified','verification')};atomic_json(out/'execution.json',receipt)
    lines=['# Difix gated training on Colab','',f"Outcome: **{state['classification']}**. Completed training: **{verification.get('complete',False)}**. Task-owned runtime released: **{state.get('released_verified',False)}**.",'',f"GPU: `{state.get('gpu')}`; observed account rate: **{state.get('unit_rate_per_hour')} compute units/hour**. Hardware changed from the RTX3090 diagnostic, so latency comparisons are hardware-specific. Training settings, data splits and scientific thresholds are preserved.",'']
    if (root/'step_sanity.json').exists():
        data=json.loads((root/'step_sanity.json').read_text());lines += [f"Parity: **{data.get('parity',{}).get('passed')}**. Selected codec: `{data.get('selected_codec')}`. Quality/latency gate: **{data.get('passed',False)}**.",'']
        if data.get('zero_shot'):
            lines+=['| Codec | Fixed16 PSNR dB | VGG | Batch1 ms |','| --- | ---: | ---: | ---: |']
            for key,row in data['zero_shot'].items():lines.append(f"| {key} | {row['psnr']:.3f} | {row['vgg']:.5f} | {data['latency'][key]['median_ms']:.2f} |")
    if (root/'evaluation.json').exists():
        data=json.loads((root/'evaluation.json').read_text());lines+=['','| Scene | Method | PSNR dB | VGG | Hole L1 |','| --- | --- | ---: | ---: | ---: |']
        for scene in data['scene_reports']:
            for key,row in scene['variants'].items():lines.append(f"| {scene['sequence']} | {key} | {row['psnr_db']:.3f} | {row['vgg_distance']:.5f} | {row['holes_M0']['l1']} |")
    lines += ['','Targets are generated3DGS+Difix teachers, not real novel-view truth. Checkpoint selection uses the same validation scenes, including the step0 candidate. M1 includes filled pixels; actually observed metrics are separate. Prompt/reference encoding and the explicit front end are outside timed inference. No reserved scenes, native archives, style/orbit training. Best adapter/prompt and worker logs remain private.','']
    for name in ('step0_val_047.png','step0_val_074.png','val_047_comparison.png','val_074_comparison.png','val_047_day_difix.gif','val_074_night_difix.gif'):
        if (out/name).exists():lines += [f'![{name}]({name})','']
    (out/'README.md').write_text('\n'.join(lines));verify_v1(repo,state['baseline_files'])
    subprocess.run(['git','-C',str(repo),'add',str(RESULT)],check=True)
    if subprocess.run(['git','-C',str(repo),'diff','--cached','--quiet','--',str(RESULT)]).returncode:
        subprocess.run(['git','-C',str(repo),'-c','user.name=UnrealityView contributors','-c','user.email=contributors@unrealityview.invalid','commit','--only','-m','Publish Colab Difix gated training results','--',str(RESULT)],check=True)
    subprocess.run(['git','-C',str(repo),'-c','http.postBuffer=52428800','push','origin','main'],check=True,timeout=120)


def run(path,gpu,resume=None):
    repo=Path.cwd();path=path.resolve()
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if path.exists():raise RuntimeError('Existing Colab submission must be resumed, not duplicated')
        awake_guard=None
        if sys.platform=='darwin' and shutil.which('caffeinate'):
            awake_guard=subprocess.Popen(['caffeinate','-i','-w',str(os.getpid())],stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        package=prepare(repo,resume);session='uv-difix-'+datetime.now(timezone.utc).strftime('%m%d-%H%M%S')
        result_dir=repo/'.private/colab_difix_returns'/session;result_dir.mkdir(parents=True,exist_ok=True)
        state=dict(state='prepared',backend='colab',session=session,gpu=gpu,unit_ceiling=20,source_commit=package['source_commit'],package=package,controller_pid=os.getpid(),created_at=datetime.now(timezone.utc).isoformat(),baseline_files={})
        for name in ('pandaset-hybrid-p25-flying-512','pandaset-hybrid-p25-flying-512-v2'):
            for file in (repo/'docs/results'/name).rglob('*'):
                if file.is_file():state['baseline_files'][str(file.relative_to(repo))]=sha(file)
        if awake_guard is not None:state['idle_sleep_guard_pid']=awake_guard.pid
        if resume is not None:
            import torch
            recovery=torch.load(Path(resume)/'resume_latest.pt',map_location='cpu',weights_only=False)
            if recovery.get('format')!='unrealityview-difix-resume-v1':raise ValueError('Unknown input checkpoint')
            state['resumed_from_step']=int(recovery['step']);state['resume_checkpoint_sha256']=sha(Path(resume)/'resume_latest.pt')
            state['verified_checkpoint']=dict(step=int(recovery['step']),directory=str(Path(resume).resolve()),source='verified previous run')
            del recovery
        def save():state['last_updated_at']=datetime.now(timezone.utc).isoformat();atomic_json(path,state)
        save();log=path.with_suffix('.log').open('a',buffering=1);allocated=False;archive=None;root=None
        def cli(args,timeout=180):
            p=subprocess.run(['colab',*args],stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=timeout);log.write(p.stdout);return p
        try:
            before=cli(['usage']);state['usage_before']=before.stdout.strip();save()
            state['state']='allocating';save();p=cli(['new','-s',session,'--gpu',gpu],timeout=300)
            if p.returncode:raise RuntimeError('Colab GPU allocation failed: '+p.stdout[-1500:])
            allocated=True;usage=cli(['usage']);state['usage_allocated']=usage.stdout.strip();match=re.search(r'Usage rate:\s*([0-9.]+)/hr',usage.stdout)
            if not match or float(match[1])<=0:raise RuntimeError('Could not determine Colab compute-unit rate')
            rate=float(match[1]);state['unit_rate_per_hour']=rate;limit=min(14400,.9*state['unit_ceiling']/rate*3600);state['wall_budget_seconds']=limit;state['state']='uploading';save()
            print('COLAB_ALLOCATED',session,gpu,'rate',rate,'CU/hour',flush=True)
            for i,name in enumerate(package['parts']):
                p=cli(['upload','-s',session,name,f'/content/uv-input-{i:03d}'],timeout=300)
                if p.returncode:raise RuntimeError('Colab upload failed: '+p.stdout[-1000:])
                Path(name).unlink()
            state['state']='running_remote';save();print('COLAB_UPLOADED',package['upload_bytes'],'bytes;starting gated experiment',flush=True)
            args=['colab','exec','-s',session,'-f',str(repo/'scripts/colab_difix_remote.py'),'--timeout','0','--env',f"UV_UPLOAD_PARTS={len(package['parts'])}",'--env',f"UV_UPLOAD_SHA256={package['archive_sha256']}",'--env',f'UV_MAX_SECONDS={limit}','--env',f'UV_GPU={gpu}','--env',f'UV_UNIT_RATE={rate}','--env',f"UV_UNIT_CEILING={state['unit_ceiling']}"]
            from tools.colab_recovery import monitor
            with path.with_suffix('.exec.log').open('a',buffering=1) as execution_log:
                process=subprocess.Popen(args,stdout=execution_log,stderr=subprocess.STDOUT,text=True)
                state['exec_cli_pid']=process.pid;save()
                monitor(cli,session,result_dir,process,limit,state,save)
                # Close only the local client after the worker terminates or its
                # bounded recovery/deadline expires; VM release remains below.
                if process.poll() is None:
                    process.terminate()
                    try:process.wait(timeout=10)
                    except subprocess.TimeoutExpired:process.kill();process.wait(timeout=10)

        except Exception as error:
            state.update(state='failed',error=str(error),classification=state.get('classification') or 'INFRASTRUCTURE_FAILED');save();print('COLAB_CONTROLLER_ERROR',str(error),flush=True)
        finally:
            if allocated:
                try:
                    from tools.colab_recovery import sync_checkpoint
                    backup=sync_checkpoint(cli,session,result_dir,state.get('verified_checkpoint',{}).get('step',-1))
                    if backup:state['verified_checkpoint']=backup;save()
                except Exception as error:state['checkpoint_backup_error']=str(error);save()
                try:
                    archive=result_dir/'critical_return.tar.gz';receipt=state.get('return_archive')
                    if receipt and receipt.get('parts'):
                        from tools.colab_recovery import download_archive
                        download_archive(cli,session,receipt,archive)
                    else:
                        p=cli(['download','-s',session,'/content/unrealityview-difix-return.tar.gz',str(archive)],timeout=600)
                        if p.returncode:raise RuntimeError('Critical artifact download failed: '+p.stdout[-1200:])
                    if receipt and (archive.stat().st_size!=receipt['bytes'] or sha(archive)!=receipt['sha256']):raise ValueError('Downloaded return archive checksum mismatch')
                    root=extract_return(archive,result_dir);state['result_dir']=str(root);state['returned_bytes']=archive.stat().st_size;archive.unlink();save()
                except Exception as error:state['artifact_error']=str(error);save()
            # Release only this task's runtime, including ambiguous allocation errors.
            state['released_verified']=False
            for attempt in range(3):
                try:
                    stopped=cli(['stop','-s',session],timeout=90)
                    state['release_exit_code']=stopped.returncode;state['release_message']=stopped.stdout.strip()
                    state['released_verified']=stopped.returncode==0
                except Exception as error:state['release_error']=str(error)
                save()
                if state['released_verified']:break
            try:state['usage_after']=cli(['usage'],timeout=30).stdout.strip()
            except Exception as error:state['usage_after_error']=str(error)
            save();log.close()
            # Uploaded parts are regenerable and should not fill the user's disk.
            shutil.rmtree(package['parts_dir'],ignore_errors=True);shutil.rmtree(package['stage'],ignore_errors=True)
            if awake_guard is not None and awake_guard.poll() is None:awake_guard.terminate();awake_guard.wait(timeout=10)
        if root is None:
            state['state']='failed_with_checkpoint' if state.get('verified_checkpoint') else 'failed';save()
        if root is not None and state.get('released_verified'):
            verification=verify(root,state['classification']);state['verification']=verification;state['state']='complete' if verification.get('complete') or verification.get('scientific_gate_stop') else 'needs_review';save();publish(repo,root,state,verification);state['published']=True;save()
        research_path=repo/'.private/RESEARCH_STATE.json';research=json.loads(research_path.read_text());research['active_experiment'].update(state='completed' if state.get('verification',{}).get('complete') or state.get('verification',{}).get('scientific_gate_stop') else 'failed',job_ref=session,backend='colab',output_ref=str(RESULT),last_checked_at=datetime.now(timezone.utc).isoformat());atomic_json(research_path,research)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--state',type=Path,required=True);p.add_argument('--gpu',choices=['L4','A100'],required=True);p.add_argument('--resume-directory',type=Path);a=p.parse_args();run(a.state,a.gpu,a.resume_directory)
