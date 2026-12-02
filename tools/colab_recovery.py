"""HTTP-based critical checkpoint recovery independent of Colab's websocket."""
import json,shutil,subprocess,tempfile
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file
from tools.colab_difix_pilot import sha,extract_return

REMOTE='/content/unrealityview-difix/outputs/difix_taesd_return/'


def download_json(cli,session,remote,local):
    local=Path(local);local.parent.mkdir(parents=True,exist_ok=True)
    try:
        p=cli(['download','-s',session,remote,str(local)],timeout=30)
        if p.returncode:return None
        return json.loads(local.read_text())
    except (subprocess.TimeoutExpired,OSError,ValueError):
        # An unavailable status snapshot is not a worker failure. The monitor's
        # last-contact/deadline policy decides when recovery is exhausted.
        return None


def sync_checkpoint(cli,session,directory,previous=-1):
    directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
    manifest=download_json(cli,session,REMOTE+'recovery_manifest.json',directory/'recovery_manifest.remote.json')
    if not manifest or manifest['step']<=previous:return None
    with tempfile.TemporaryDirectory(prefix='checkpoint-',dir=directory) as temp:
        temp=Path(temp);archive=temp/'snapshot.tar.gz'
        with archive.open('wb') as merged:
            for i,part in enumerate(manifest['parts']):
                name=Path(part['name'])
                if name.is_absolute() or '..' in name.parts or name.parts[0]!='recovery':raise ValueError('Unsafe checkpoint part')
                path=temp/f'part-{i:03d}';p=cli(['download','-s',session,REMOTE+part['name'],str(path)],timeout=120)
                if p.returncode or path.stat().st_size!=part['bytes'] or sha(path)!=part['sha256']:raise ValueError('Checkpoint transfer failed checksum/size')
                with path.open('rb') as source:shutil.copyfileobj(source,merged,2**20)
                path.unlink()
        if archive.stat().st_size!=manifest['archive_bytes'] or sha(archive)!=manifest['archive_sha256']:raise ValueError('Recovery archive integrity failed')
        root=extract_return(archive,temp)
        state=torch.load(root/'resume_latest.pt',map_location='cpu',weights_only=False)
        if state.get('format')!='unrealityview-difix-resume-v1' or state['step']!=manifest['step'] or not all(k in state for k in ('optimizer','ema','python_rng','numpy_rng','torch_rng','cuda_rng')):raise ValueError('Invalid resumable state')
        if not all(torch.isfinite(t).all() for t in state['parameters'].values()):raise ValueError('Nonfinite recovery weights')
        weights=load_file(str(root/'best_val_ema.safetensors'));shapes=json.loads((root/'parameters.json').read_text())['shapes']
        if set(weights)!=set(shapes) or any(list(t.shape)!=shapes[n] or not torch.isfinite(t).all() for n,t in weights.items()):raise ValueError('Invalid best adapter backup')
        old=directory/'previous_checkpoint';latest=directory/'latest_checkpoint'
        if old.exists():shutil.rmtree(old)
        if latest.exists():latest.rename(old)
        root.rename(latest)
        if old.exists():shutil.rmtree(old)
        return dict(step=state['step'],best_step=json.loads((latest/'best_checkpoint.json').read_text())['step'],directory=str(latest),archive_bytes=manifest['archive_bytes'],archive_sha256=manifest['archive_sha256'])


def monitor(cli,session,directory,process,limit,state,save,sleep=__import__('time').sleep,clock=__import__('time').monotonic):
    """CLI exit is not worker exit. Use HTTP status, deadline and verified backups."""
    directory=Path(directory);started=clock();last_contact=started;last_checkpoint=state.get('verified_checkpoint',{}).get('step',-1);last_print=None
    while clock()-started<limit+120:
        worker=download_json(cli,session,'/content/uv-worker-state.json',directory/'worker_state.remote.json')
        if worker:
            last_contact=clock();state['worker_status']=worker
            if worker.get('state')=='archive_ready':
                state.update(return_archive=worker['archive'],classification='SUCCESS' if worker['exit_code']==0 else 'WORKLOAD_FAILED',worker_exit_code=worker['exit_code']);save();return
            if worker.get('state')=='failed':state.update(classification='WORKLOAD_FAILED',error=worker.get('reason'));save();return
        try:
            receipt=sync_checkpoint(cli,session,directory,last_checkpoint)
            if receipt:
                state['verified_checkpoint']=receipt;last_checkpoint=receipt['step'];print('COLAB_CHECKPOINT_BACKED_UP',receipt['step'],flush=True)
        except Exception as error:state['checkpoint_backup_error']=str(error)
        progress=download_json(cli,session,REMOTE+'progress.json',directory/'progress.remote.json')
        if progress:
            state['last_progress']=progress;key=(progress.get('stage'),progress.get('completed_updates',0)//150)
            if key!=last_print:print('COLAB_PROGRESS '+json.dumps(progress),flush=True);last_print=key
        exit_code=process.poll()
        if exit_code is not None:
            state['exec_cli_exit_code']=exit_code
            if exit_code and not state.get('connection_recovery_active'):
                state['connection_recovery_active']=True;print('COLAB_CONNECTION_RECOVERY: preserving runtime and using HTTP status/artifacts',flush=True)
        save()
        if clock()-last_contact>600:
            state.update(classification='INFRASTRUCTURE_FAILED',error='Worker status unavailable for ten minutes; recovery deadline reached');save();return
        sleep(60)
    state.update(classification='INFRASTRUCTURE_FAILED',error='Experiment deadline reached; recover partial checkpoint before release');save()


def download_archive(cli,session,receipt,destination):
    destination=Path(destination);partial=destination.with_suffix('.partial')
    try:
        with partial.open('wb') as merged:
            for index,part in enumerate(receipt['parts']):
                name=Path(part['remote_path'])
                if name.parent!=Path('/content/uv-final-return') or name.name!=f'part-{index:03d}':raise ValueError('Unsafe final archive part')
                path=destination.with_suffix('.chunk')
                p=cli(['download','-s',session,str(name),str(path)],timeout=120)
                if p.returncode or path.stat().st_size!=part['bytes'] or sha(path)!=part['sha256']:raise ValueError('Final return part integrity failed')
                with path.open('rb') as source:shutil.copyfileobj(source,merged,2**20)
                path.unlink()
        if partial.stat().st_size!=receipt['bytes'] or sha(partial)!=receipt['sha256']:raise ValueError('Final archive integrity failed')
        partial.replace(destination)
    finally:
        partial.unlink(missing_ok=True);destination.with_suffix('.chunk').unlink(missing_ok=True)
