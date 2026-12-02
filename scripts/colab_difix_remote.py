"""Colab CLI kernel entry: verify upload, run frozen job, seal critical return.

The local controller owns runtime release. Only the experiment return is packed;
model downloads, training caches and environment files stay on the runtime.
"""
import hashlib,json,os,shutil,signal,subprocess,sys,tarfile,time,threading
from pathlib import Path

ROOT=Path('/content/unrealityview-difix')
ARCHIVE=Path('/content/unrealityview-difix-return.tar.gz')
STATUS=Path('/content/uv-worker-state.json')

def status(**values):
    values['heartbeat_unix']=time.time();tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(values));tmp.replace(STATUS)

def shutdown_timer(seconds):
    def release():
        from google.colab import runtime
        runtime.unassign()
    timer=threading.Timer(seconds,release);timer.daemon=True;timer.start();return timer

def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def unpack():
    upload=Path('/content/unrealityview-upload.tar')
    with upload.open('wb') as target:
        for i in range(int(os.environ['UV_UPLOAD_PARTS'])):
            part=Path(f'/content/uv-input-{i:03d}')
            with part.open('rb') as source:shutil.copyfileobj(source,target,2**20)
            part.unlink()
    if sha(upload)!=os.environ['UV_UPLOAD_SHA256']:raise ValueError('Colab input archive SHA256 mismatch')
    ROOT.mkdir(parents=True,exist_ok=True)
    with tarfile.open(upload,'r:') as source:
        for member in source:
            p=Path(member.name)
            if p.is_absolute() or '..' in p.parts or not (member.isfile() or member.isdir()):raise ValueError('Unsafe input member')
            source.extract(member,ROOT,filter='data')
    upload.unlink()
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,record in manifest['files'].items():
        path=ROOT/name
        if path.stat().st_size!=record['bytes'] or sha(path)!=record['sha256']:raise ValueError('Transferred source/cache mismatch: '+name)


def main():
    started=time.monotonic();limit=float(os.environ.get('UV_MAX_SECONDS','14400'));code=1;process=None
    output=ROOT/'outputs/difix_taesd_return';log_path=Path('/content/unrealityview-difix-worker.log')
    shutdown_timer(limit+600)
    status(state='running',stage='unpack')
    try:
        unpack();output.mkdir(parents=True,exist_ok=True)
        shutil.copy2(ROOT/'SOURCE_MANIFEST.json',output/'source_manifest.json')
        (output/'backend.json').write_text(json.dumps(dict(backend='colab',requested_gpu=os.environ['UV_GPU'],unit_rate_per_hour=float(os.environ['UV_UNIT_RATE']),unit_ceiling=float(os.environ['UV_UNIT_CEILING']),wall_budget_seconds=limit,latency_hardware_specific=True,training_recipe_unchanged=True),indent=2)+'\n')
        with log_path.open('w',buffering=1) as log:
            for command in (['bash','scripts/difix_setup.sh'],['bash','scripts/difix_taesd_job.sh']):
                remaining=limit-(time.monotonic()-started)
                if remaining<120:raise TimeoutError('Colab wall/compute-unit budget exhausted before next stage')
                env=os.environ.copy();env['UNREALITY_WALL_BUDGET_SECONDS']=str(remaining)
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                stage='setup' if 'setup' in command[-1] else 'experiment';status(state='running',stage=stage,pid=process.pid);print('COLAB_PHASE',stage,flush=True)
                while process.poll() is None:
                    try:process.wait(timeout=min(60,max(1,limit-(time.monotonic()-started))))
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-started>=limit:raise TimeoutError('Colab wall/compute-unit budget reached')
                        path=output/'progress.json'
                        progress=json.loads(path.read_text()) if path.exists() else {'stage':stage}
                        status(state='running',stage=stage,pid=process.pid,progress=progress)
                        print('COLAB_PROGRESS '+json.dumps(progress),flush=True)
                code=process.returncode
                if code:break
        print('COLAB_WORKLOAD_EXIT',code,flush=True)
    except Exception as error:
        print('COLAB_WORKLOAD_ERROR',str(error),flush=True);code=1
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
        if output.exists():
            if log_path.exists():shutil.copy2(log_path,output/'worker.log')
            # Final return contains one latest resume file, not duplicate chunk generations.
            shutil.rmtree(output/'recovery',ignore_errors=True)
            (output/'recovery_manifest.json').unlink(missing_ok=True)
            python=ROOT/'.venv/bin/python'
            seal=subprocess.run([str(python) if python.exists() else sys.executable,str(ROOT/'scripts/seal_return.py'),str(output)],cwd=ROOT,capture_output=True,text=True)
            if seal.returncode:print('COLAB_SEAL_ERROR',seal.stderr[-1000:],flush=True);code=1
            else:
                with tarfile.open(ARCHIVE,'w:gz') as archive:archive.add(output,arcname='difix_taesd_return')
                parts=[];parts_root=Path('/content/uv-final-return');parts_root.mkdir(exist_ok=True)
                with ARCHIVE.open('rb') as source:
                    for i,block in enumerate(iter(lambda:source.read(16*2**20),b'')):
                        part=parts_root/f'part-{i:03d}';part.write_bytes(block)
                        parts.append(dict(remote_path=str(part),bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
                receipt=dict(bytes=ARCHIVE.stat().st_size,sha256=sha(ARCHIVE),remote_path=str(ARCHIVE),parts=parts)
                status(state='archive_ready',exit_code=code,archive=receipt)
                print('COLAB_RETURN_JSON '+json.dumps(receipt),flush=True)
        if not ARCHIVE.exists():status(state='failed',exit_code=code,reason='No sealed return archive')
        # Independent idle lease: release even if the local controller disappears.
        shutdown_timer(600)
        print('COLAB_FINISHED',flush=True)
    if code:raise RuntimeError(f'Difix workload exited{code};critical return prepared when available')


main()
