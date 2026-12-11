"""Colab kernel worker: one environment, two jobs, small sealed return and lease."""
import hashlib,json,os,shutil,signal,subprocess,sys,tarfile,threading,time
from pathlib import Path

ROOT=Path('/content/unrealityview-reality-painter')
RETURN=ROOT/'outputs/reality_painter_return'
SCIENCE_KIND=os.environ.get('UV_SCIENCE_KIND')
if SCIENCE_KIND:RETURN=ROOT/'outputs/science_return'
STATUS=Path('/content/uv-reality-painter-state.json')


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def status(**values):
    values['heartbeat_unix']=time.time();tmp=STATUS.with_suffix('.tmp');tmp.write_text(json.dumps(values));tmp.replace(STATUS)


def lease(seconds):
    def release():
        from google.colab import runtime
        runtime.unassign()
    timer=threading.Timer(seconds,release);timer.daemon=True;timer.start()


def unpack():
    upload=Path('/content/uv-reality-painter-upload.tar')
    with upload.open('wb') as stream:
        for i in range(int(os.environ['UV_UPLOAD_PARTS'])):
            part=Path(f'/content/uv-input-{i:03d}')
            with part.open('rb') as source:shutil.copyfileobj(source,stream,2**20)
            part.unlink()
    if sha(upload)!=os.environ['UV_UPLOAD_SHA256']:raise ValueError('Upload SHA256 mismatch')
    ROOT.mkdir(parents=True,exist_ok=True)
    with tarfile.open(upload,'r:') as source:
        for member in source:
            name=Path(member.name)
            if name.is_absolute() or '..' in name.parts or not (member.isfile() or member.isdir()):raise ValueError('Unsafe input member')
            source.extract(member,ROOT,filter='data')
    upload.unlink()
    manifest=json.loads((ROOT/'SOURCE_MANIFEST.json').read_text())
    for name,record in manifest['files'].items():
        file=ROOT/name
        if file.stat().st_size!=record['bytes'] or sha(file)!=record['sha256']:raise ValueError('Input/source mismatch:'+name)


def main():
    started=time.monotonic();limit=float(os.environ['UV_MAX_SECONDS']);process=None;code=1
    lease(limit+600);status(state='running',stage='unpack')
    try:
        unpack();RETURN.mkdir(parents=True,exist_ok=True)
        (RETURN/'backend.json').write_text(json.dumps(dict(backend='colab',requested_gpu=os.environ['UV_GPU'],unit_rate_per_hour=float(os.environ['UV_UNIT_RATE']),unit_ceiling=float(os.environ.get('UV_UNIT_CEILING','6')),wall_budget_seconds=limit)))
        with (RETURN/'worker.log').open('w',buffering=1) as log:
            # Separate children allow an accurate remaining-wall budget at each stage.
            stages=[('setup',['bash','scripts/demo_setup.sh']),
                ('reality_v4',['.venv/bin/python','scripts/benchmark_reality_v4.py','--cache','inputs/flying_scenes','--adapter','inputs/model_adapter.safetensors','--output','outputs/reality_painter_return/reality_v4']),
                ('painter',['.venv/bin/python','scripts/train_painter_lora.py','--cache','inputs/flying_scenes','--adapter','inputs/model_adapter.safetensors','--output','outputs/reality_painter_return/painter'])]
            if SCIENCE_KIND:
                if SCIENCE_KIND not in ('painter_v2','depth_accel','depth_accel_v2','style_distill_v1','native_ingest_v1','style_distill_v2','reserved_test_8scenes'):raise ValueError('Unknown science campaign')
                stages=[('setup',['bash','scripts/demo_setup.sh']),(SCIENCE_KIND,['bash','scripts/science_stage.sh',SCIENCE_KIND])]
            for stage,command in stages:
                remaining=limit-(time.monotonic()-started)
                if remaining<180:raise TimeoutError('Session budget exhausted before next stage')
                env=os.environ.copy();env.update(PYTHONPATH=str(ROOT/'src')+':'+str(ROOT),HF_HOME=str(ROOT/'.cache/huggingface'),HF_HUB_DISABLE_PROGRESS_BARS='1',OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',OPENBLAS_NUM_THREADS='4',UNREALITY_WALL_BUDGET_SECONDS=str(remaining))
                # The existing setup sets LD_LIBRARY_PATH for its child only;
                # invoke workload via the same documented CUDA environment shim.
                if stage!='setup' and not SCIENCE_KIND:
                    command=['bash','scripts/reality_painter_stage.sh',stage]
                process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
                status(state='running',stage=stage,pid=process.pid);print('COLAB_PHASE',stage,flush=True)
                while process.poll() is None:
                    try:process.wait(timeout=min(60,max(1,limit-(time.monotonic()-started))))
                    except subprocess.TimeoutExpired:
                        if time.monotonic()-started>=limit:raise TimeoutError('Colab wall/compute-unit deadline reached')
                        p=(RETURN if SCIENCE_KIND else RETURN/stage)/'progress.json';progress=json.loads(p.read_text()) if p.exists() else {}
                        status(state='running',stage=stage,pid=process.pid,progress=progress)
                code=process.returncode
                if code:break
        print('COLAB_WORKLOAD_EXIT',code,flush=True)
    except Exception as error:
        print('COLAB_WORKLOAD_ERROR',type(error).__name__,str(error),flush=True);code=1
        RETURN.mkdir(parents=True,exist_ok=True);(RETURN/'failure.json').write_text(json.dumps(dict(error=f'{type(error).__name__}: {error}')))
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid,signal.SIGTERM)
            try:process.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(process.pid,signal.SIGKILL);process.wait(timeout=10)
        if RETURN.exists():
            python=ROOT/'.venv/bin/python';executable=str(python) if python.exists() else sys.executable
            for directory in ((RETURN,) if SCIENCE_KIND else (RETURN/'reality_v4',RETURN/'painter',RETURN)):
                if directory.exists() and any(directory.iterdir()):
                    sealed=subprocess.run([executable,str(ROOT/'scripts/seal_return.py'),str(directory)],cwd=ROOT,capture_output=True,text=True)
                    if sealed.returncode:print('COLAB_SEAL_ERROR',sealed.stderr[-1000:],flush=True);code=1
            archive=Path('/content/uv-reality-painter-return.tar.gz')
            with tarfile.open(archive,'w:gz',compresslevel=1) as tar:tar.add(RETURN,arcname=RETURN.name)
            parts=[];part_root=Path('/content/uv-final-return');part_root.mkdir(exist_ok=True)
            with archive.open('rb') as source:
                for index,block in enumerate(iter(lambda:source.read(16*2**20),b'')):
                    part=part_root/f'part-{index:03d}';part.write_bytes(block)
                    parts.append(dict(remote_path=str(part),bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
            receipt=dict(bytes=archive.stat().st_size,sha256=sha(archive),parts=parts)
            status(state='archive_ready',exit_code=code,archive=receipt);print('COLAB_RETURN_JSON '+json.dumps(receipt),flush=True)
        else:status(state='failed',reason='No return directory',exit_code=code)
        lease(600)
    if code:raise RuntimeError('Workload failed; sealed partial evidence is ready when available')


main()
