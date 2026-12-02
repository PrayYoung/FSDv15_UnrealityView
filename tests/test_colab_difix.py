import io,tarfile
import pytest
from tools.colab_difix_pilot import Parts,extract_return


def test_bounded_parts_reconstruct_exact_stream(tmp_path):
    data=bytes(range(251))*100;writer=Parts(tmp_path,size=4096)
    writer.write(data[:13]);writer.write(data[13:]);writer.close()
    assert b''.join(p.read_bytes() for p in writer.paths)==data
    assert all(p.stat().st_size<=4096 for p in writer.paths)
    import hashlib
    assert writer.digest.hexdigest()==hashlib.sha256(data).hexdigest() and writer.total==len(data)


def test_return_extraction_rejects_links_and_traversal(tmp_path):
    for name,link in (('../bad',False),('difix_taesd_return/bad',True),('/absolute',False)):
        archive=tmp_path/'return.tar.gz'
        with tarfile.open(archive,'w:gz') as tar:
            member=tarfile.TarInfo(name);member.size=0
            if link:member.type=tarfile.SYMTYPE;member.linkname='/etc/passwd'
            tar.addfile(member,io.BytesIO(b''))
        with pytest.raises(ValueError,match='Unsafe'):extract_return(archive,tmp_path/'out')


def test_valid_return_extraction(tmp_path):
    archive=tmp_path/'return.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        member=tarfile.TarInfo('difix_taesd_return/summary.json');data=b'{}';member.size=len(data);tar.addfile(member,io.BytesIO(data))
    root=extract_return(archive,tmp_path/'out')
    assert (root/'summary.json').read_bytes()==b'{}'


def test_connection_drop_preserves_worker_until_archive_ready(tmp_path,monkeypatch):
    from tools.colab_recovery import monitor
    ticks=[0.];workers=iter([{'state':'running'},{'state':'archive_ready','exit_code':0,'archive':{'bytes':2,'sha256':'ok'}}]);state={};saved=[]
    def read(cli,session,remote,local):
        if remote.endswith('uv-worker-state.json'):return next(workers)
        return {'stage':'training','completed_updates':600}
    monkeypatch.setattr('tools.colab_recovery.download_json',read)
    monkeypatch.setattr('tools.colab_recovery.sync_checkpoint',lambda *args:None)
    class Disconnected:
        def poll(self):return 1
    monitor(lambda *a,**kw:pytest.fail('No runtime stop or resubmission allowed'), 'session',tmp_path,Disconnected(),1000,state,lambda:saved.append(dict(state)),sleep=lambda seconds:ticks.__setitem__(0,ticks[0]+seconds),clock=lambda:ticks[0])
    assert state['connection_recovery_active'] and state['classification']=='SUCCESS'
    assert state['worker_exit_code']==0 and ticks[0]==60


def test_checkpoint_backup_roundtrip_and_corruption_preserves_previous(tmp_path):
    import json,shutil,subprocess,torch
    from safetensors.torch import save_file
    from unrealityview.runtime.training_recovery import save_recovery
    from tools.colab_recovery import sync_checkpoint,REMOTE
    remote=tmp_path/'remote';remote.mkdir();local=tmp_path/'local'
    class Model(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(2,3))
        def adapter_state(self):return {'weight':self.weight.detach().clone()}
    model=Model();optimizer=torch.optim.AdamW(model.parameters());model.weight.sum().backward();optimizer.step()
    (remote/'parameters.json').write_text(json.dumps({'shapes':{'weight':[2,3]}}));(remote/'best_checkpoint.json').write_text(json.dumps({'step':0}))
    save_file(model.adapter_state(),str(remote/'best_val_ema.safetensors'))
    def cli(args,timeout=0):
        source=remote/args[-2].removeprefix(REMOTE);target=args[-1]
        if not source.exists():return subprocess.CompletedProcess(args,1,'missing')
        shutil.copy2(source,target);return subprocess.CompletedProcess(args,0,'ok')
    def snapshot(step):save_recovery(remote,model,optimizer,model.adapter_state(),step,1.,[],[],'taesd',{},part_bytes=1024)
    snapshot(300);receipt=sync_checkpoint(cli,'session',local)
    assert receipt['step']==300
    restored=torch.load(local/'latest_checkpoint/resume_latest.pt',weights_only=False)
    assert restored['optimizer']['state'] and restored['step']==300
    torch.testing.assert_close(restored['parameters']['weight'],model.weight)
    assert sync_checkpoint(cli,'session',local,300) is None
    snapshot(600);record=json.loads((remote/'recovery_manifest.json').read_text());(remote/record['parts'][0]['name']).write_bytes(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):sync_checkpoint(cli,'session',local,300)
    assert torch.load(local/'latest_checkpoint/resume_latest.pt',weights_only=False)['step']==300


def test_checkpoint_retains_only_two_remote_generations(tmp_path):
    import json,torch
    from unrealityview.runtime.training_recovery import save_recovery
    class Model:
        def adapter_state(self):return {'x':torch.ones(2)}
    model=Model();optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    for step in (0,300,600):save_recovery(tmp_path,model,optimizer,model.adapter_state(),step,1.,[],[],'taesd',{},part_bytes=1024)
    assert sorted(p.name for p in (tmp_path/'recovery').iterdir())==['bundle-0300','bundle-0600']
    assert json.loads((tmp_path/'recovery_manifest.json').read_text())['step']==600


def test_chunked_final_return_checks_integrity_before_replacing(tmp_path):
    import hashlib,subprocess
    from tools.colab_recovery import download_archive
    blocks=[b'critical',b'weights'];whole=b''.join(blocks)
    receipt={'bytes':len(whole),'sha256':hashlib.sha256(whole).hexdigest(),'parts':[{'remote_path':f'/content/uv-final-return/part-{i:03d}','bytes':len(x),'sha256':hashlib.sha256(x).hexdigest()} for i,x in enumerate(blocks)]}
    corrupt=[False]
    def cli(args,timeout=0):
        i=int(args[-2].rsplit('-',1)[1]);Path(args[-1]).write_bytes(b'broken' if corrupt[0] else blocks[i]);return subprocess.CompletedProcess(args,0,'')
    from pathlib import Path
    dest=tmp_path/'archive.tar.gz';download_archive(cli,'session',receipt,dest);assert dest.read_bytes()==whole
    corrupt[0]=True
    with pytest.raises(ValueError,match='integrity'):download_archive(cli,'session',receipt,dest)
    assert dest.read_bytes()==whole and not dest.with_suffix('.partial').exists()


def test_transient_progress_timeout_does_not_stop_running_worker(tmp_path,monkeypatch):
    import json,subprocess
    from pathlib import Path
    from tools.colab_recovery import monitor
    state={};ticks=[0.];reads=[0]
    class Process:
        def poll(self):return None
    def cli(args,timeout=0):
        remote=args[-2];local=Path(args[-1])
        if remote.endswith('progress.json'):raise subprocess.TimeoutExpired(args,30)
        if remote.endswith('recovery_manifest.json'):return subprocess.CompletedProcess(args,1,'not written yet')
        reads[0]+=1
        value={'state':'running'} if reads[0]==1 else {'state':'archive_ready','exit_code':0,'archive':{'bytes':0,'sha256':'test'}}
        local.write_text(json.dumps(value));return subprocess.CompletedProcess(args,0,'')
    monitor(cli,'session',tmp_path,Process(),600,state,lambda:None,sleep=lambda seconds:ticks.__setitem__(0,ticks[0]+seconds),clock=lambda:ticks[0])
    assert state['classification']=='SUCCESS' and state['worker_exit_code']==0 and ticks[0]==60


def test_status_read_failure_is_unavailable_not_a_worker_failure(tmp_path):
    import subprocess
    from tools.colab_recovery import download_json
    for error in (subprocess.TimeoutExpired('colab',30),OSError('temporary IO')):
        def cli(*args,**kwargs):raise error
        assert download_json(cli,'session','/content/status.json',tmp_path/'status.json') is None


def test_vast_keeps_resumable_state_without_colab_chunk_duplicates(tmp_path,monkeypatch):
    import torch
    from unrealityview.runtime.training_recovery import save_recovery
    monkeypatch.setenv('UNREALITY_RECOVERY_CHUNKS','0')
    class Model:
        def adapter_state(self):return {'x':torch.ones(2)}
    model=Model();optimizer=torch.optim.AdamW([torch.nn.Parameter(torch.ones(2))])
    save_recovery(tmp_path,model,optimizer,model.adapter_state(),300,1.,[],[],'taesd',{})
    assert (tmp_path/'resume_latest.pt').exists()
    assert not (tmp_path/'recovery').exists() and not (tmp_path/'recovery_manifest.json').exists()
    assert torch.load(tmp_path/'resume_latest.pt',weights_only=False)['step']==300
