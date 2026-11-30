import json,os
from pathlib import Path
from types import SimpleNamespace
import pytest
from tools.chase_3dgs.flying_recovery import preserve,restore
from tools.chase_3dgs.fitting_watchdog import stale_progress
from tools.chase_3dgs.flying_campaign import remaining_budget


def test_final_checkpoint_roundtrip_identity_and_corruption(tmp_path):
    fit=tmp_path/'fit';p=fit/'fits/chase/034';p.mkdir(parents=True)
    (p/'checkpoint_15000.pth').write_bytes(b'partial')
    output=tmp_path/'return'
    assert not preserve(fit,output,'034','recipe')
    import torch,numpy as np
    torch.save(dict(step=np.int64(20000),models=dict(Background=dict(points=torch.randn(200,3)))),p/'checkpoint_final.pth')
    data=(p/'checkpoint_final.pth').read_bytes();(p/'config.yaml').write_text('seed: 42\n')
    assert preserve(fit,output,'034','recipe')
    recovery=output/'recovery/034';receipt=json.loads((recovery/'receipt.json').read_text())
    assert receipt['completed_updates']==20001 and receipt['checkpoint_bytes']==len(data)
    checkpoint=restore(recovery,tmp_path/'restored','034','recipe');assert checkpoint.read_bytes()==data
    assert preserve(fit,output,'034','recipe') # Idempotent finalizer.
    with pytest.raises(ValueError,match='identity'):restore(recovery,tmp_path/'wrong','034','other-recipe')
    with (recovery/'checkpoint_final.pth.gz').open('ab') as f:f.write(b'corrupt')
    with pytest.raises(ValueError,match='checksum'):restore(recovery,tmp_path/'wrong','034','recipe')
    assert not list(output.rglob('checkpoint_15000*'))


def test_speed_guard_rejects_slow_updates_and_records_gpu_diagnostics(tmp_path,monkeypatch):
    import numpy as np
    from unrealityview.runtime import fitting_guard as g
    monkeypatch.setenv('UNREALITY_MAX_FIT_STEP_SECONDS','.25');target=tmp_path/'speed.json';monkeypatch.setenv('UNREALITY_FIT_SPEED_FILE',str(target))
    monkeypatch.setattr(g.subprocess,'run',lambda *a,**k:SimpleNamespace(stdout='3090, 20%, low clocks'))
    g._samples.clear();moments=iter(i*.8 for i in range(0,1001,100));monkeypatch.setattr(g.time,'monotonic',lambda:next(moments))
    for step in np.arange(0,1000,100):g.check_fitting_speed(step)
    with pytest.raises(RuntimeError,match='FIT_SPEED_REJECTED'):g.check_fitting_speed(np.int64(1000))
    r=json.loads(target.read_text());assert not r['passed'] and r['median_wall_seconds_per_update']==pytest.approx(.8)
    assert 'gpu_telemetry' in r
    g._samples.clear();moments=iter(i*.1 for i in range(0,1001,100));monkeypatch.setattr(g.time,'monotonic',lambda:next(moments))
    for step in np.arange(0,1001,100):g.check_fitting_speed(step)
    assert json.loads(target.read_text())['passed'];g._samples.clear()


def test_stall_detection_allows_preparation_but_bounds_optimizer_silence(tmp_path):
    progress=tmp_path/'progress.json'
    assert not stale_progress(100,1200,[progress])
    assert stale_progress(100,1301,[progress])
    progress.write_text('{}');os.utime(progress,(1000,1000))
    assert not stale_progress(100,1599,[progress])
    assert stale_progress(100,1601,[progress])
    assert not stale_progress(100,1601,[progress],idle_seconds=1200)


def test_reallocated_budget_includes_failed_attempt_costs_and_total_ceiling():
    c=dict(budget_cap_usd=4.1952,attempts=[dict(approx_cost_usd=.0492),dict(approx_cost_usd=1.646)])
    s=dict(max_total_budget_usd=8,chunks=[dict(attempts=[dict(approx_cost_usd=.9196)]),c,dict(attempts=[])])
    assert remaining_budget(s,c)==2.5
    s['max_total_budget_usd']=3
    assert remaining_budget(s,c)==.3852


def test_search_rejection_is_zero_cost_only_when_no_offer_was_selected(tmp_path,monkeypatch):
    import io
    from tools.chase_3dgs.flying_campaign import terminal_receipt
    path=tmp_path/'metadata.json';meta=dict(status='INFRA_FAILURE',final_classification='INFRASTRUCTURE_FAILED',instance_id=None,instance_created_at=None,attempts=[dict(attempt=1)])
    path.write_text(json.dumps(meta));calls=[]
    def status(argv,**kw):
        calls.append(argv)
        return SimpleNamespace(returncode=1 if '--verify-destroyed' in argv else 0,stdout=f'metadata={path}\n',stderr='')
    monkeypatch.setattr('tools.chase_3dgs.flying_campaign.subprocess.run',status)
    assert terminal_receipt('vast-run','unleased',io.StringIO())[2]==0
    assert calls==[['vast-run','status','unleased','--verify-destroyed'],['vast-run','status','unleased']]
    meta['attempts'][0]['selected_offer']={'id':123};path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError,match='not verified'):terminal_receipt('vast-run','uncertain-create',io.StringIO())
    meta['infrastructure_failure']='Vast API rejected request (HTTP 400): no_such_ask';path.write_text(json.dumps(meta))
    assert terminal_receipt('vast-run','expired-offer',io.StringIO())[2]==0
    meta['infrastructure_failure']='Network timeout during create request';path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError,match='not verified'):terminal_receipt('vast-run','ambiguous-create',io.StringIO())
