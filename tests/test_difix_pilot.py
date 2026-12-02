import hashlib,json
from types import SimpleNamespace
import pytest
from scripts.seal_return import seal
from tools.remote_runner.artifact_sync import ArtifactError
from tools.difix_taesd_pilot import verify,publish


def test_gate_stop_is_a_scientific_result_without_checkpoint(tmp_path):
    (tmp_path/'summary.json').write_text(json.dumps(dict(status='stopped_at_compatibility_gate',completed_updates=0)))
    (tmp_path/'step_sanity.json').write_text(json.dumps(dict(passed=False)))
    seal(tmp_path);result=verify(tmp_path,'SUCCESS')
    assert result['scientific_gate_stop'] and not result['complete']
    (tmp_path/'summary.json').write_text('{}')
    with pytest.raises(ArtifactError,match='checksum'):verify(tmp_path,'SUCCESS')


def test_difix_publisher_preserves_both_prior_folders_and_keeps_weights_private(tmp_path,monkeypatch):
    repo=tmp_path/'repo';baseline={}
    for name in ('pandaset-hybrid-p25-flying-512','pandaset-hybrid-p25-flying-512-v2'):
        path=repo/'docs/results'/name/'README.md';path.parent.mkdir(parents=True);path.write_text('frozen '+name)
        baseline[str(path.relative_to(repo))]=hashlib.sha256(path.read_bytes()).hexdigest()
    root=tmp_path/'return';root.mkdir();(root/'best_val_ema.safetensors').write_bytes(b'private')
    (root/'prompt_embedding.safetensors').write_bytes(b'private');(root/'step_sanity.json').write_text(json.dumps(dict(passed=False,selected_codec=None)))
    monkeypatch.setattr('tools.difix_taesd_pilot.subprocess.check_output',lambda *a,**kw:'main\n')
    monkeypatch.setattr('tools.difix_taesd_pilot.subprocess.run',lambda *a,**kw:SimpleNamespace(returncode=0))
    publish(repo,root,dict(baseline_files=baseline,classification='SUCCESS'),dict(complete=False))
    out=repo/'docs/results/pandaset-difix-taesd-flying-512'
    assert not list(out.glob('*.safetensors')) and (out/'step_sanity.json').exists()
    first=next(iter(baseline));(repo/first).write_text('changed')
    with pytest.raises(ValueError,match='baseline changed'):publish(repo,root,dict(baseline_files=baseline),{})


def test_vast_resume_publishes_separately_and_never_copies_private_tensors(tmp_path,monkeypatch):
    repo=tmp_path/'repo';prior=repo/'docs/results/pandaset-difix-taesd-flying-512/README.md';prior.parent.mkdir(parents=True);prior.write_text('preserve original diagnosis')
    root=tmp_path/'return';root.mkdir();(root/'resume_receipt.json').write_text('{"resumed_from_step":300}')
    (root/'resume_latest.pt').write_bytes(b'privateoptimizer');(root/'best_val_ema.safetensors').write_bytes(b'privateadapter')
    monkeypatch.setattr('tools.difix_taesd_pilot.subprocess.check_output',lambda *a,**kw:'main\n')
    monkeypatch.setattr('tools.difix_taesd_pilot.subprocess.run',lambda *a,**kw:SimpleNamespace(returncode=0))
    target='docs/results/pandaset-difix-taesd-flying-512/vast-resume300'
    publish(repo,root,dict(baseline_files={},classification='SUCCESS',result_relative_path=target,resumed_from_step=300),dict(complete=False))
    assert prior.read_text()=='preserve original diagnosis'
    assert (repo/target/'resume_receipt.json').exists()
    assert not list((repo/target).glob('*.pt')) and not list((repo/target).glob('*.safetensors'))
