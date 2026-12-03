"""The newly authorized showcase must not overwrite its partial baseline."""
import hashlib
from pathlib import Path
from types import SimpleNamespace
import pytest
from PIL import Image
from tools.unrealityview_demo_pilot import publish,RESULT


def test_v2_partial_publish_preserves_old_media_and_excludes_weights(tmp_path,monkeypatch):
    repo=tmp_path/'repo';old=repo/'docs/results/pandaset-unrealityview-demo-512/hero.png';old.parent.mkdir(parents=True);old.write_bytes(b'frozen-first-run')
    root=tmp_path/'return';root.mkdir();Image.new('RGB',(8,8)).save(root/'preview.png');(root/'private.safetensors').write_bytes(b'private')
    state=dict(baseline_files={str(old.relative_to(repo)):hashlib.sha256(old.read_bytes()).hexdigest()},result_relative_path=str(RESULT),classification='WORKLOAD_FAILED')
    monkeypatch.setattr('tools.unrealityview_demo_pilot.subprocess.run',lambda *a,**kw:SimpleNamespace(returncode=0))
    publish(repo,root,state,dict(complete=False))
    assert old.read_bytes()==b'frozen-first-run' and (repo/RESULT/'preview.png').exists()
    assert not list((repo/RESULT).glob('*.safetensors'))
    state['result_relative_path']='docs/results/pandaset-unrealityview-demo-512'
    with pytest.raises(ValueError,match='overwrite'):publish(repo,root,state,dict(complete=False))
