import io
import tarfile
from pathlib import Path
import pytest
from tools.colab_reality_painter import extract,run,validate_campaign_return
from scripts.seal_return import seal
from tools.remote_runner.artifact_sync import validate_return
import json


@pytest.mark.parametrize('name',['../escape','/absolute','other/escape'])
def test_return_extraction_rejects_outside_campaign(tmp_path,name):
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        entry=tarfile.TarInfo(name);entry.size=1;tar.addfile(entry,io.BytesIO(b'x'))
    with pytest.raises(ValueError,match='Unsafe return'):extract(archive,tmp_path/'return')


def test_existing_submission_does_not_allocate_or_start_sleep_guard(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);state=tmp_path/'state.json';state.write_text('{}')
    with pytest.raises(ValueError,match='no duplicate submission'):run(state)


def test_nested_seals_and_narrow_legacy_compatibility(tmp_path):
    for name in ('reality_v4','painter'):
        child=tmp_path/name;child.mkdir();(child/'summary.json').write_text('{"status":"test"}');seal(child)
    seal(tmp_path);validate_return(tmp_path)
    assert not validate_campaign_return(tmp_path)['legacy_nested_seal']
    p=tmp_path/'artifact_manifest.json';m=json.loads(p.read_text())
    for name in ('reality_v4','painter'):del m['files'][name+'/artifact_manifest.json']
    p.write_text(json.dumps(m));assert validate_campaign_return(tmp_path)['legacy_nested_seal']
    (tmp_path/'painter/summary.json').write_text('corrupt')
    with pytest.raises(Exception,match='checksum'):validate_campaign_return(tmp_path)


def test_legacy_seal_never_accepts_unexpected_extra_file(tmp_path):
    for name in ('reality_v4','painter'):
        child=tmp_path/name;child.mkdir();(child/'summary.json').write_text('{}');seal(child)
    seal(tmp_path);p=tmp_path/'artifact_manifest.json';m=json.loads(p.read_text())
    for name in ('reality_v4','painter'):del m['files'][name+'/artifact_manifest.json']
    p.write_text(json.dumps(m));(tmp_path/'extra.txt').write_text('unsealed')
    with pytest.raises(Exception,match='file set'):validate_campaign_return(tmp_path)
