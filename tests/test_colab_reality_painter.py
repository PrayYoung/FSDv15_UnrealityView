import io
import tarfile
from pathlib import Path
import pytest
from tools.colab_reality_painter import extract,run


@pytest.mark.parametrize('name',['../escape','/absolute','other/escape'])
def test_return_extraction_rejects_outside_campaign(tmp_path,name):
    archive=tmp_path/'bad.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        entry=tarfile.TarInfo(name);entry.size=1;tar.addfile(entry,io.BytesIO(b'x'))
    with pytest.raises(ValueError,match='Unsafe return'):extract(archive,tmp_path/'return')


def test_existing_submission_does_not_allocate_or_start_sleep_guard(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);state=tmp_path/'state.json';state.write_text('{}')
    with pytest.raises(ValueError,match='no duplicate submission'):run(state)
