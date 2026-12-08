import io,tarfile
import pytest
from tools.colab_brushwork_campaign import extract,result_path,run


def test_existing_state_cannot_allocate(tmp_path,monkeypatch):
    monkeypatch.chdir(tmp_path);p=tmp_path/'state.json';p.write_text('{}')
    with pytest.raises(ValueError,match='duplicate submission'):run(p,'painter_v2')


def test_bad_return_path_rejected(tmp_path):
    p=tmp_path/'return.tar.gz'
    with tarfile.open(p,'w:gz') as archive:
        member=tarfile.TarInfo('../escape');member.size=1;archive.addfile(member,io.BytesIO(b'x'))
    with pytest.raises(ValueError,match='Unsafe'):extract(p,tmp_path/'out')


def test_retry_destinations_preserve_previous_reports():
    for kind in ('painter_v2','depth_accel'):
        assert result_path(kind,retry=True)==result_path(kind)+'-colab-retry1'
        assert result_path(kind,retry=True,backend='vast')==result_path(kind)+'-vast-retry1'
