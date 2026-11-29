import json,subprocess
from types import SimpleNamespace
import pytest
from tools.chase_3dgs.apt_https import rewrite_sources,preflight


def test_ubuntu_sources_keep_suites_components_signatures_and_external_mirrors(tmp_path):
    apt=tmp_path/'apt';(apt/'sources.list.d').mkdir(parents=True)
    legacy=apt/'sources.list';legacy.write_text('deb [signed-by=/key.gpg] http://archive.ubuntu.com/ubuntu jammy main universe\ndeb http://example.org/custom stable main\n')
    modern=apt/'sources.list.d/ubuntu.sources';modern.write_text('Types: deb\nURIs: http://security.ubuntu.com/ubuntu\nSuites: jammy-security\nComponents: main\nSigned-By: /usr/share/keyrings/ubuntu.gpg\n')
    assert rewrite_sources(apt)==2
    assert legacy.read_text()=='deb [signed-by=/key.gpg] https://archive.ubuntu.com/ubuntu jammy main universe\ndeb http://example.org/custom stable main\n'
    assert modern.read_text().endswith('Signed-By: /usr/share/keyrings/ubuntu.gpg\n')
    assert 'URIs: https://security.ubuntu.com/ubuntu' in modern.read_text()
    assert rewrite_sources(apt)==0


def test_https_preflight_is_bounded_and_does_not_suppress_network_failure(tmp_path,monkeypatch):
    calls=[]
    def run(argv,**kw):calls.append((argv,kw));return SimpleNamespace(returncode=0)
    monkeypatch.setattr('tools.chase_3dgs.apt_https.subprocess.run',run)
    receipt=tmp_path/'receipt.json';preflight(tmp_path/'apt','jammy',receipt)
    assert json.loads(receipt.read_text())['status']=='APT_HTTPS_PREFLIGHT_OK'
    assert len(calls)==2 and all(kw['timeout']==25 and '--max-time' in args and '--insecure' not in args for args,kw in calls)
    def fail(argv,**kw):raise subprocess.CalledProcessError(7,argv)
    monkeypatch.setattr('tools.chase_3dgs.apt_https.subprocess.run',fail)
    receipt.unlink()
    with pytest.raises(subprocess.CalledProcessError):preflight(tmp_path/'apt','jammy',receipt)
    assert not receipt.exists()
