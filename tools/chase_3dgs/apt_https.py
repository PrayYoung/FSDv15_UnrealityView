"""Use signed Ubuntu repositories over TLS in the disposable GPU container."""
import argparse,json,subprocess
from pathlib import Path

OFFICIAL=('archive.ubuntu.com/ubuntu','security.ubuntu.com/ubuntu','ports.ubuntu.com/ubuntu-ports')


def rewrite_sources(apt):
    apt=Path(apt);paths=[apt/'sources.list']
    paths+=sorted((apt/'sources.list.d').glob('*.list'))+sorted((apt/'sources.list.d').glob('*.sources'))
    changed=0
    for path in paths:
        if not path.is_file():continue
        original=path.read_text();updated=original
        for host in OFFICIAL:updated=updated.replace('http://'+host,'https://'+host)
        if updated!=original:path.write_text(updated);changed+=1
    return changed


def preflight(apt,release,receipt):
    # No insecure TLS/signature bypass, mirror substitution, or cloud API calls.
    changed=rewrite_sources(apt);urls=[f'https://archive.ubuntu.com/ubuntu/dists/{release}/InRelease',f'https://security.ubuntu.com/ubuntu/dists/{release}-security/InRelease']
    for url in urls:
        subprocess.run(['curl','--fail','--location','--silent','--show-error','--connect-timeout','10','--max-time','20','--range','0-0','--output','/dev/null',url],check=True,timeout=25)
    result=dict(status='APT_HTTPS_PREFLIGHT_OK',official_source_files_changed=changed,release=release,signature_verification_unchanged=True,https_endpoints_checked=2)
    p=Path(receipt);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apt',type=Path,default=Path('/etc/apt'));p.add_argument('--release',required=True);p.add_argument('--receipt',type=Path,default=Path('.cache/apt_https_preflight.json'));a=p.parse_args();preflight(a.apt,a.release,a.receipt)
