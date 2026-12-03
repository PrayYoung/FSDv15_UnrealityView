"""Stage only validation caches and the visually selected adapter; no rental."""
import argparse,json,shutil
from pathlib import Path
from datetime import datetime,timezone
from tools.colab_difix_pilot import prepare,sha
from unrealityview.data.cache import atomic_json


def stage(repo,adapter,selection,state_path,result_relative_path="docs/results/pandaset-unrealityview-demo-512-v3"):
    if result_relative_path!="docs/results/pandaset-unrealityview-demo-512-v3":raise ValueError("This revision publishes only to the new v3 result directory")
    repo=Path(repo).resolve();adapter=Path(adapter).resolve();state_path=Path(state_path).resolve()
    if state_path.exists():raise ValueError('Existing demo state must not be replaced')
    if not adapter.is_file():raise ValueError('Missing selected adapter')
    if not selection.get('visual_review_basis'):raise ValueError('Record checkpoint visual selection rationale')
    from safetensors.torch import load_file
    tensors=load_file(str(adapter))
    if not tensors or any(not value.isfinite().all() for value in tensors.values()):raise ValueError('Invalid adapter tensors')
    package=prepare(repo,make_parts=False,backend='vast',allowed_splits=('val',));root=Path(package['stage']);renamed=root.with_name(root.name.replace('unrealityview-colab-','unrealityview-demo-'));root.rename(renamed);root=renamed
    (root/'.gitignore').write_text('.venv/\n.cache/\noutputs/\n__pycache__/\n')
    selection={**selection,'adapter_sha256':sha(adapter),'adapter_bytes':adapter.stat().st_size}
    shutil.copy2(adapter,root/'inputs/model_adapter.safetensors');atomic_json(root/'inputs/checkpoint_selection.json',selection)
    manifest=json.loads((root/'SOURCE_MANIFEST.json').read_text())
    for name in ('inputs/model_adapter.safetensors','inputs/checkpoint_selection.json'):
        p=root/name;manifest['files'][name]=dict(bytes=p.stat().st_size,sha256=sha(p))
    atomic_json(root/'SOURCE_MANIFEST.json',manifest)
    protected={str(p.relative_to(repo)):sha(p) for directory in ('pandaset-hybrid-p25-flying-512','pandaset-hybrid-p25-flying-512-v2','pandaset-difix-taesd-flying-512','pandaset-difix-taesd-sharp-512','pandaset-unrealityview-demo-512','pandaset-unrealityview-demo-512-v2') for p in (repo/'docs/results'/directory).rglob('*') if p.is_file()};protected[str(adapter)]=sha(adapter)
    state=dict(result_relative_path=result_relative_path,repo_root=str(repo),staging_root=str(root),source_commit=package['source_commit'],state='ready',backend='vast',created_at=datetime.now(timezone.utc).isoformat(),max_cost_usd=1.,hourly_ceiling_usd=.30,maximum_paid_attempts=1,cache_upload_bytes=package['cache_upload_bytes'],adapter_upload_bytes=adapter.stat().st_size,checkpoint_selection=selection,baseline_files=protected)
    atomic_json(state_path,state);return state


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--adapter',type=Path,required=True);parser.add_argument('--selection',type=Path,required=True);parser.add_argument('--state',type=Path,required=True);args=parser.parse_args();result=stage(Path.cwd(),args.adapter,json.loads(args.selection.read_text()),args.state);print(json.dumps({k:result[k] for k in ('state','source_commit','cache_upload_bytes','adapter_upload_bytes')}))
