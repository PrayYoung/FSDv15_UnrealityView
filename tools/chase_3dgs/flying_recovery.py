"""Retain one completed reconstruction only until its paired cache is verified."""
import argparse,gzip,hashlib,json,shutil
from pathlib import Path
from unrealityview.data.cache import atomic_json


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def verify_final_model(path):
    import torch
    import numpy as np
    # The pinned trainer iterates np.arange: its saved step is np.int64.
    # Permit that exact scalar encoding without unrestricted pickle loading.
    with torch.serialization.safe_globals([np.core.multiarray.scalar,np.dtype,type(np.dtype(np.int64))]):
        state=torch.load(path,map_location='cpu',weights_only=True)
    if not isinstance(state,dict) or state.get('step')!=20000 or not isinstance(state.get('models'),dict) or not state['models']:
        raise ValueError('Recovery requires a complete step-20000 model checkpoint')
    count=0
    def visit(value):
        nonlocal count
        if isinstance(value,torch.Tensor):
            count+=1
            if value.is_floating_point() and not torch.isfinite(value).all():raise ValueError('Nonfinite recovery model tensor')
        elif isinstance(value,dict):
            for item in value.values():visit(item)
        elif isinstance(value,(tuple,list)):
            for item in value:visit(item)
    visit(state['models'])
    if not count:raise ValueError('Recovery model contains no tensors')
    return count


def preserve(scratch,output,sequence,recipe):
    checkpoint=Path(scratch)/'fits/chase'/sequence/'checkpoint_final.pth'
    if not checkpoint.is_file():return False
    dest=Path(output)/'recovery'/sequence;dest.mkdir(parents=True,exist_ok=True)
    metadata=dict(sequence=sequence,recipe_hash=recipe,completed_updates=20001,
                  checkpoint_sha256=digest(checkpoint),checkpoint_bytes=checkpoint.stat().st_size,
                  purpose='Final model for evaluation/render recovery, not partial optimizer resume')
    config=checkpoint.parent/'config.yaml'
    if not config.is_file():raise ValueError('Final checkpoint config missing')
    metadata['config_sha256']=digest(config)
    gz=dest/'checkpoint_final.pth.gz';receipt=dest/'receipt.json'
    if receipt.exists() and gz.exists():
        old=json.loads(receipt.read_text())
        if all(old.get(k)==v for k,v in metadata.items()) and digest(gz)==old.get('gzip_sha256'):return True
    metadata['verified_model_tensors']=verify_final_model(checkpoint)
    temp=gz.with_suffix('.tmp')
    with checkpoint.open('rb') as source,temp.open('wb') as target:
        with gzip.GzipFile(fileobj=target,mode='wb',compresslevel=1,mtime=0) as packed:shutil.copyfileobj(source,packed,8*1024*1024)
    temp.replace(gz);shutil.copy2(config,dest/'config.yaml')
    metadata['gzip_sha256']=digest(gz);metadata['gzip_bytes']=gz.stat().st_size
    atomic_json(receipt,metadata);return True


def restore(source,destination,sequence,recipe):
    source=Path(source);dest=Path(destination);r=json.loads((source/'receipt.json').read_text())
    if (r['sequence'],r['recipe_hash'],r['completed_updates'])!=(sequence,recipe,20001):raise ValueError('Recovery identity mismatch')
    if digest(source/'checkpoint_final.pth.gz')!=r['gzip_sha256'] or digest(source/'config.yaml')!=r['config_sha256']:raise ValueError('Recovery checksum mismatch')
    dest.mkdir(parents=True,exist_ok=True);temp=dest/'checkpoint_final.pth.tmp';h=hashlib.sha256();count=0
    try:
        with gzip.open(source/'checkpoint_final.pth.gz','rb') as src,temp.open('wb') as target:
            while block:=src.read(8*1024*1024):
                count+=len(block)
                if count>r['checkpoint_bytes']:raise ValueError('Recovery exceeds declared size')
                h.update(block);target.write(block)
        if count!=r['checkpoint_bytes'] or h.hexdigest()!=r['checkpoint_sha256']:raise ValueError('Recovery checkpoint mismatch')
        verify_final_model(temp)
        final=dest/'checkpoint_final.pth';temp.replace(final);shutil.copy2(source/'config.yaml',dest/'config.yaml');return final
    finally:
        if temp.exists():temp.unlink()


def preserve_pending(root,output):
    root=Path(root);output=Path(output)
    selection=json.loads((root/'configs/flying_export_selection.json').read_text());chunk=json.loads((root/'inputs/chunk.json').read_text())['id']
    recipe=json.loads((output/'recipe.json').read_text())['recipe_hash'] if (output/'recipe.json').exists() else None
    if recipe is None:return
    for item in selection['chunks'][chunk-1]['scenes']:
        seq=item['sequence']
        if not (output/'scenes'/seq/'manifest.json').exists():preserve(root/'.cache/flying/fit'/seq,output,seq,recipe)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True,type=Path);a=p.parse_args();preserve_pending(Path.cwd(),a.output)
