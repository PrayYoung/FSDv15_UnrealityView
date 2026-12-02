"""Atomic private training recovery snapshots; keep two remote generations."""
import hashlib,json,random,shutil,tarfile
from pathlib import Path
import numpy as np
import torch
from unrealityview.data.cache import atomic_json


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as file:
        for block in iter(lambda:file.read(2**20),b''):digest.update(block)
    return digest.hexdigest()


def cpu(value):
    if isinstance(value,torch.Tensor):return value.detach().cpu().clone()
    if isinstance(value,dict):return {k:cpu(v) for k,v in value.items()}
    if isinstance(value,list):return [cpu(v) for v in value]
    if isinstance(value,tuple):return tuple(cpu(v) for v in value)
    return value


def save_recovery(output,model,optimizer,ema,step,best,curve,train_curve,codec,config,part_bytes=16*2**20):
    output=Path(output);temporary=output/'resume_latest.tmp'
    state=dict(format='unrealityview-difix-resume-v1',step=step,parameters=model.adapter_state(),optimizer=cpu(optimizer.state_dict()),ema=cpu(ema),best=best,validation_curve=curve,training_curve=train_curve,codec=codec,config=config,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    torch.save(state,temporary);temporary.replace(output/'resume_latest.pt')
    root=output/'recovery';root.mkdir(exist_ok=True);generation=root/f'bundle-{step:04d}';generation.mkdir(exist_ok=True)
    archive=generation/'snapshot.tar.gz'
    names=('resume_latest.pt','best_val_ema.safetensors','best_checkpoint.json','parameters.json','run_config.json','validation_curve.json','training_curve.json','step_sanity.json','cuda_preflight.json','prompt_embedding.safetensors','data_receipt.json')
    with tarfile.open(archive,'w:gz',compresslevel=1) as tar:
        for name in names:
            if (output/name).exists():tar.add(output/name,arcname='difix_taesd_return/'+name)
    digest=sha(archive);size=archive.stat().st_size;parts=[]
    with archive.open('rb') as file:
        for i,block in enumerate(iter(lambda:file.read(part_bytes),b'')):
            path=generation/f'part-{i:03d}';path.write_bytes(block)
            parts.append(dict(name=str(path.relative_to(output)),bytes=len(block),sha256=hashlib.sha256(block).hexdigest()))
    archive.unlink();atomic_json(output/'recovery_manifest.json',dict(step=step,archive_bytes=size,archive_sha256=digest,parts=parts))
    for old in sorted(root.glob('bundle-*'))[:-2]:shutil.rmtree(old)
