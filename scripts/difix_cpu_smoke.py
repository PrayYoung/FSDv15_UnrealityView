"""Isolated CPU execution of the exact pinned custom UNet/VAE source.

Run with the Difix0.25 runtime, not the project's PixArt0.32 interpreter.
No pretrained weights are downloaded. Source paths are supplied explicitly.
"""
import argparse,hashlib,importlib.util,json
from pathlib import Path
import torch
from diffusers import DDPMScheduler
from unrealityview.pipeline2.difix_refiner import DifixRefiner,Codec


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,required=True);a=p.parse_args();torch.set_num_threads(2);torch.manual_seed(42)
    c=json.loads(Path('configs/difix_taesd_contract.json').read_text())
    for n,s in c['files'].items():
        if hashlib.sha256((a.source/n).read_bytes()).hexdigest()!=s['sha256']:raise ValueError(n)
    unet_module=module(a.source/'unet/unet_2d_condition.py','difix_smoke_unet')
    unet=unet_module.UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,down_block_types=('CrossAttnDownBlock2D','DownBlock2D'),up_block_types=('UpBlock2D','CrossAttnUpBlock2D'),block_out_channels=(32,64),layers_per_block=1,cross_attention_dim=32,attention_head_dim=4,norm_num_groups=8)
    scheduler=DDPMScheduler.from_config(c['scheduler_config']);model=DifixRefiner(unet,scheduler,torch.randn(1,5,32),rank=4,alpha=8)
    unet.enable_gradient_checkpointing();model.train()
    x=torch.randn(2,4,8,8);r=torch.randn_like(x);mask=torch.ones(2,1,8,8)
    output=model(x,r,mask,mask);output.square().mean().backward()
    for n,p in model.named_parameters():
        if n.endswith('lora_b') or n=='mask_embed.weight':
            if p.grad is None or not torch.isfinite(p.grad).all() or not p.grad.abs().sum()>0:raise ValueError('Missing gradients '+n)
    model.eval()
    with torch.no_grad():
        for m in model.modules():
            if hasattr(m,'lora_b'):m.lora_b.normal_(std=.001)
        before=model(x,r,mask,mask);model.fuse();after=model(x,r,mask,mask)
    torch.testing.assert_close(before,after,atol=2e-5,rtol=2e-5)
    del model,unet
    vae_module=module(a.source/'vae/autoencoder_kl.py','difix_smoke_vae')
    vae=vae_module.AutoencoderKL.from_config(c['vae_config']);codec=Codec(vae,True)
    rgb=torch.rand(1,3,32,32);z,context=codec.encode(rgb);codec.encode(torch.ones_like(rgb))
    z=z.detach().requires_grad_();decoded=codec.decode(z,context)
    if decoded.shape!=rgb.shape:raise ValueError('Native VAE shape')
    decoded.square().mean().backward()
    assert z.grad is not None and z.grad.abs().sum()>0 and all(p.grad is None for p in vae.parameters())
    print('PINNED_DIFIX_CPU_SMOKE_OK: pair attention, checkpointed adapter gradients, FP32 fusion, native skip codec gradients')


if __name__=='__main__':main()
