"""CPU contracts independent of model weights; exact upstream smoke is isolated."""
import json
from pathlib import Path
from types import SimpleNamespace
import pytest
import torch
from torch import nn
from diffusers import DDPMScheduler
from unrealityview.pipeline2.difix_refiner import CompatibleLoRA,DifixRefiner,Codec,interleave,pixel_holes,choose_codec


def test_pairing_and_target_only_mask_identity_gradients():
    class UNet(nn.Module):
        def __init__(self):
            super().__init__();self.conv_in=nn.Conv2d(4,4,3,padding=1);self.to_q=nn.Linear(4,4)
        def forward(self,x,*args,**kwargs):
            h=self.conv_in(x);return (self.to_q(h.permute(0,2,3,1)).permute(0,3,1,2),)
    class Scheduler:
        def set_timesteps(self,**kw):pass
        def scale_model_input(self,z,t):return z
        def step(self,eps,t,z,**kw):return (z-eps,)
    base=UNet();x=torch.randn(4,4,5,7);r=torch.randn_like(x);m=torch.ones(4,1,5,7)
    raw=base(interleave(x,r))[0][::2];model=DifixRefiner(base,Scheduler(),torch.zeros(1,3,4),rank=2,alpha=4)
    pred=model(x,r,m,m);torch.testing.assert_close(pred,x-raw,atol=2e-6,rtol=2e-6)
    captured=[];hook=base.conv_in.register_forward_hook(lambda mod,args,out:captured.append(out))
    with torch.no_grad():model.mask_embed.bias.fill_(2)
    model(x,r,m,m);hook.remove()
    original=nn.functional.conv2d(interleave(x,r),base.conv_in.weight,base.conv_in.bias,padding=1)
    torch.testing.assert_close(captured[0][1::2],original[1::2],atol=0,rtol=0)
    torch.testing.assert_close(captured[0][::2],original[::2]+2)
    model(x,r,m,m).square().mean().backward()
    assert model.mask_embed.weight.grad.abs().sum()>0 and base.to_q.lora_b.grad.abs().sum()>0
    assert base.conv_in.weight.grad is None and model.current_masks is None
    assert interleave(torch.arange(4)[:,None],torch.arange(10,14)[:,None]).flatten().tolist()==[0,10,1,11,2,12,3,13]


def test_fp32_fusion_equivalence_and_old_scale_argument():
    layer=CompatibleLoRA(nn.Linear(13,19),rank=4,alpha=8)
    with torch.no_grad():layer.lora_b.normal_(std=.03)
    x=torch.randn(3,7,13);before=layer(x,1.0);fused=layer.fused()
    torch.testing.assert_close(before,fused(x),atol=2e-6,rtol=2e-6)


def test_pixel_black_holes_mask_sync_and_inputs_untouched():
    torch.manual_seed(8);rgb=torch.ones(16,3,320,512);m=torch.ones(16,1,40,64)
    pixels,mask,obs=pixel_holes(rgb,m,m,1.)
    assert torch.equal(mask,obs) and mask.eq(0).any() and rgb.eq(1).all() and m.eq(1).all()
    expanded=nn.functional.interpolate(mask,scale_factor=8,mode='nearest')
    assert torch.equal(pixels[:,0:1],expanded)


def test_native_rough_context_survives_teacher_encode_and_decoder_gradient():
    class VAE(nn.Module):
        def __init__(self):
            super().__init__();self.p=nn.Parameter(torch.tensor(1.));self.encoder=SimpleNamespace();self.decoder=SimpleNamespace();self.config=SimpleNamespace(scaling_factor=.18215)
        def encode(self,x):
            self.encoder.current_down_blocks=[x.clone()]*4
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda:x))
        def decode(self,z):return SimpleNamespace(sample=z+self.decoder.incoming_skip_acts[0])
    vae=VAE();codec=Codec(vae,True);rough=torch.ones(1,3,4,4)*.3;z,context=codec.encode(rough)
    codec.encode(torch.ones_like(rough)) # overwrites encoder state, must not leak
    z=z.clone().requires_grad_();decoded=codec.decode(z,context)
    torch.testing.assert_close(decoded,(rough*2-1)*2)
    decoded.sum().backward();assert z.grad.abs().sum()>0 and vae.p.grad is None


def test_ddpm_t199_matches_clean_epsilon_algebra_and_is_differentiable():
    config=json.loads(Path('configs/difix_taesd_contract.json').read_text())['scheduler_config']
    s=DDPMScheduler.from_config(config);s.set_timesteps(timesteps=[199]);z=torch.randn(2,4,8,8,requires_grad=True);eps=torch.randn_like(z)
    pred=s.step(eps,199,z,generator=torch.Generator().manual_seed(4)).prev_sample
    alpha=s.alphas_cumprod[199];expected=(z-(1-alpha).sqrt()*eps)/alpha.sqrt()
    torch.testing.assert_close(pred,expected,atol=1e-7,rtol=1e-6);pred.square().mean().backward();assert z.grad.abs().sum()>0


def test_frozen_gate_does_not_relax_after_failure():
    c=json.loads(Path('configs/difix_taesd_flying.json').read_text())
    assert choose_codec(18,20,90,c)=='taesd'
    assert choose_codec(16,20,70,c)=='native_vae'
    assert choose_codec(16,20,81,c) is None
    assert choose_codec(16,18,70,c) is None
    assert choose_codec(float('nan'),20,70,c) is None
