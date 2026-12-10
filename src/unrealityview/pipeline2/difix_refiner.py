"""Pinned Difix one-step path, explicit adjacent target/reference pairs and codecs.

Native decoder skips belong to the rough input, never to an encoded teacher.
The upstream pipeline is used separately as an executable parity oracle.
"""
import math
import torch
from torch import nn
import torch.nn.functional as F


def interleave(target, reference):
    if target.shape != reference.shape: raise ValueError('View shapes differ')
    return torch.stack((target, reference), 1).flatten(0, 1)


class CompatibleLoRA(nn.Module):
    def __init__(self, base, rank=16, alpha=32):
        super().__init__(); self.base=base.requires_grad_(False); self.factor=alpha/rank
        self.lora_a=nn.Parameter(torch.empty(rank,base.in_features,device=base.weight.device,dtype=torch.float32))
        self.lora_b=nn.Parameter(torch.zeros(base.out_features,rank,device=base.weight.device,dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a,a=math.sqrt(5))
    @property
    def weight(self): return self.base.weight
    @property
    def bias(self): return self.base.bias
    def forward(self,x,scale=1.0):
        y=self.base(x)
        # FP32 trainable storage; autocast handles the matrix multiplies.
        delta=F.linear(F.linear(x.to(self.lora_a.dtype),self.lora_a),self.lora_b)
        return y+delta.to(y.dtype)*(self.factor*scale)
    @torch.no_grad()
    def fused(self):
        self.base.weight.add_((self.lora_b.float()@self.lora_a.float()*self.factor).to(self.base.weight.dtype))
        return self.base


class DifixRefiner(nn.Module):
    def __init__(self,unet,scheduler,prompt,rank=16,alpha=32):
        super().__init__();self.unet=unet.requires_grad_(False);self.scheduler=scheduler
        self.register_buffer('prompt',prompt.detach()); self.current_masks=None;self._view_count=2
        names=[n for n,m in unet.named_modules() if isinstance(m,nn.Linear) and any(n.endswith(s) for s in ('to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2'))]
        if not names: raise ValueError('No UNet adapter targets')
        self.targets=names
        for n in names:
            parent,_,leaf=n.rpartition('.');setattr(unet.get_submodule(parent),leaf,CompatibleLoRA(unet.get_submodule(n),rank,alpha))
        self.mask_embed=nn.Conv2d(2,unet.conv_in.out_channels,3,padding=1,device=unet.conv_in.weight.device,dtype=torch.float32)
        nn.init.zeros_(self.mask_embed.weight);nn.init.zeros_(self.mask_embed.bias)
        self._hook=unet.conv_in.register_forward_hook(self._add_mask)
        self.scheduler.set_timesteps(timesteps=[199],device=prompt.device)
    def _add_mask(self,module,args,out):
        if self.current_masks is None: return out
        delta=self.mask_embed(self.current_masks.float()).to(out.dtype)
        return out+(delta if self._view_count==1 else interleave(delta,torch.zeros_like(delta)))
    def joint_step(self,z, generator=None):
        # Match the oracle's materialized two-view prompt and scheduled tensor.
        # A broadcast (stride-zero) prompt can choose different BF16 CUDA kernels.
        prompt=self.prompt.expand(len(z),-1,-1).contiguous()
        timestep=self.scheduler.timesteps[0]
        eps=self.unet(self.scheduler.scale_model_input(z,timestep),timestep,encoder_hidden_states=prompt,return_dict=False)[0]
        return self.scheduler.step(eps,timestep,z,generator=generator,return_dict=False)[0]
    def forward(self,rough,reference,mask,observed):
        self.current_masks=torch.cat((mask,observed),1)
        try: return self.joint_step(interleave(rough,reference))[::2]
        finally: self.current_masks=None
    def forward_both(self,rough,reference,mask,observed):
        self.current_masks=torch.cat((mask,observed),1)
        try:
            both=self.joint_step(interleave(rough,reference))
            return both[0::2],both[1::2]
        finally:
            self.current_masks=None
    def forward_single_view(self,rough,mask,observed):
        # The entry point imports stylizer before the custom loader patches attention.
        from unrealityview.demo.stylizer import single_view_attention
        self.current_masks=torch.cat((mask,observed),1);self._view_count=1
        try:
            with single_view_attention():return self.joint_step(rough)
        finally:self.current_masks=None;self._view_count=2
    def adapter_state(self):
        return {n:p.detach().cpu().clone() for n,p in self.named_parameters() if p.requires_grad}
    @torch.no_grad()
    def restore_adapter(self,state):
        params=dict(self.named_parameters())
        expected={n for n,p in params.items() if p.requires_grad}
        if set(state)!=expected:raise ValueError('Adapter key mismatch')
        for n,v in state.items():params[n].copy_(v)
    @torch.no_grad()
    def fuse(self):
        for name in self.targets:
            m=self.unet.get_submodule(name)
            if isinstance(m,CompatibleLoRA):
                parent,_,leaf=name.rpartition('.');setattr(self.unet.get_submodule(parent),leaf,m.fused())


class Codec:
    def __init__(self,vae,native=False):
        self.vae=vae.eval().requires_grad_(False);self.native=native
        self.scale=float(vae.config.scaling_factor) if native else 1.
    @torch.no_grad()
    def encode(self,rgb,sample=False,generator=None):
        dtype=next(self.vae.parameters()).dtype
        value=self.vae.encode((rgb.float()*2-1).to(dtype))
        if self.native:
            z=value.latent_dist.sample(generator) if sample else value.latent_dist.mode()
            context=tuple(v.detach() for v in self.vae.encoder.current_down_blocks)
        else:z=value.latents;context=None
        return z*self.scale,context
    def decode(self,z,context=None):
        if self.native:
            if context is None or len(context)!=4:raise ValueError('Native decoder needs four rough-input skips')
            self.vae.decoder.incoming_skip_acts=context
        return self.vae.decode(z/self.scale).sample


def pixel_holes(rgb,mask,observed,probability=.30):
    rgb=rgb.clone();mask=mask.clone();observed=observed.clone();b,_,h,w=mask.shape
    for i in range(b):
        if torch.rand((),device=rgb.device)>=probability:continue
        bh=int(torch.randint(4,13,(),device=rgb.device));bw=int(torch.randint(6,21,(),device=rgb.device))
        if torch.rand((),device=rgb.device)<.5:y=h-bh;x=(w-bw)//2
        else:y=int(torch.randint(h-bh+1,(),device=rgb.device));x=int(torch.randint(w-bw+1,(),device=rgb.device))
        rgb[i,:,y*8:(y+bh)*8,x*8:(x+bw)*8]=0
        mask[i,:,y:y+bh,x:x+bw]=0;observed[i,:,y:y+bh,x:x+bw]=0
    return rgb,mask,observed


def choose_codec(tiny_psnr,native_psnr,native_ms,config):
    finite=all(math.isfinite(v) for v in (tiny_psnr,native_psnr,native_ms))
    if finite and tiny_psnr>=config['taesd_min_psnr_db'] and native_psnr-tiny_psnr<=config['max_taesd_drop_db']:return 'taesd'
    if finite and native_psnr-tiny_psnr>config['max_taesd_drop_db'] and native_psnr>=config['taesd_min_psnr_db'] and native_ms<=config['native_fallback_max_ms']:return 'native_vae'
    return None
