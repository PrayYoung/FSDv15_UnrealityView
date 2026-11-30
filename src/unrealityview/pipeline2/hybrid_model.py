"""Stateless 1600-token flying-view residual refiner; no generated history."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from unrealityview.pipeline2.model import StatelessPixArt,fourier_rays


def unpatchify(tokens,height,width,channels):
    if height%2 or width%2 or tokens.shape[1]!=(height//2)*(width//2):raise ValueError('Invalid dynamic patch grid')
    x=tokens.reshape(len(tokens),height//2,width//2,2,2,channels)
    return torch.einsum('nhwpqc->nchpwq',x).reshape(len(tokens),channels,height,width)


class HybridPixArt(StatelessPixArt):
    def __init__(self,backbone,rank=16,alpha=32,checkpoint_blocks=True):
        super().__init__(backbone,rank,alpha,checkpoint_blocks)
        dimension=backbone.config.num_attention_heads*backbone.config.attention_head_dim
        self.cond_embed=nn.Conv2d(6,dimension,2,2)
        nn.init.zeros_(self.cond_embed.weight);nn.init.zeros_(self.cond_embed.bias)
        self.res_head=nn.Conv2d(4,4,1)
        with torch.no_grad():self.res_head.weight.copy_(torch.eye(4).reshape(4,4,1,1)*.1);self.res_head.bias.zero_()

    def forward(self,rough,mask,observed,eps,cameras,camera_rays,target_rays,input_perturbation=None):
        b,c,h,w=rough.shape
        if c!=4 or cameras.shape[1:]!=(6,4,20,32) or (h,w)!=(40,64):raise ValueError('Hybrid512 cache contract mismatch')
        if mask.shape!=(b,1,h,w) or observed.shape!=mask.shape or eps.shape!=rough.shape:raise ValueError('Mask/noise shape mismatch')
        base=self.backbone;skip=rough*mask
        perturbation=0 if input_perturbation is None else input_perturbation*mask
        z_in=skip+perturbation+eps*(1-mask)
        targets=base.pos_embed(z_in)
        conditions=torch.cat((eps*(1-mask),mask,observed),1)
        targets=targets+self.cond_embed(conditions).flatten(2).transpose(1,2).to(targets)
        cam=base.pos_embed(cameras.flatten(0,1)).reshape(b,6,160,-1)
        cam=cam+self.role_emb(torch.arange(6,device=rough.device))[None,:,None].to(cam)
        cam=cam+self.ray_mlp(fourier_rays(camera_rays).to(self.ray_mlp[0].weight.dtype)).to(cam)
        targets=targets+self.role_emb.weight[6].to(targets)+self.ray_mlp(fourier_rays(target_rays).to(self.ray_mlp[0].weight.dtype)).to(targets)
        hidden=torch.cat((targets,cam.flatten(1,2)),1)
        if hidden.shape[1]!=1600:raise ValueError('Expected640target+960camera tokens')
        t=torch.full((b,),999,device=rough.device,dtype=torch.long)
        cond={'resolution':rough.new_tensor([[320,512]]).expand(b,-1),'aspect_ratio':rough.new_full((b,1),320/512)}
        modulation,embedded=base.adaln_single(t,cond,batch_size=b,hidden_dtype=hidden.dtype)
        caption=base.caption_projection(self.null_caption.expand(b,-1,-1))
        for block in base.transformer_blocks:
            def apply(value,block=block):
                return block(value,attention_mask=None,encoder_hidden_states=caption,encoder_attention_mask=None,timestep=modulation,cross_attention_kwargs=None,class_labels=None)
            hidden=checkpoint(apply,hidden,use_reentrant=False) if self.training and self.checkpoint_blocks else apply(hidden)
        hidden=hidden[:,:h*w//4];shift,scale=(base.scale_shift_table[None]+embedded[:,None]).chunk(2,1)
        hidden=base.norm_out(hidden)*(1+scale)+shift
        # Explicit residual semantics: first four raw pretrained output channels.
        dit_out=unpatchify(base.proj_out(hidden),h,w,base.out_channels)[:,:4]
        return skip+self.res_head(dit_out)
