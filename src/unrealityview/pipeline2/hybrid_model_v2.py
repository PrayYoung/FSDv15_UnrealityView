"""Timestep200 epsilon-to-clean polishing, without an output skip or res_head."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from unrealityview.pipeline2.model import StatelessPixArt,fourier_rays
from unrealityview.pipeline2.hybrid_model import unpatchify


def scheduler_constants(scheduler):
    if scheduler.config.prediction_type!='epsilon':raise ValueError('Pinned v2 scheduler must predict epsilon')
    alpha_bar=float(scheduler.alphas_cumprod[200])
    if not 0<alpha_bar<1:raise ValueError('Invalid timestep200 alpha')
    return dict(timestep=200,alpha_bar=alpha_bar,a=math.sqrt(alpha_bar),b=math.sqrt(1-alpha_bar),scheduler_prediction_type='epsilon')


def noisy_input(rough,mask,eps,a,b):return mask*(a*rough+b*eps)+(1-mask)*eps


def clean_estimate(z_in,epsilon,a,b):return (z_in.float()-b*epsilon.float())/a


class PolishingPixArt(StatelessPixArt):
    def __init__(self,backbone,constants,rank=32,alpha=64,checkpoint_blocks=True):
        super().__init__(backbone,rank,alpha,checkpoint_blocks)
        if constants['timestep']!=200 or constants['scheduler_prediction_type']!='epsilon':raise ValueError('Wrong v2 scheduler contract')
        # Python floats retain scheduler precision when model parameters use BF16.
        self.a=float(constants['a']);self.b=float(constants['b'])
        dimension=backbone.config.num_attention_heads*backbone.config.attention_head_dim
        self.cond_embed=nn.Conv2d(6,dimension,2,2)
        nn.init.zeros_(self.cond_embed.weight);nn.init.zeros_(self.cond_embed.bias)

    def forward(self,rough,mask,observed,eps,cameras,camera_rays,target_rays,input_perturbation=None):
        batch,c,h,w=rough.shape
        if c!=4 or (h,w)!=(40,64) or cameras.shape[1:]!=(6,4,20,32):raise ValueError('Hybrid512v2 cache contract mismatch')
        if mask.shape!=(batch,1,h,w) or observed.shape!=mask.shape or eps.shape!=rough.shape:raise ValueError('Mask/noise shape mismatch')
        base=self.backbone;z_in=noisy_input(rough,mask,eps,self.a,self.b)
        rough_cond=rough if input_perturbation is None else rough+input_perturbation
        conditions=torch.cat((rough_cond*mask,mask,observed),1)
        target=base.pos_embed(z_in)+self.cond_embed(conditions).flatten(2).transpose(1,2)
        cams=base.pos_embed(cameras.flatten(0,1)).reshape(batch,6,160,-1)
        cams=cams+self.role_emb(torch.arange(6,device=rough.device))[None,:,None].to(cams)
        cams=cams+self.ray_mlp(fourier_rays(camera_rays).to(self.ray_mlp[0].weight.dtype)).to(cams)
        target=target+self.role_emb.weight[6].to(target)+self.ray_mlp(fourier_rays(target_rays).to(self.ray_mlp[0].weight.dtype)).to(target)
        hidden=torch.cat((target,cams.flatten(1,2)),1)
        if hidden.shape[1]!=1600:raise ValueError('Expected640+960tokens')
        t=torch.full((batch,),200,device=rough.device,dtype=torch.long)
        cond={'resolution':rough.new_tensor([[320,512]]).expand(batch,-1),'aspect_ratio':rough.new_full((batch,1),320/512)}
        modulation,embedded=base.adaln_single(t,cond,batch_size=batch,hidden_dtype=hidden.dtype)
        caption=base.caption_projection(self.null_caption.expand(batch,-1,-1))
        for block in base.transformer_blocks:
            def apply(value,block=block):
                return block(value,attention_mask=None,encoder_hidden_states=caption,encoder_attention_mask=None,timestep=modulation,cross_attention_kwargs=None,class_labels=None)
            hidden=checkpoint(apply,hidden,use_reentrant=False) if self.training and self.checkpoint_blocks else apply(hidden)
        hidden=hidden[:,:h*w//4];shift,scale=(base.scale_shift_table[None]+embedded[:,None]).chunk(2,1)
        hidden=base.norm_out(hidden)*(1+scale)+shift
        epsilon=unpatchify(base.proj_out(hidden),h,w,base.out_channels)[:,:4]
        return clean_estimate(z_in,epsilon,self.a,self.b)
