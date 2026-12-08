import random
import torch
from unrealityview.pipeline2.painter_losses import PainterLoss
from unrealityview.pipeline2.painter_pairs import consecutive_pairs,augment_pairs
from torch import nn
from torch.utils.checkpoint import checkpoint
from unrealityview.pipeline2.painter_lora import PainterLoRA

def small_features():return nn.Sequential(*[nn.Conv2d(3,3,1) if i in (0,5,10,17) else nn.ReLU() for i in range(23)])


def test_frozen_reference_then_checkpointed_style_backward_under_bf16():
    model=nn.Module();model.unet=nn.Module();model.unet.to_q=nn.Linear(8,8)
    style=PainterLoRA(model,rank=2,alpha=4)
    x=torch.randn(4,8,requires_grad=True)
    with torch.autocast('cpu',dtype=torch.bfloat16,cache_enabled=False):
        style.set_scale(0.)
        with torch.no_grad():base=model.unet.to_q(x)
        style.set_scale(1.)
        styled=checkpoint(model.unet.to_q,x,use_reentrant=False)
        loss=(styled.float()-base.float()+1).square().mean()
    loss.backward()
    grad=model.unet.to_q.lora_b.grad
    assert torch.isfinite(grad).all() and grad.abs().sum()>0
    assert model.unet.to_q.base.weight.grad is None


def test_v2_shallow_stats_temporal_and_hole_gradients():
    torch.manual_seed(2)
    weights=dict(content=1.5,luma=1.5,lights=1.5,latent=.35,gram=.45,adain=.1,temporal=1.5)
    loss=PainterLoss(small_features(),weights=weights,gram_layers=(3,8,15),adain_layers=(3,8))
    rgb=torch.rand(4,3,320,24,requires_grad=True);truth=torch.rand_like(rgb);z=torch.rand(4,4,40,3,requires_grad=True)
    style=loss.style_statistics(torch.rand(1,3,320,24));a,parts=loss(z,z.detach()+.1,rgb,truth,style,torch.ones(4,1,40,3))
    _,holes=loss(z,z.detach()+.1,rgb,truth,style,torch.zeros(4,1,40,3))
    torch.testing.assert_close(holes['luma'],3*parts['luma'])
    modified={k:dict(v) for k,v in style.items()};modified[22]['gram']=style[22]['gram']*1000;modified[15]['mean']=style[15]['mean']*1000
    b,_=loss(z,z.detach()+.1,rgb,truth,modified,torch.ones(4,1,40,3));torch.testing.assert_close(a,b)
    for key,value in parts.items():
        grad=torch.autograd.grad(value,z if key=='latent' else rgb,retain_graph=True)[0]
        assert torch.isfinite(grad).all() and grad.abs().sum()>0,key
    assert torch.isfinite(a)


def test_pairs_share_augmentation_and_dropout():
    random.seed(3);pairs=consecutive_pairs()
    assert all(pairs[i][0]==pairs[i+1][0] and pairs[i][1]+1==pairs[i+1][1] for i in (0,2))
    batch={'rough_rgb':torch.ones(4,3,320,512),'mask':torch.ones(4,1,40,64),'observed':torch.ones(4,1,40,64),'reference_z':torch.ones(4,4,40,64)}
    b,draws=augment_pairs(batch,1.,1.)
    for start in (0,2):
        assert torch.equal(b['mask'][start],b['mask'][start+1])
        assert torch.equal(b['rough_rgb'][start],b['rough_rgb'][start+1])
    assert not b['reference_z'].any() and all(d['hole_box'] for d in draws)
