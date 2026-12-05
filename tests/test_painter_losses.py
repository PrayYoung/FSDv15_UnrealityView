import torch
from torch import nn
from unrealityview.pipeline2.painter_losses import PainterLoss,light_mask,masked_light_loss,luma
from unrealityview.pipeline2.painter_lora import PainterLoRA


def small_features():
    return nn.Sequential(*[nn.Conv2d(3,3,1) if i in (0,5,10,17) else nn.ReLU() for i in range(23)])


def test_every_painter_term_finite_with_finite_nonzero_gradients():
    torch.manual_seed(4);loss=PainterLoss(small_features())
    rgb=torch.rand(2,3,320,24,requires_grad=True);target=torch.rand_like(rgb)
    z=torch.rand(2,4,40,3,requires_grad=True);tz=torch.rand_like(z)
    stats=loss.style_statistics(torch.rand(1,3,320,24))
    total,parts=loss(z,tz,rgb,target,stats)
    for key,value in parts.items():
        gradient=torch.autograd.grad(value,z if key=='latent' else rgb,retain_graph=True)[0]
        assert torch.isfinite(value) and torch.isfinite(gradient).all()
        assert gradient.abs().sum()>0,key
    total.backward()
    assert all(p.grad is None for p in loss.parameters())


def test_signal_mask_and_active_rows():
    dark=torch.zeros(1,3,307,8);assert masked_light_loss(dark,dark)==0
    target=dark.clone();target[:,0,10,2]=1
    assert light_mask(target).sum()==1
    assert masked_light_loss(dark,target)>0
    loss=PainterLoss(small_features());target=torch.rand(1,3,320,8);pred=target.clone();pred[:,:,:6]=1;pred[:,:,313:]=1
    z=torch.rand(1,4,40,1);stats=loss.style_statistics(target)
    _,parts=loss(z,z,pred,target,stats)
    assert parts['content']==0 and parts['latent']==0
    assert float(parts['luma'])<.00101


def test_zero_adapter_scale_and_fusion_preserve_frozen_reality():
    class Model(nn.Module):
        def __init__(self):super().__init__();self.unet=nn.Module();self.unet.to_q=nn.Linear(3,3);self.mask_embed=nn.Linear(2,3)
    model=Model();x=torch.randn(2,3);base=model.unet.to_q(x).detach().clone()
    style=PainterLoRA(model,rank=2,alpha=4);zero=style.state()
    assert all('lora_' in key for key in style.parameters())
    assert not model.mask_embed.weight.requires_grad
    torch.testing.assert_close(model.unet.to_q(x),base)
    model.unet.to_q.lora_b.data.fill_(.1);style.set_scale(0)
    torch.testing.assert_close(model.unet.to_q(x),base)
    style.set_scale(.7);unfused=model.unet.to_q(x).detach()
    with style.fused(.7):torch.testing.assert_close(model.unet.to_q(x),unfused)
    style.restore(zero);torch.testing.assert_close(model.unet.to_q(x),base)
