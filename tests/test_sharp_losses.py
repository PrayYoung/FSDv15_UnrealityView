import pytest,torch
from torch import nn
from unrealityview.pipeline2.sharp_losses import SpatialGramVGG,PatchGAN,adversarial_weight,realism_loss,hinge_discriminator
from unrealityview.pipeline2.losses import ChannelNormalizedVGG16


def test_spatial_loss_unchanged_and_gram_shared_no_second_feature_pass():
    layers=nn.Sequential(*[nn.Conv2d(3,3,1) if i in (0,4,9,16) else nn.ReLU() for i in range(23)])
    base=ChannelNormalizedVGG16(layers);both=SpatialGramVGG(layers);x=torch.rand(2,3,8,8,requires_grad=True);y=torch.rand_like(x)
    expected=base(x,y);calls=[];h=layers[0].register_forward_hook(lambda *args:calls.append(1));spatial,gram=both(x,y);h.remove()
    torch.testing.assert_close(spatial,expected);assert len(calls)==2 and gram>=0
    (spatial+gram).backward();assert x.grad.abs().sum()>0
    _,identity=both(y,y);assert float(identity)==pytest.approx(1e-4)


def test_gram_ignores_spatial_permutation_when_features_are_identical():
    # Identity features make a pixel permutation preserve the normalized Gram.
    model=SpatialGramVGG(nn.Sequential(*[nn.Identity() for _ in range(23)]))
    x=torch.rand(2,3,8,8);y=x.flip(-1);spatial,gram=model(x,y)
    assert spatial>0 and float(gram)==pytest.approx(1e-4,abs=1e-6)


def test_patchgan_size_hinge_and_input_grad_when_discriminator_frozen():
    d=PatchGAN();assert 290000<sum(p.numel() for p in d.parameters())<310000
    x=torch.rand(2,3,64,64,requires_grad=True);d.eval().requires_grad_(False);(-d(x).mean()).backward();assert x.grad.abs().sum()>0
    d.train().requires_grad_(True);loss=hinge_discriminator(d(torch.rand_like(x)),d(x.detach()));loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in d.parameters())
    assert sum(p.grad.abs().sum() for p in d.parameters())>0


def test_adversarial_ramp_and_exact_content_formula():
    assert [adversarial_weight(x) for x in (0,1,150,225,300,1000)]==pytest.approx([0,0,0,.0075,.015,.015])
    class Features:
        def __call__(self,x,y):return x.new_tensor(.2),x.new_tensor(.1)
    z=torch.zeros(1,4,2,2);rgb=torch.ones(1,3,8,8)*.2;loss,terms=realism_loss(z,z,rgb,torch.zeros_like(rgb),Features(),1.)
    torch.testing.assert_close(loss,.5*terms['latent']+terms['charbonnier']+terms['vgg']+.5*terms['gram'])
