"""Shared VGG pass for spatial/Gram losses and a small34px PatchGAN."""
import torch
from torch import nn
from torch.nn.utils import spectral_norm
import torch.nn.functional as F
from unrealityview.pipeline2.losses import ChannelNormalizedVGG16,pseudo_huber,charbonnier


class SpatialGramVGG(ChannelNormalizedVGG16):
    def forward(self,prediction,target):
        x=(prediction.clamp(0,1)-self.mean)/self.std;y=(target.clamp(0,1)-self.mean)/self.std
        spatial=x.new_zeros(());gram=x.new_zeros(());weights={3:1.,8:1.,15:1.,22:.5}
        for index,layer in enumerate(self.features):
            x=layer(x)
            with torch.no_grad():y=layer(y)
            if index in weights:
                xn=F.normalize(x.float(),dim=1,eps=1e-6);yn=F.normalize(y.float(),dim=1,eps=1e-6)
                spatial=spatial+weights[index]*(xn-yn).square().sum(1).mean()
                xf=xn.flatten(2);yf=yn.flatten(2);pixels=xf.shape[-1]
                with torch.autocast(x.device.type,enabled=False):
                    gx=xf@xf.transpose(1,2)/pixels;gy=yf@yf.transpose(1,2)/pixels
                    gram=gram+weights[index]*torch.sqrt((gx-gy).square().sum((1,2))+1e-8).mean()
        return spatial/3.5,gram/3.5


class PatchGAN(nn.Module):
    """Three feature convolutions plus patch head;299k parameters,RF34."""
    def __init__(self):
        super().__init__();layers=[];previous=3
        for channels,stride in ((32,2),(96,2),(160,1)):
            layers += [spectral_norm(nn.Conv2d(previous,channels,4,stride,1)),nn.LeakyReLU(.2,inplace=False)];previous=channels
        layers.append(spectral_norm(nn.Conv2d(previous,1,4,1,1)));self.layers=nn.Sequential(*layers)
    def forward(self,x):return self.layers(x.clamp(0,1)*2-1)


def adversarial_weight(step):return .015*min(1.,max(0.,(step-150)/150))


def realism_loss(z,target_z,rgb,target,vgg,char_weight=1.):
    spatial,gram=vgg(rgb,target)
    terms=dict(latent=pseudo_huber(z,target_z,.1),charbonnier=charbonnier(rgb,target,1e-3),vgg=spatial,gram=gram)
    return .5*terms['latent']+char_weight*terms['charbonnier']+spatial+.5*gram,terms


def hinge_discriminator(real,fake):return F.relu(1-real).mean()+F.relu(1+fake).mean()
