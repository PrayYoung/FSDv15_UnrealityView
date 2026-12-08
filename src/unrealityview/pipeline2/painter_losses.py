"""Frozen VGG statistics plus soft content/light constraints, not truth guarantees."""
import torch
from torch import nn
import torch.nn.functional as F
from unrealityview.pipeline2.losses import charbonnier, pseudo_huber


def luma(rgb):
    return (rgb * rgb.new_tensor([.2989,.5870,.1140])[None,:,None,None]).sum(1,keepdim=True)


def light_mask(rgb):
    return ((rgb.amax(1,keepdim=True)>.65)&((rgb.amax(1,keepdim=True)-rgb.amin(1,keepdim=True))>.25)).float()


def masked_light_loss(pred,target):
    mask=light_mask(target)
    return (torch.sqrt((pred.float()-target.float()).square()+1e-6)*mask).sum()/(mask.sum()*3).clamp_min(1)


def gram(feature):
    flat=feature.float().flatten(2)
    return flat@flat.transpose(1,2)/flat.shape[-1]


def statistics(feature):
    feature=feature.float().flatten(2)
    return feature.mean(-1),feature.var(-1,unbiased=False).add(1e-6).sqrt()


class PainterLoss(nn.Module):
    def __init__(self,features=None,*,weights=None,gram_layers=(3,8,15,22),adain_layers=(3,8,15)):
        super().__init__()
        if features is None:
            from torchvision.models import vgg16,VGG16_Weights
            features=vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23]
        self.features=features.eval().requires_grad_(False)
        self.weights=dict(content=1.,luma=.35,lights=.50,latent=.05,gram=2.5,adain=.5)
        if weights is not None:self.weights.update(weights)
        self.gram_layers=tuple(gram_layers);self.adain_layers=tuple(adain_layers)
        self.register_buffer('mean',torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std',torch.tensor([.229,.224,.225])[None,:,None,None])

    def extract(self,rgb):
        x=(rgb.clamp(0,1)-self.mean)/self.std;result={}
        for index,layer in enumerate(self.features):
            x=layer(x)
            if index in (3,8,15,22):result[index]=x
        return result

    @torch.no_grad()
    def style_statistics(self,reference):
        f=self.extract(reference)
        return {i:dict(gram=gram(x),mean=statistics(x)[0],std=statistics(x)[1]) for i,x in f.items()}

    def forward(self,pred_z,target_z,pred_rgb,target_rgb,style,mask_rgb=None):
        # RGB comparisons use active rows only; the style painting uses its full
        # resized canvas because Gram/AdaIN have no spatial correspondence.
        pred=pred_rgb[:,:,6:313];target=target_rgb[:,:,6:313]
        features=self.extract(pred)
        with torch.no_grad():truth=self.extract(target)
        content=sum((F.normalize(features[i].float(),dim=1,eps=1e-6)-F.normalize(truth[i].float(),dim=1,eps=1e-6)).square().sum(1).mean() for i in (8,15,22))/3
        gram_loss=sum(F.mse_loss(gram(features[i]),style[i]['gram'].expand(len(pred),-1,-1)) for i in self.gram_layers)/len(self.gram_layers)
        adain=pred.new_zeros((),dtype=torch.float32)
        for i in self.adain_layers:
            mean,std=statistics(features[i]);adain=adain+F.mse_loss(mean,style[i]['mean'].expand_as(mean))+F.mse_loss(std,style[i]['std'].expand_as(std))
        luma_loss=charbonnier(luma(pred),luma(target))
        if mask_rgb is not None:
            mask=F.interpolate(mask_rgb.float(),pred_rgb.shape[-2:],mode='nearest')[:,:,6:313]
            luma_loss=(torch.sqrt((luma(pred)-luma(target)).square()+1e-6)*(1+2*(1-mask))).mean()
        parts=dict(content=content,luma=luma_loss,lights=masked_light_loss(pred,target),
                   latent=pseudo_huber(pred_z,target_z,c=.1),gram=gram_loss,adain=adain/len(self.adain_layers))
        if self.weights.get('temporal',0):
            if len(pred)%2:raise ValueError('Temporal loss needs adjacent pairs')
            parts['temporal']=charbonnier(pred[1::2]-pred[0::2],target[1::2]-target[0::2])
        return sum(parts[k]*self.weights[k] for k in parts),parts
