"""One new adapter on an already-fused Reality model; no extra inference pass."""
import torch
from contextlib import contextmanager
from torch import nn
from unrealityview.pipeline2.difix_refiner import CompatibleLoRA


class PainterLoRA:
    def __init__(self,model,rank=16,alpha=32):
        model.requires_grad_(False)
        self.model=model;self.names=[];self.scale=1.;self.multiplier=alpha/rank
        names=[n for n,m in model.unet.named_modules() if isinstance(m,nn.Linear) and any(n.endswith(s) for s in ('to_q','to_k','to_v','to_out.0','ff.net.0.proj','ff.net.2'))]
        for name in names:
            parent,_,leaf=name.rpartition('.')
            setattr(model.unet.get_submodule(parent),leaf,CompatibleLoRA(model.unet.get_submodule(name),rank,alpha))
            self.names.append(name)
        if not self.names:raise ValueError('No style LoRA targets')
        self.set_scale(1.)

    def parameters(self):
        return {n:p for n,p in self.model.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def state(self):return {n:p.detach().float().cpu().clone() for n,p in self.parameters().items()}

    @torch.no_grad()
    def restore(self,state):
        params=self.parameters()
        if set(params)!=set(state):raise ValueError('Painter adapter keys differ')
        for name,p in params.items():p.copy_(state[name])

    def set_scale(self,value):
        if not 0<=value<=1:raise ValueError('Blend must be in [0,1]')
        self.scale=float(value)
        for name in self.names:
            layer=self.model.unet.get_submodule(name);layer.factor=self.multiplier*self.scale

    @contextmanager
    def fused(self,value=1.):
        """Premerge one slider setting, restore exact frozen weights on exit.

        Slider changes involve merging weights; that cost is outside per-frame
        latency and must be measured/disclosed separately.
        """
        self.set_scale(value)
        saved=[]
        try:
            with torch.no_grad():
                for name in self.names:
                    parent,_,leaf=name.rpartition('.');layer=self.model.unet.get_submodule(name)
                    saved.append((parent,leaf,layer,layer.base.weight.detach().clone()))
                    setattr(self.model.unet.get_submodule(parent),leaf,layer.fused())
            yield
        finally:
            with torch.no_grad():
                for parent,leaf,layer,weight in saved:
                    layer.base.weight.copy_(weight)
                    setattr(self.model.unet.get_submodule(parent),leaf,layer)
