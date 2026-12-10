"""One new adapter on an already-fused Reality model; no extra inference pass."""
import math
from contextlib import contextmanager
import torch
from torch import nn
import torch.nn.functional as F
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


class CompatibleConv2dLoRA(nn.Module):
    """Rank-decomposed spatial Conv2d LoRA that fuses cleanly back into base.weight."""

    def __init__(self, base, rank=16, alpha=32):
        super().__init__()
        if base.groups != 1:
            raise ValueError('CompatibleConv2dLoRA only supports groups=1 convolutions')
        self.base = base.requires_grad_(False)
        self.factor = alpha / rank
        kh, kw = base.kernel_size
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_channels * kh * kw, device=base.weight.device, dtype=torch.float32))
        self.lora_b = nn.Parameter(torch.zeros(base.out_channels, rank, device=base.weight.device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    def forward(self, x, scale=1.0):
        y = self.base(x)
        delta_w = (self.lora_b @ self.lora_a).view_as(self.base.weight).to(x.dtype)
        delta = F.conv2d(x, delta_w, None, self.base.stride, self.base.padding, self.base.dilation, 1)
        return y + delta.to(y.dtype) * (self.factor * scale)

    @torch.no_grad()
    def fused(self):
        delta_w = (self.lora_b.float() @ self.lora_a.float()).view_as(self.base.weight) * self.factor
        self.base.weight.add_(delta_w.to(self.base.weight.dtype))
        return self.base


class ConvLinearPainterLoRA(PainterLoRA):
    """Fused single-pass LoRA adapting both attention/FFN linears and ResNet 3x3 convs."""

    CONV_SUFFIXES = ('conv1', 'conv2', 'conv_out')

    def __init__(self, model, rank=16, alpha=32):
        super().__init__(model, rank=rank, alpha=alpha)
        conv_names = [
            n
            for n, m in model.unet.named_modules()
            if isinstance(m, nn.Conv2d)
            and m.groups == 1
            and n != 'conv_in'
            and any(n == s or n.endswith('.' + s) for s in self.CONV_SUFFIXES)
        ]
        for name in conv_names:
            parent, _, leaf = name.rpartition('.')
            target_parent = model.unet.get_submodule(parent) if parent else model.unet
            setattr(target_parent, leaf, CompatibleConv2dLoRA(model.unet.get_submodule(name), rank, alpha))
            self.names.append(name)
        self.set_scale(1.0)
