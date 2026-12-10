"""Spatially aligned ControlNet-teacher distillation losses for single-pass style LoRAs."""
import torch
from torch import nn
import torch.nn.functional as F

from unrealityview.pipeline2.losses import charbonnier, pseudo_huber, sobel_l1
from unrealityview.pipeline2.painter_losses import gram, masked_light_loss, statistics


class DistillLoss(nn.Module):
    """Align 1-step stylized outputs to paired 4-step ControlNet teachers + Reality temporal/lights."""

    def __init__(self, features=None, *, weights=None):
        super().__init__()
        if features is None:
            from torchvision.models import VGG16_Weights, vgg16

            features = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features[:23]
        self.features = features.eval().requires_grad_(False)
        self.weights = dict(rgb_l1=1.50, perceptual=0.60, latent=0.35, lights=0.50, temporal=0.75)
        if weights is not None:
            self.weights.update(weights)
        self.register_buffer('mean', torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer('std', torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def extract(self, rgb):
        x = (rgb.clamp(0, 1) - self.mean) / self.std
        result = {}
        for index, layer in enumerate(self.features):
            x = layer(x)
            if index in (3, 8, 15, 22):
                result[index] = x
        return result

    def forward(self, pred_z, teacher_z, pred_rgb, teacher_rgb, reality_rgb):
        if len(pred_rgb) % 2:
            raise ValueError('Temporal distillation loss requires adjacent frame pairs')
        pred = pred_rgb[:, :, 6:313]
        teacher = teacher_rgb[:, :, 6:313]
        reality = reality_rgb[:, :, 6:313]
        fx = self.extract(pred)
        with torch.no_grad():
            ft = self.extract(teacher)
        layers = tuple(sorted(fx))
        perceptual = sum(
            (F.normalize(fx[i].float(), dim=1, eps=1e-6) - F.normalize(ft[i].float(), dim=1, eps=1e-6)).square().sum(1).mean()
            for i in layers
        ) / len(layers)
        parts = dict(
            rgb_l1=charbonnier(pred, teacher),
            perceptual=perceptual,
            latent=pseudo_huber(pred_z, teacher_z, c=0.1),
            lights=masked_light_loss(pred, reality),
            temporal=charbonnier(pred[1::2] - pred[0::2], reality[1::2] - reality[0::2]),
        )
        return sum(parts[k] * self.weights[k] for k in parts), parts


def local_patch_style_loss(fx, ft, layers=(3, 8, 15), grid=(4, 8)):
    """Match Gram and channel mean/std on aligned spatial tiles so texture stays uniform."""
    gh, gw = grid
    losses = []
    for layer in layers:
        if layer not in fx:
            continue
        x = fx[layer].float()
        t = ft[layer].float()
        b, c, h, w = x.shape
        th, tw = h // gh, w // gw
        if th < 2 or tw < 2:
            losses.append(F.mse_loss(gram(x), gram(t)))
            continue
        xh = x[:, :, : th * gh, : tw * gw].reshape(b, c, gh, th, gw, tw).permute(0, 2, 4, 1, 3, 5).reshape(b * gh * gw, c, th * tw)
        th_t = t[:, :, : th * gh, : tw * gw].reshape(b, c, gh, th, gw, tw).permute(0, 2, 4, 1, 3, 5).reshape(b * gh * gw, c, th * tw)
        mx, sx = statistics(xh)
        mt, st = statistics(th_t)
        tile_stat = F.mse_loss(mx, mt) + F.mse_loss(sx, st)
        tile_gram = F.mse_loss(gram(xh), gram(th_t))
        losses.append(2.0 * tile_gram + 0.25 * tile_stat)
    return sum(losses) / max(1, len(losses))


class DistillLossV2(DistillLoss):
    """Spatial-tile style + edge sharpness + dual-view ControlNet distillation loss."""

    def __init__(self, features=None, *, weights=None):
        default_w = dict(
            rgb_l1=0.65,
            edge_l1=0.85,
            perceptual=0.75,
            patch_style=0.75,
            latent=0.30,
            ref_latent=0.25,
            lights=0.25,
            temporal=0.35,
        )
        if weights is not None:
            default_w.update(weights)
        super().__init__(features=features, weights=default_w)

    def forward(self, pred_z, teacher_z, pred_rgb, teacher_rgb, reality_rgb, pred_ref_z=None, teacher_ref_z=None):
        if len(pred_rgb) % 2:
            raise ValueError('Temporal distillation loss requires adjacent frame pairs')
        pred = pred_rgb[:, :, 6:313]
        teacher = teacher_rgb[:, :, 6:313]
        reality = reality_rgb[:, :, 6:313]
        fx = self.extract(pred)
        with torch.no_grad():
            ft = self.extract(teacher)
        layers = tuple(sorted(fx))
        perceptual = sum(
            (F.normalize(fx[i].float(), dim=1, eps=1e-6) - F.normalize(ft[i].float(), dim=1, eps=1e-6)).square().sum(1).mean()
            for i in layers
        ) / len(layers)
        ref_latent = (
            pseudo_huber(pred_ref_z, teacher_ref_z, c=0.1)
            if pred_ref_z is not None and teacher_ref_z is not None
            else pred.new_zeros((), dtype=torch.float32)
        )
        parts = dict(
            rgb_l1=charbonnier(pred, teacher),
            edge_l1=sobel_l1(pred, teacher),
            perceptual=perceptual,
            patch_style=local_patch_style_loss(fx, ft),
            latent=pseudo_huber(pred_z, teacher_z, c=0.1),
            ref_latent=ref_latent,
            lights=masked_light_loss(pred, reality),
            temporal=charbonnier(pred[1::2] - pred[0::2], reality[1::2] - reality[0::2]),
        )
        return sum(parts[k] * self.weights[k] for k in parts), parts
