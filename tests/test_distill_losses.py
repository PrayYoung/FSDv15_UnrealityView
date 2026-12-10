import pytest
import torch
from torch import nn

from unrealityview.pipeline2.distill_losses import DistillLoss, DistillLossV2


def _mock_vgg_features():
    layers = [nn.Identity() for _ in range(23)]
    for idx in (3, 8, 15, 22):
        layers[idx] = nn.Conv2d(3, 3, kernel_size=1, bias=False)
        with torch.no_grad():
            layers[idx].weight.copy_(torch.eye(3).view(3, 3, 1, 1))
    return nn.Sequential(*layers)


def test_distill_loss_zero_at_identity_and_differentiable():
    criterion = DistillLoss(features=_mock_vgg_features())
    z = torch.randn(2, 4, 40, 64, requires_grad=True)
    rgb = torch.rand(2, 3, 320, 512, requires_grad=True)
    total, parts = criterion(z, z.detach(), rgb, rgb.detach(), rgb.detach())
    assert torch.isfinite(total)
    assert float(parts['rgb_l1']) < 1e-2
    assert float(parts['perceptual']) < 1e-6
    assert float(parts['latent']) < 1e-6
    assert float(parts['temporal']) < 1e-2

    pred_z = (z + 0.3).detach().requires_grad_(True)
    pred_rgb = (rgb * 0.5).detach().requires_grad_(True)
    loss, parts2 = criterion(pred_z, z.detach(), pred_rgb, rgb.detach(), rgb.detach())
    assert float(loss) > 0.0
    loss.backward()
    assert pred_z.grad is not None and torch.isfinite(pred_z.grad).all()
    assert pred_rgb.grad is not None and torch.isfinite(pred_rgb.grad).all()


def test_distill_loss_temporal_penalty_and_odd_batch_rejection():
    criterion = DistillLoss(features=_mock_vgg_features())
    z = torch.zeros(2, 4, 8, 8)
    teacher = torch.full((2, 3, 320, 512), 0.5)
    reality = torch.full((2, 3, 320, 512), 0.5)
    pred = torch.full((2, 3, 320, 512), 0.5)
    pred[1] = 0.8
    _, parts = criterion(z, z, pred, teacher, reality)
    assert float(parts['temporal']) > 0.25

    with pytest.raises(ValueError, match='adjacent frame pairs'):
        criterion(z[:1], z[:1], pred[:1], teacher[:1], reality[:1])


def test_distill_loss_v2_patch_style_edge_and_ref_latent():
    criterion = DistillLossV2(features=_mock_vgg_features())
    z = torch.randn(2, 4, 40, 64)
    ref_z = torch.randn(2, 4, 40, 64)
    rgb = torch.rand(2, 3, 320, 512)
    pred_z = (z + 0.2).detach().requires_grad_(True)
    pred_ref_z = (ref_z + 0.1).detach().requires_grad_(True)
    pred_rgb = (rgb * 0.7).detach().requires_grad_(True)

    loss, parts = criterion(pred_z, z, pred_rgb, rgb, rgb, pred_ref_z=pred_ref_z, teacher_ref_z=ref_z)
    assert torch.isfinite(loss)
    assert set(parts) == {'rgb_l1', 'edge_l1', 'perceptual', 'patch_style', 'latent', 'ref_latent', 'lights', 'temporal'}
    assert float(parts['patch_style']) > 0 and float(parts['ref_latent']) > 0
    loss.backward()
    assert pred_z.grad is not None and torch.isfinite(pred_z.grad).all()
    assert pred_ref_z.grad is not None and torch.isfinite(pred_ref_z.grad).all()
    assert pred_rgb.grad is not None and torch.isfinite(pred_rgb.grad).all()
