import copy
import torch
from diffusers import UNet2DConditionModel

from unrealityview.pipeline2.difix_refiner import DifixRefiner
from unrealityview.pipeline2.painter_lora import CompatibleConv2dLoRA, ConvLinearPainterLoRA


class _DummyScheduler:
    def __init__(self):
        self.timesteps = torch.tensor([199])

    def set_timesteps(self, timesteps, device=None):
        self.timesteps = torch.tensor(timesteps, device=device)

    def scale_model_input(self, z, timestep):
        return z

    def step(self, eps, timestep, z, generator=None, return_dict=False):
        return (z - 0.1 * eps,)


def _tiny_unet():
    return UNet2DConditionModel(
        sample_size=8,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(8, 16),
        norm_num_groups=4,
        down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'),
        cross_attention_dim=8,
        attention_head_dim=4,
    )


def test_conv_linear_painter_lora_excludes_conv_in_and_fuses_exactly():
    torch.manual_seed(0)
    unet = _tiny_unet()
    prompt = torch.randn(1, 3, 8)
    refiner = DifixRefiner(unet, _DummyScheduler(), prompt, rank=2, alpha=4)
    refiner.eval().fuse()
    refiner.requires_grad_(False)

    style = ConvLinearPainterLoRA(refiner, rank=2, alpha=4)
    assert 'conv_in' not in style.names
    assert any(isinstance(refiner.unet.get_submodule(n), CompatibleConv2dLoRA) for n in style.names)

    # Set non-zero lora_b so adapter produces a real delta
    with torch.no_grad():
        for n, p in style.parameters().items():
            if n.endswith('lora_b'):
                p.normal_(std=0.05)

    rough = torch.randn(1, 4, 8, 8)
    ref = torch.randn(1, 4, 8, 8)
    mask = torch.ones(1, 1, 8, 8)
    obs = torch.ones(1, 1, 8, 8)

    with torch.no_grad():
        out_unfused = refiner(rough, ref, mask, obs)
        with style.fused(1.0):
            out_fused = refiner(rough, ref, mask, obs)
        out_restored = refiner(rough, ref, mask, obs)

    torch.testing.assert_close(out_fused, out_unfused, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(out_restored, out_unfused, atol=1e-6, rtol=1e-6)

    # Verify forward_both returns chase + reference views
    chase_z, ref_z = refiner.forward_both(rough, ref, mask, obs)
    assert chase_z.shape == rough.shape and ref_z.shape == ref.shape
    torch.testing.assert_close(chase_z, out_unfused, atol=1e-6, rtol=1e-6)
