from types import SimpleNamespace
import torch
from diffusers import EulerDiscreteScheduler
from diffusers.models.attention import BasicTransformerBlock
from unrealityview.demo.stylizer import single_view_attention,SINGLE_VIEW_FORWARD,turbo_step


def test_paired_attention_patch_is_restored_even_on_error():
    original=BasicTransformerBlock.forward
    def paired(*args,**kwargs):raise RuntimeError('paired')
    BasicTransformerBlock.forward=paired
    try:
        try:
            with single_view_attention():
                assert BasicTransformerBlock.forward is SINGLE_VIEW_FORWARD
                raise ValueError('probe')
        except ValueError:pass
        assert BasicTransformerBlock.forward is paired
    finally:BasicTransformerBlock.forward=original


def test_direct_latent_style_step_matches_euler_zero_sigma_endpoint():
    scheduler=EulerDiscreteScheduler(beta_start=.00085,beta_end=.012,beta_schedule='scaled_linear',prediction_type='epsilon');t=400;alpha=scheduler.alphas_cumprod[t];sigma=((1-alpha)/alpha).sqrt()
    z=torch.randn(1,4,5,7);noise=torch.randn_like(z);epsilon=torch.randn_like(z)
    class UNet:
        def __call__(self,sample,time,**kwargs):
            expected=(z+sigma*noise)/(1+sigma*sigma).sqrt();torch.testing.assert_close(sample,expected);return (epsilon,)
    actual=turbo_step(UNet(),z,torch.randn(1,5,3),noise,alpha,t)
    scheduler.set_timesteps(1);scheduler.timesteps=torch.tensor([float(t)]);scheduler.sigmas=torch.tensor([float(sigma),0.]);scheduler._step_index=None
    sample=z+sigma*noise;scheduler.scale_model_input(sample,scheduler.timesteps[0]);expected=scheduler.step(epsilon,scheduler.timesteps[0],sample).prev_sample
    torch.testing.assert_close(actual,expected,atol=1e-6,rtol=1e-6)


def test_single_view_unet_runs_while_paired_global_patch_is_active():
    from diffusers import UNet2DConditionModel
    original=BasicTransformerBlock.forward
    unet=UNet2DConditionModel(sample_size=8,in_channels=4,out_channels=4,layers_per_block=1,block_out_channels=(32,32),down_block_types=('CrossAttnDownBlock2D','DownBlock2D'),up_block_types=('UpBlock2D','CrossAttnUpBlock2D'),cross_attention_dim=16,attention_head_dim=4).eval()
    def paired(*args,**kwargs):raise RuntimeError('paired batch path must not run')
    BasicTransformerBlock.forward=paired
    try:
        with torch.no_grad():result=turbo_step(unet,torch.randn(1,4,8,8),torch.randn(1,5,16),torch.randn(1,4,8,8),torch.tensor(.2),400)
        assert result.shape==(1,4,8,8) and torch.isfinite(result).all()
        assert BasicTransformerBlock.forward is paired
    finally:BasicTransformerBlock.forward=original
