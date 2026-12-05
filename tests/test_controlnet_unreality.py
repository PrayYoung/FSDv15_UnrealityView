import torch
import pytest
pytest.importorskip('transformers')
pytest.importorskip('peft')
from diffusers import AutoencoderTiny, UNet2DConditionModel, ControlNetModel, LCMScheduler
from diffusers.models.attention import BasicTransformerBlock
from unrealityview.demo.controlnet import ExactStepControlNetPipeline, inverse_depth_map
from unrealityview.demo.stylizer import single_view_attention


def test_inverse_depth_polarity_letterbox_and_constant():
    d = torch.full((1,1,10,20), 15.)
    d[:,:,:,:10] = 2.
    result = inverse_depth_map(d)
    assert result.shape == (1,3,320,512)
    assert result[:,:,6:313,:200].mean() > result[:,:,6:313,300:].mean()
    assert not result[:,:,:6].any() and not result[:,:,313:].any()
    assert torch.isfinite(inverse_depth_map(torch.ones_like(d))).all()
    with pytest.raises(ValueError): inverse_depth_map(d * float('nan'))


def tiny_pipeline(multi=False):
    from transformers import CLIPTextModel, CLIPTextConfig
    unet = UNet2DConditionModel(sample_size=4, in_channels=4, out_channels=4,
        layers_per_block=1, block_out_channels=(16,32), norm_num_groups=4,
        down_block_types=('CrossAttnDownBlock2D','DownBlock2D'),
        up_block_types=('UpBlock2D','CrossAttnUpBlock2D'), cross_attention_dim=16,
        attention_head_dim=4)
    controls = [ControlNetModel.from_unet(unet, conditioning_embedding_out_channels=(4,8,8,16)) for _ in range(2 if multi else 1)]
    tiny = AutoencoderTiny(encoder_block_out_channels=(8,8,8,8), decoder_block_out_channels=(8,8,8,8),
                          num_encoder_blocks=(1,1,1,1), num_decoder_blocks=(1,1,1,1))
    text = CLIPTextModel(CLIPTextConfig(hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2))
    return ExactStepControlNetPipeline(vae=tiny, text_encoder=text, tokenizer=None,
        unet=unet, controlnet=controls if multi else controls[0], scheduler=LCMScheduler(),
        safety_checker=None, feature_extractor=None, requires_safety_checker=False)


@pytest.mark.parametrize('multi', [False, True])
def test_pinned_tiny_real_pipeline_exact_steps_and_attention(multi):
    torch.set_num_threads(1); torch.manual_seed(1)
    pipe = tiny_pipeline(multi); pipe.set_progress_bar_config(disable=True)
    # Match production fusion/unload without downloading weights.
    from peft import LoraConfig
    pipe.unet.add_adapter(LoraConfig(r=2, lora_alpha=2, target_modules=['to_q']))
    pipe.fuse_lora(); pipe.unload_lora_weights()
    pipe.text_encoder.to('cpu')  # Retain the module for pinned PEFT cleanup.
    prompt = torch.randn(1,5,16); negative = torch.zeros_like(prompt)
    image = torch.rand(1,3,32,32); control = torch.rand_like(image)
    controls = [control, control] if multi else control
    def broken_attention(*args, **kwargs): raise AssertionError('Difix paired attention leaked')
    previous = BasicTransformerBlock.forward
    BasicTransformerBlock.forward = broken_attention
    try:
        for count, strength in ((4,.65), (4,.85), (2,.85)):
            calls = []; handle = pipe.unet.register_forward_hook(lambda *args: calls.append(1))
            with torch.no_grad(), single_view_attention():
                result = pipe(image=image, control_image=controls, prompt_embeds=prompt,
                    negative_prompt_embeds=negative, strength=strength, num_inference_steps=count,
                    guidance_scale=1.5, controlnet_conditioning_scale=[.75,.30] if multi else .8,
                    generator=torch.Generator().manual_seed(917), output_type='pt').images
            handle.remove()
            assert len(calls) == count == len(pipe.scheduler.timesteps)
            assert result.shape == image.shape and torch.isfinite(result).all()
            assert int(pipe.scheduler.timesteps[0]) == int(50*strength)*20-1
            assert BasicTransformerBlock.forward is broken_attention
    finally: BasicTransformerBlock.forward = previous
