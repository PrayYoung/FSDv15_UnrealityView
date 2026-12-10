"""Pinned SD1.5 + LCM-LoRA depth/canny image-to-image, isolated from Difix."""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from diffusers import StableDiffusionControlNetImg2ImgPipeline, LCMScheduler, ControlNetModel

from unrealityview.demo.stylizer import single_view_attention
from unrealityview.demo.runtime import pinned_files
from unrealityview.explicit3d.preprocess import preprocess_rgb

PROMPTS = {
    'comic': 'bold comic book graphic novel illustration of cars driving on a city street, heavy black ink outlines, vibrant cel shading, crisp lineart',
    'jets': 'futuristic cyberpunk neon city highway with sleek hovering sci-fi fighter jets and glowing hover-craft flying low in traffic lanes, neon skyscrapers, wet, reflective chrome street, highly detailed',
    'alien': 'alien sci-fi metropolis road on an exoplanet, sleek hovering alien spaceships and flying saucers cruising in traffic lanes, glowing bioluminescent alien trees, turquoise sky, cinematic sci-fi concept art',
}


class ExactStepControlNetPipeline(StableDiffusionControlNetImg2ImgPipeline):
    @property
    def device(self) -> torch.device:
        return self.unet.device

    @property
    def dtype(self) -> torch.dtype:
        return self.unet.dtype

    @property
    def _execution_device(self) -> torch.device:
        return self.unet.device

    def get_timesteps(self, num_inference_steps, strength, device):
        if not isinstance(self.scheduler, LCMScheduler):
            raise TypeError('This inference contract requires LCMScheduler')
        # Old img2img truncates floor(n * strength), silently losing updates.
        # LCM itself supports strength on its original 50-step training grid.
        self.scheduler.set_timesteps(num_inference_steps, device=device, strength=strength)
        return self.scheduler.timesteps, num_inference_steps


def inverse_depth_map(depth, size=(307, 512)):
    """Per-frame 2/98 percentile inverse-metric-depth; no GT geometry claim."""
    if depth.ndim == 3: depth = depth[:, None]
    depth = F.interpolate(depth.float(), size, mode='bilinear', align_corners=False)
    if not torch.isfinite(depth).all() or not (depth > 0).all():
        raise ValueError('Depth must be finite and positive')
    inverse = depth.clamp_min(.05).reciprocal()
    flat = inverse.flatten(1)
    low = torch.quantile(flat, .02, dim=1)[:, None, None, None]
    high = torch.quantile(flat, .98, dim=1)[:, None, None, None]
    normalized = ((inverse-low)/(high-low).clamp_min(1e-6)).clamp(0,1)
    # Quantize to the exact RGB uint8 map contract, then keep device tensor in [0,1].
    normalized = (normalized*255).round()/255
    return F.pad(normalized.repeat(1,3,1,1), (0,0,6,7))


@torch.no_grad()
def reality_depth(model, reality):
    batch = preprocess_rgb(reality[:, :, 6:313].float().permute(0,2,3,1), 392)
    with torch.autocast('cuda', dtype=torch.float16): depth = model(batch)
    return inverse_depth_map(depth)


def canny_map(reality):
    import cv2
    import numpy as np
    maps = []
    for b in range(len(reality)):
        rgb = (reality[b,:,6:313].permute(1,2,0).float().cpu().numpy()*255).round().clip(0,255).astype(np.uint8)
        edges = cv2.Canny(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), 100, 200)
        result = torch.from_numpy(edges.copy()).to(reality.device).float()[None,None]/255
        maps.append(F.pad(result.repeat(1,3,1,1), (0,0,6,7)))
    return torch.cat(maps, dim=0)


class WildStyler:
    def __init__(self, tiny, extra_prompts=None):
        pins = json.loads(Path('configs/controlnet_unreality_pins.json').read_text())
        for pin in pins.values(): pinned_files(pin)
        def load_net(key):
            p = pins[key]
            return ControlNetModel.from_pretrained(p['repo'], revision=p['revision'], variant='fp16',
                use_safetensors=True, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
        depth, canny = load_net('depth_controlnet'), load_net('canny_controlnet')
        p = pins['base']
        self.depth = ExactStepControlNetPipeline.from_pretrained(
            p['repo'], revision=p['revision'], variant='fp16', use_safetensors=True,
            torch_dtype=torch.bfloat16, controlnet=depth, vae=tiny,
            safety_checker=None, feature_extractor=None, requires_safety_checker=False).to('cuda')
        lora = pins['lcm_lora']
        self.depth.load_lora_weights(lora['repo'], revision=lora['revision'], weight_name='pytorch_lora_weights.safetensors')
        self.depth.fuse_lora(); self.depth.unload_lora_weights()
        self.depth.scheduler = LCMScheduler.from_config(self.depth.scheduler.config)
        self.comic = ExactStepControlNetPipeline(
            vae=tiny, text_encoder=self.depth.text_encoder, tokenizer=self.depth.tokenizer,
            unet=self.depth.unet, controlnet=[depth,canny],
            scheduler=LCMScheduler.from_config(self.depth.scheduler.config),
            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        all_prompts = dict(PROMPTS)
        if extra_prompts:
            all_prompts.update(extra_prompts)
        self.embeds = {}
        for name, prompt in all_prompts.items():
            self.embeds[name] = self.depth.encode_prompt(prompt, 'cuda', 1, True)
        for pipe in (self.depth, self.comic):
            pipe.set_progress_bar_config(disable=True)
            pipe.unet.eval().requires_grad_(False)
        # Shared text encoder is no longer needed after caching the exact prompts.
        self.depth.text_encoder.to('cpu')
        # Keep its module object: diffusers .25.1's PEFT cleanup walks it even
        # when cached prompt_embeds bypass its forward pass.
        torch.cuda.empty_cache()
        self.pins = pins

    @torch.no_grad()
    def __call__(self, reality, depth, canny, name, seed, strength=None, scale=None, steps=4, use_canny=None, canny_scale=0.30):
        comic = name == 'comic' if use_canny is None else use_canny
        strength = (.70 if name=='comic' else .85) if strength is None else strength
        scale = (.75 if name=='comic' else .80) if scale is None else scale
        pipe = self.comic if comic else self.depth
        prompt, negative = self.embeds[name]
        batch_prompt = prompt.expand(len(reality), -1, -1)
        batch_negative = negative.expand(len(reality), -1, -1)
        # Reset the generator for every frame and calibration cell. LCM also uses
        # generator noise between updates; reproducibility is not zero flicker.
        generator = torch.Generator(device=reality.device).manual_seed(seed)
        with single_view_attention(), torch.autocast('cuda', dtype=torch.bfloat16):
            rgb = pipe(image=reality.to(torch.bfloat16),
                control_image=[depth,canny] if comic else depth,
                prompt_embeds=batch_prompt, negative_prompt_embeds=batch_negative,
                strength=strength, num_inference_steps=steps, guidance_scale=1.5,
                controlnet_conditioning_scale=[scale, canny_scale] if comic else scale,
                generator=generator, output_type='pt').images.float().clamp(0,1)
        if len(pipe.scheduler.timesteps)!=steps or not torch.isfinite(rgb).all():
            raise ValueError('Denoising count/nonfinite output violated inference contract')
        rgb[:,:,:6]=0; rgb[:,:,313:]=0
        return rgb
