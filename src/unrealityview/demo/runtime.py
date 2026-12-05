"""Shared frozen, validation-only inference setup for the diagnostic pilots."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from diffusers import AutoencoderTiny
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

# Must precede the custom loader's global BasicTransformerBlock patch.
from unrealityview.demo.stylizer import single_view_attention
from unrealityview.pipeline2.difix_refiner import Codec, DifixRefiner
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.losses import decoded_rgb_for_loss


def pinned_files(pin):
    for name, record in pin['files'].items():
        path = Path(hf_hub_download(pin.get('repo', pin.get('model_repo')), name,
                                    revision=pin.get('revision', pin.get('model_revision'))))
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 << 20), b''):
                digest.update(block)
        if digest.hexdigest() != record['sha256'] or path.stat().st_size != record['bytes']:
            raise ValueError('Pinned model file mismatch: ' + name)


def load_runtime(cache, adapter):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for the frozen inference pilots')
    torch.set_num_threads(4)
    import cv2
    cv2.setNumThreads(1)
    val = FlyingScenes(cache, json.loads(Path('configs/flying_export_selection.json').read_text()), 'val')
    if val.ids != ['047', '074']:
        raise ValueError('Only the two validation scenes are authorized')
    selection = json.loads(Path('inputs/checkpoint_selection.json').read_text())
    if hashlib.sha256(Path(adapter).read_bytes()).hexdigest() != selection['adapter_sha256']:
        raise ValueError('Selected adapter checksum mismatch')
    contract = json.loads(Path('configs/difix_taesd_contract.json').read_text())
    pinned_files(contract)
    sys.path.insert(0, str(Path('.cache/third_party/difix/src').resolve()))
    from pipeline_difix import DifixPipeline
    pipe = DifixPipeline.from_pretrained(
        contract['model_repo'], revision=contract['model_revision'],
        code_revision=contract['model_revision'], trust_remote_code=True,
        use_safetensors=True, torch_dtype=torch.bfloat16).to('cuda')
    prompt = pipe.encode_prompt('remove degradation', 'cuda', 1, False)[0].to(torch.bfloat16)
    model = DifixRefiner(pipe.unet, pipe.scheduler, prompt, 16, 32)
    model.restore_adapter(load_file(str(adapter)))
    model.eval().fuse()
    model.requires_grad_(False)
    tiny_pin = json.loads(Path('configs/pixart_stateless_pins.json').read_text())['taesd']
    tiny = AutoencoderTiny.from_pretrained(tiny_pin['repo'], revision=tiny_pin['revision'],
        use_safetensors=True, torch_dtype=torch.bfloat16).cuda().eval().requires_grad_(False)
    # Avoid retaining the native VAE or the much larger Difix text encoder on GPU.
    pipe.vae.to('cpu'); pipe.text_encoder.to('cpu')
    pipe.vae = None; pipe.text_encoder = None
    del pipe
    torch.cuda.empty_cache()
    return val, model, Codec(tiny), selection


def refine(model, codec, raw, mask, observed, reference=None):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        rough, _ = codec.encode(raw)
        z = (model.forward_single_view(rough, mask, observed) if reference is None
             else model(rough, reference, mask, observed))
        rgb = decoded_rgb_for_loss(codec.decode(z)).float().clamp(0, 1)
    if not torch.isfinite(rgb).all():
        raise ValueError('Nonfinite inference output')
    rgb[:, :, :6] = 0
    rgb[:, :, 313:] = 0
    return z, rgb
