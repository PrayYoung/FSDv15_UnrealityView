"""Flying-View cockpit routes (/api/flying/scenes, /api/flying/render) with CPU mock runtime."""
from types import SimpleNamespace
import numpy as np
import pytest
import torch
from diffusers import AutoencoderTiny, UNet2DConditionModel
from fastapi.testclient import TestClient
from PIL import Image
from safetensors.torch import save_file

from unrealityview.data.flying_cache import CAMERAS, FRAME_IDS, encode_images, pack_mask, write_scene
from unrealityview.pipeline2.difix_refiner import Codec, DifixRefiner
from unrealityview.pipeline2.painter_lora import ConvLinearPainterLoRA


class _DummyScheduler:
    def __init__(self):
        self.timesteps = torch.tensor([199])

    def set_timesteps(self, timesteps, device=None):
        self.timesteps = torch.tensor(timesteps, device=device)

    def scale_model_input(self, z, timestep):
        return z

    def step(self, eps, timestep, z, generator=None, return_dict=False):
        return (z - 0.1 * eps,)


class _DummyDepth(torch.nn.Module):
    def forward(self, batch):
        c, _, h, w = batch.shape
        return torch.full((c, h, w), 10.0, dtype=torch.float32, device=batch.device)


def _make_flying_scene(root, sequence='047', split='val'):
    n = 68
    imgs = [Image.new('RGB', (512, 320), (60, 90, 120)) for _ in range(n)]
    r_imgs = [Image.new('RGB', (512, 320), (40, 70, 100)) for _ in range(n)]
    t_webp, t_off, t_hash = encode_images(imgs)
    r_webp, r_off, r_hash = encode_images(r_imgs)
    imgs_320 = [im.resize((320, 192)) for im in imgs]
    t320_webp, t320_off, t320_hash = encode_images(imgs_320)
    r320_webp, r320_off, r320_hash = encode_images(imgs_320)
    mask_512 = np.ones((n, 320, 512), dtype=bool)
    mask_320 = np.ones((n, 192, 320), dtype=bool)
    poses = torch.eye(4).repeat(n, 6, 1, 1)
    poses[:, :, 0, 3] = torch.arange(n, dtype=torch.float32)[:, None] * 0.2
    k = torch.tensor([[[140.0, 0.0, 128.0], [0.0, 140.0, 80.0], [0.0, 0.0, 1.0]]] * 6).repeat(n, 1, 1, 1)
    tk_512 = torch.tensor([[260.0, 0.0, 256.0], [0.0, 260.0, 160.0], [0.0, 0.0, 1.0]]).repeat(n, 1, 1)
    tk_320 = torch.tensor([[160.0, 0.0, 160.0], [0.0, 160.0, 96.0], [0.0, 0.0, 1.0]]).repeat(n, 1, 1)
    tensors = {
        'camera_latents': torch.zeros(n, 6, 4, 20, 32, dtype=torch.float16),
        'camera_to_world': poses,
        'camera_intrinsics': k,
        'camera_timestamps': torch.arange(n, dtype=torch.float64)[:, None].repeat(1, 6) * 0.1,
        'target_to_world': poses[:, 0].clone(),
        'timestamps': torch.arange(n, dtype=torch.float64) * 0.1,
        'frame_indices': torch.tensor(FRAME_IDS, dtype=torch.int64),
        'target_latents_512': torch.zeros(n, 4, 40, 64, dtype=torch.float16),
        'rough_latents_512': torch.zeros(n, 4, 40, 64, dtype=torch.float16),
        'target_latents_320': torch.zeros(n, 4, 24, 40, dtype=torch.float16),
        'rough_latents_320': torch.zeros(n, 4, 24, 40, dtype=torch.float16),
        'M_512_packed': pack_mask(mask_512),
        'observed_M_512_packed': pack_mask(mask_512),
        'M_320_packed': pack_mask(mask_320),
        'observed_M_320_packed': pack_mask(mask_320),
        'target_intrinsics_512': tk_512,
        'target_intrinsics_320': tk_320,
        'target_rgb_512_webp': t_webp,
        'target_rgb_512_offsets': t_off,
        'rough_rgb_512_webp': r_webp,
        'rough_rgb_512_offsets': r_off,
        'target_rgb_320_webp': t320_webp,
        'target_rgb_320_offsets': t320_off,
        'rough_rgb_320_webp': r320_webp,
        'rough_rgb_320_offsets': r320_off,
    }
    quality = {'passed': True}
    meta = {
        'schema': 'unrealityview.flying.v1',
        'recipe_hash': 'test_recipe',
        'sequence': sequence,
        'split': split,
        'frame_indices': FRAME_IDS,
        'camera_names': CAMERAS,
        'resize_geometry': {'512': {'top': 6, 'resized_size': [512, 307]}},
        'quality': quality,
        'rgb_pixel_sha256': {
            'target_rgb_512': t_hash,
            'rough_rgb_512': r_hash,
            'target_rgb_320': t320_hash,
            'rough_rgb_320': r320_hash,
        },
    }
    (root / sequence).mkdir(parents=True, exist_ok=True)
    Image.new('RGB', (320, 880), (20, 30, 40)).save(root / sequence / 'inspection.png')
    write_scene(root / sequence, tensors, meta, quality)


def test_flying_cockpit_routes_teacher_and_mock_model(tmp_path, monkeypatch):
    from app import server

    cache_dir = tmp_path / 'flying_cache'
    style_dir = tmp_path / 'styles'
    style_dir.mkdir(parents=True)
    _make_flying_scene(cache_dir, '047', 'val')

    tiny = AutoencoderTiny(
        encoder_block_out_channels=(8, 8, 8, 8),
        decoder_block_out_channels=(8, 8, 8, 8),
        num_encoder_blocks=(1, 1, 1, 1),
        num_decoder_blocks=(1, 1, 1, 1),
    ).eval()
    unet = UNet2DConditionModel(
        sample_size=40,
        in_channels=4,
        out_channels=4,
        layers_per_block=1,
        block_out_channels=(8, 16),
        norm_num_groups=4,
        down_block_types=('CrossAttnDownBlock2D', 'DownBlock2D'),
        up_block_types=('UpBlock2D', 'CrossAttnUpBlock2D'),
        cross_attention_dim=8,
        attention_head_dim=4,
    ).eval()
    base_prompt = torch.randn(1, 3, 8)
    refiner = DifixRefiner(unet, _DummyScheduler(), base_prompt, rank=2, alpha=4)
    refiner.eval().fuse()
    refiner.requires_grad_(False)
    style_mgr = ConvLinearPainterLoRA(refiner, rank=2, alpha=4)
    zero_state = style_mgr.state()
    save_file(zero_state, str(style_dir / 'comic_lora.safetensors'))
    save_file({'prompt': torch.randn(1, 3, 8)}, str(style_dir / 'comic_prompt.safetensors'))

    monkeypatch.setattr(server, 'FLYING_CACHE_DIR', cache_dir)
    monkeypatch.setattr(server, 'FLYING_STYLE_DIR', style_dir)
    monkeypatch.setattr(server, '_flying_cache', server.OrderedDict())
    monkeypatch.setattr(server, '_flying_style_cache', {})
    monkeypatch.setattr(
        server,
        '_flying_runtime',
        dict(
            model=refiner,
            codec=Codec(tiny),
            front_tiny=tiny,
            depth_model=_DummyDepth(),
            style_manager=style_mgr,
            zero_state=zero_state,
            base_prompt=base_prompt.clone(),
            frontends={},
        ),
    )

    client = TestClient(server.app)
    health = client.get('/api/health').json()
    assert health['flying_scenes_available'] is True
    assert health['flying_model_available'] is True
    assert health['flying_styles_available'] == ['reality', 'comic']

    scenes = client.get('/api/flying/scenes').json()['scenes']
    assert len(scenes) == 1 and scenes[0]['id'] == '047'

    # Path traversal blocked
    assert client.post('/api/flying/render', json={'scene': '../047'}).status_code == 400
    # Yaw != 0 rejected on cached teacher
    assert client.post('/api/flying/render', json={'scene': '047', 'source': 'teacher', 'yaw': 10.0}).status_code == 422

    # Teacher & rough work with ego_overlay
    res_t = client.post('/api/flying/render', json={'scene': '047', 'source': 'teacher', 'chunk': 1, 'ego_overlay': True})
    assert res_t.status_code == 200
    assert len(res_t.json()['frames']) == 8

    # Model inference with yaw=+15 deg, comic style, ego_overlay=False
    res_m = client.post(
        '/api/flying/render',
        json={'scene': '047', 'source': 'model', 'chunk': 2, 'yaw': 15.0, 'style': 'comic', 'style_strength': 0.7, 'ego_overlay': False},
    )
    assert res_m.status_code == 200, res_m.text
    payload = res_m.json()
    assert len(payload['frames']) == 8
    assert len(payload['camera_frames']) == 8 and len(payload['camera_frames'][0]) == 6
    assert payload['telemetry']['active_style'] == 'comic'
    assert payload['telemetry']['yaw_deg'] == 15.0
    assert payload['telemetry']['frontend_ms'] > 0 and payload['telemetry']['refiner_ms'] > 0
