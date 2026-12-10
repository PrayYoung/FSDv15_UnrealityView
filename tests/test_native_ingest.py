import io
import numpy as np
import torch
from PIL import Image

from unrealityview.demo.native_ingest import NativeOrbitFrontend, decode_and_resize_jpegs


def _encode_jpeg(rgb_array):
    buf = io.BytesIO()
    Image.fromarray(rgb_array).save(buf, format='JPEG', quality=90)
    return buf.getvalue()


class _DummyDepth(torch.nn.Module):
    def forward(self, batch):
        c, _, h, w = batch.shape
        return torch.full((c, h, w), 10.0, dtype=torch.float32, device=batch.device)


def test_decode_and_resize_jpegs_shapes_and_intrinsics():
    native_ks = np.array([[[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]] * 6, dtype=np.float32)
    payloads = []
    for c in range(6):
        arr = np.full((1080, 1920, 3), 20 * (c + 1), dtype=np.uint8)
        payloads.append(_encode_jpeg(arr))
    depth_rgb, splat_rgb, k_splat, front_ref = decode_and_resize_jpegs(payloads, native_ks)
    assert depth_rgb.shape == (6, 384, 640, 3)
    assert splat_rgb.shape == (6, 160, 256, 3)
    assert k_splat.shape == (6, 3, 3)
    assert front_ref.shape == (320, 512, 3)
    assert not front_ref[:6].any() and not front_ref[313:].any()
    assert abs(float(k_splat[0, 0, 0]) - 1000.0 * (256.0 / 1920.0)) < 1e-3
    assert abs(float(k_splat[0, 1, 1]) - 1000.0 * (160.0 / 1080.0)) < 1e-3


def test_native_orbit_frontend_cpu_end_to_end():
    t_native = 24
    eval_len = t_native - 12
    native_ks = np.array([[[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]]] * 6, dtype=np.float32)
    base_jpegs = tuple(_encode_jpeg(np.full((1080, 1920, 3), 80 + 10 * c, dtype=np.uint8)) for c in range(6))
    jpeg_frames = [base_jpegs for _ in range(t_native)]
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, None], t_native, axis=0).repeat(6, axis=1)
    for t in range(t_native):
        poses[t, :, 0, 3] = 0.2 * t
    target_poses = poses[12:, 0].copy()
    target_k = np.repeat(np.array([[260.0, 0.0, 256.0], [0.0, 260.0, 160.0], [0.0, 0.0, 1.0]], dtype=np.float32)[None], eval_len, axis=0)

    front = NativeOrbitFrontend(
        _DummyDepth(),
        jpeg_frames,
        native_ks,
        poses,
        target_poses,
        target_k,
        size=392,
        device='cpu',
        match_cache_window=True,
    )
    try:
        rough, mask, obs, cam, live_depth, front_ref = front.render_eval_index(10, yaw=12.0)
        assert rough.shape == (1, 3, 320, 512)
        assert mask.shape == (1, 1, 40, 64)
        assert obs.shape == (1, 1, 40, 64)
        assert front_ref.shape == (1, 3, 320, 512)
        assert torch.isfinite(rough).all() and torch.isfinite(front_ref).all()
        assert not rough[:, :, :6].any() and not rough[:, :, 313:].any()
        assert 12 not in front.world_cache and 14 in front.world_cache and 22 in front.world_cache
    finally:
        front.close()
