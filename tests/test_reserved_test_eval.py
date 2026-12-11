"""Unit tests for NativeOrbitFrontend diagnostics, Pose-B synthesis, and reserved test campaign wiring."""
import json
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from scripts.evaluate_reserved_test_8scenes import EXPECTED_TEST_SCENES, synthesize_pose_b
from tools.next_steps_campaign import SPECS, run_campaign
from unrealityview.demo.native_ingest import NativeOrbitFrontend


class _DummyDepth(torch.nn.Module):
    def forward(self, batch):
        return torch.full((len(batch), batch.shape[2], batch.shape[3]), 12.0, dtype=torch.float32, device=batch.device)


def _jpeg_bytes(color):
    buf = BytesIO()
    Image.new('RGB', (320, 180), color).save(buf, format='JPEG', quality=85)
    return buf.getvalue()


def test_native_frontend_record_diagnostics_cpu():
    frames = [tuple(_jpeg_bytes((30 + c * 20, 60 + t * 5, 90)) for c in range(6)) for t in range(14)]
    native_ks = np.array([[[220.0, 0.0, 160.0], [0.0, 220.0, 90.0], [0.0, 0.0, 1.0]]] * 6, dtype=np.float32)
    poses = np.repeat(np.eye(4, dtype=np.float32)[None, None], 14, axis=0).repeat(6, axis=1)
    for t in range(14):
        poses[t, :, 0, 3] = t * 0.5
    t_w2c, t_k = synthesize_pose_b(np.concatenate([poses, np.repeat(poses[-1:], 66, axis=0)], axis=0))
    assert t_w2c.shape == (68, 4, 4) and t_k.shape == (68, 3, 3)

    fe = NativeOrbitFrontend(
        _DummyDepth(),
        frames,
        native_ks,
        poses,
        t_w2c[:2],
        t_k[:2],
        size=196,
        device='cpu',
        match_cache_window=True,
        workers=2,
        record_diagnostics=True,
    )
    try:
        raw, mask, obs, cam, live_depth, fref = fe.render_eval_index(0, 0.0)
        assert raw.shape == (1, 3, 320, 512)
        assert fref.shape == (1, 3, 320, 512)
        assert len(fe.stage_timings) == 1
        assert all(k in fe.stage_timings[0] for k in ('jpeg_decode_cpu_ms', 'depth_ms', 'scale_align_ms'))
        assert fe.last_splat_ms is not None and fe.last_splat_ms >= 0.0
        obs_px, closed_px = fe.last_pixel_masks
        assert obs_px.shape == (320, 512) and closed_px.shape == (320, 512)
        assert not obs_px[:6].any() and not obs_px[313:].any()
    finally:
        fe.close()


def test_reserved_test_spec_and_guards(tmp_path):
    split_cfg = json.loads(Path('configs/pandaset_validated_pilot.json').read_text())
    test_scenes = tuple(row['sequence'] for row in split_cfg['sequences'] if row['split'] == 'test')
    assert test_scenes == EXPECTED_TEST_SCENES

    spec = SPECS['reserved_test_8scenes']
    assert spec['split'] == ()
    for rel in spec['required_files']:
        assert (Path.cwd() / rel).is_file()

    repo = tmp_path / 'repo'
    (repo / spec['result']).mkdir(parents=True)
    state_dir = tmp_path / 'states'
    state_dir.mkdir()
    with pytest.raises(RuntimeError, match='Result directory already exists'):
        run_campaign(repo, state_dir, 'reserved_test_8scenes')
