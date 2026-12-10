from types import SimpleNamespace
import numpy as np
import torch

from unrealityview.demo.depth_benchmark import FastOrbitFrontend
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.demo.orbit import ego_pose, past_point_mask, project_past
from unrealityview.explicit3d.project import (
    align_camera_scales,
    align_camera_scales_fast,
    composite_live_first,
    pinhole_close_once,
    project,
    rasterize_batched_history,
    unproject,
)


def _make_poses(n_cams=6, tx=0.0):
    poses = []
    for c in range(n_cams):
        angle = c * (2 * np.pi / max(n_cams, 1)) * 0.15
        ca, sa = np.cos(angle), np.sin(angle)
        p = np.eye(4, dtype=np.float32)
        p[:3, :3] = np.array([[ca, 0.0, sa], [0.0, 1.0, 0.0], [-sa, 0.0, ca]], dtype=np.float32)
        p[:3, 3] = np.array([tx + 0.1 * c, 0.0, 0.0], dtype=np.float32)
        poses.append(p)
    return torch.from_numpy(np.stack(poses))


def test_align_camera_scales_fast_matches_reference():
    torch.manual_seed(7)
    for n_cams, disconnected in ((6, False), (5, False), (6, True)):
        k = torch.tensor([[[120.0, 0.0, 128.0], [0.0, 120.0, 80.0], [0.0, 0.0, 1.0]]] * n_cams)
        poses = _make_poses(n_cams)
        if disconnected:
            poses[4, :3, 3] = torch.tensor([500.0, 500.0, 500.0])
            poses[5, :3, 3] = torch.tensor([-500.0, -500.0, -500.0])
        base = torch.linspace(4.0, 20.0, 160 * 256).reshape(1, 160, 256).repeat(n_cams, 1, 1)
        scale_gt = torch.tensor([1.0, 1.25, 0.8, 1.1, 0.9, 1.3][:n_cams])
        depth = base * scale_gt[:, None, None]

        out_ref, s_ref, edges_ref = align_camera_scales(depth, k, poses, minimum=30)
        out_fast, s_fast, edges_fast = align_camera_scales_fast(depth, k, poses, minimum=30, record_edges=True)
        torch.testing.assert_close(s_fast, s_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_fast, out_ref, atol=1e-4, rtol=1e-5)
        assert edges_fast == edges_ref

        out_fast_noedge, s_fast_noedge, edges_none = align_camera_scales_fast(depth, k, poses, minimum=30, record_edges=False)
        assert edges_none is None
        torch.testing.assert_close(s_fast_noedge, s_ref, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(out_fast_noedge, out_ref, atol=1e-4, rtol=1e-5)


def test_rasterize_batched_history_matches_live_first_reference():
    torch.manual_seed(11)
    t_steps = 9
    c_cams = 3
    h, w = 32, 48
    out_size = (64, 40)
    k = torch.tensor([[[40.0, 0.0, 24.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]] * c_cams)
    target_k = torch.tensor([[55.0, 0.0, 32.0], [0.0, 55.0, 20.0], [0.0, 0.0, 1.0]])

    rgbs = torch.rand(t_steps, c_cams, h, w, 3)
    depths = torch.rand(t_steps, c_cams, h, w) * 30.0 + 1.5
    # Inject discontinuities, infs, and identical z tie values.
    depths[0, 0, 5:10, 5:10] = 6.0
    depths[0, 1, 5:10, 5:10] = 6.0
    depths[1, 0, 10, 10] = float('nan')
    depths[2, 1, 2:4, 2:4] = 80.0
    poses_seq = torch.stack([_make_poses(c_cams, tx=0.4 * (t_steps - 1 - t)) for t in range(t_steps)])
    ego = torch.eye(4, dtype=torch.float32)
    target_pose = torch.eye(4, dtype=torch.float32)
    target_pose[:3, 3] = torch.tensor([0.0, -1.5, -4.0])

    # Reference sequential live-first composite
    ref_rgb, ref_obs, ref_depth = project(rgbs[0], depths[0], k, poses_seq[0], target_pose, target_k, out_size, 0.12)
    for age in range(1, t_steps):
        past_rgb, past_mask, _ = project_past(rgbs[age], depths[age], k, poses_seq[age], target_pose, target_k, out_size, ego, 0.12)
        ref_rgb, ref_obs = composite_live_first(ref_rgb, ref_obs, past_rgb, past_mask)

    # Batched sync-free rasterizer
    from unrealityview.explicit3d.project import filter_flying_pixels

    pts_list, cols_list, val_list = [], [], []
    for age in range(t_steps):
        v = torch.isfinite(depths[age]) & (depths[age] > 0.05) & (depths[age] < 120.0)
        v = v & filter_flying_pixels(depths[age], 0.12)
        pts = unproject(torch.where(v, depths[age], torch.zeros_like(depths[age])), k, poses_seq[age])
        if age > 0:
            v = v & past_point_mask(pts, ego)
        pts_list.append(pts.reshape(-1, 3))
        cols_list.append(rgbs[age].reshape(-1, 3))
        val_list.append(v.reshape(-1))

    fast_rgb, fast_obs, fast_depth = rasterize_batched_history(
        torch.stack(pts_list), torch.stack(cols_list), torch.stack(val_list), target_pose, target_k, out_size
    )
    assert torch.equal(fast_obs, ref_obs)
    torch.testing.assert_close(fast_rgb, ref_rgb, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(fast_depth, ref_depth, equal_nan=True)


class _DummyTiny(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.p = torch.nn.Parameter(torch.zeros(1))

    def decode(self, x):
        # x: (C, 4, 20, 32) -> decoded sample in [-1, 1] of shape (C, 3, 160, 256)
        c = x.shape[0]
        base = x[:, :3, 0, 0].reshape(c, 3, 1, 1).expand(c, 3, 160, 256).float()
        return SimpleNamespace(sample=base.clamp(-1, 1))


class _DummyDepth(torch.nn.Module):
    def forward(self, batch):
        # batch: (C, 3, H, W) -> depth (C, H, W)
        c, _, h, w = batch.shape
        return torch.full((c, h, w), 12.0, dtype=torch.float32, device=batch.device)


def test_fast_orbit_frontend_end_to_end_cpu_parity():
    torch.manual_seed(3)
    t_total = 11
    c_cams = 6
    cams = torch.rand(t_total, c_cams, 4, 20, 32) * 2 - 1
    k = torch.tensor([[[140.0, 0.0, 128.0], [0.0, 140.0, 80.0], [0.0, 0.0, 1.0]]] * c_cams)
    poses = torch.stack([_make_poses(c_cams, tx=0.5 * t) for t in range(t_total)])
    target_k = torch.tensor([[260.0, 0.0, 256.0], [0.0, 260.0, 160.0], [0.0, 0.0, 1.0]])
    data = dict(
        cameras=cams,
        camera_intrinsics=k[None].expand(t_total, -1, -1, -1).clone(),
        camera_to_world=poses,
        target_to_world=poses[:, 0].clone(),
        target_intrinsics=target_k[None].expand(t_total, -1, -1).clone(),
    )
    tiny = _DummyTiny()
    depth_model = _DummyDepth()
    fast = FastOrbitFrontend(tiny, data, depth_model, cameras=tuple(range(c_cams)), size=392, record_graphs=True)

    rough_a, mask_a, obs_a, cam_a, d_a = fast.render(9, 12.0)
    # Render a subsequent frame and verify world_cache was not mutated and eviction ran cleanly.
    rough_b, mask_b, obs_b, cam_b, d_b = fast.render(10, -15.0)
    assert rough_a.shape == (1, 3, 320, 512)
    assert mask_a.shape == (1, 1, 40, 64)
    assert obs_a.shape == (1, 1, 40, 64)
    assert torch.isfinite(rough_a).all() and torch.isfinite(rough_b).all()
    assert 0 not in fast.world_cache and 1 not in fast.world_cache
    assert 2 in fast.world_cache and 10 in fast.world_cache
    assert len(fast.graphs) == 10

    # Compare frame 10 against manual reference using fast.history
    ego = ego_pose(data['camera_to_world'][10, 0].numpy())
    base = np.linalg.inv(ego) @ data['target_to_world'][10].numpy()
    local = orbit_camera(base, -15.0)
    target = torch.as_tensor(ego @ local, dtype=torch.float32)
    ref_r, ref_o, ref_d = project(*fast.history[10], target, data['target_intrinsics'][10], (512, 320), 0.12)
    for j in range(9, 1, -1):
        p_r, p_m, _ = project_past(*fast.history[j], target, data['target_intrinsics'][10], (512, 320), ego, 0.12)
        ref_r, ref_o = composite_live_first(ref_r, ref_o, p_r, p_m)
    ref_r, ref_m, _ = pinhole_close_once(ref_r, ref_o)
    ref_r[:6] = 0
    ref_r[313:] = 0
    ref_m[:6] = False
    ref_m[313:] = False
    ref_o[:6] = False
    ref_o[313:] = False
    torch.testing.assert_close(rough_b, ref_r.permute(2, 0, 1)[None], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(d_b, ref_d, equal_nan=True)
