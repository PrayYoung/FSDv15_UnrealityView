"""Native full-resolution JPEG camera ingest and sync-free depth orbit frontend."""
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from unrealityview.demo.depth_benchmark import graph_connected
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.demo.orbit import ego_pose, past_point_mask
from unrealityview.explicit3d.preprocess import preprocess_rgb
from unrealityview.explicit3d.project import (
    align_camera_scales_fast,
    filter_flying_pixels,
    pinhole_close_once,
    rasterize_batched_history,
    unproject,
)

PANDA_FLYING_CAMERAS = (
    'front_camera',
    'front_left_camera',
    'front_right_camera',
    'left_camera',
    'right_camera',
    'back_camera',
)


def _decode_one(args):
    buf, k_row, depth_size, splat_size = args
    arr = np.frombuffer(buf, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError('Failed to decode native JPEG payload')
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    orig_h, orig_w = rgb.shape[:2]
    depth_rgb = cv2.resize(rgb, depth_size, interpolation=cv2.INTER_AREA)
    splat_rgb = cv2.resize(rgb, splat_size, interpolation=cv2.INTER_AREA)
    k_scaled = np.array(k_row, dtype=np.float32, copy=True)
    k_scaled[0] *= splat_size[0] / float(orig_w)
    k_scaled[1] *= splat_size[1] / float(orig_h)
    return rgb, depth_rgb, splat_rgb, k_scaled


def decode_and_resize_jpegs(
    jpeg_payloads,
    native_ks,
    depth_rgb_size=(640, 384),
    splat_size=(256, 160),
    front_ref_size=(512, 307),
    executor=None,
):
    """Parallel cv2.imdecode + INTER_AREA resize for C synchronized camera JPEGs."""
    if len(jpeg_payloads) != len(native_ks):
        raise ValueError('JPEG payload count must match intrinsics count')
    tasks = [(buf, native_ks[i], depth_rgb_size, splat_size) for i, buf in enumerate(jpeg_payloads)]
    if executor is not None:
        decoded = list(executor.map(_decode_one, tasks))
    else:
        decoded = [_decode_one(t) for t in tasks]
    front_full = decoded[0][0]
    front_resized = cv2.resize(front_full, front_ref_size, interpolation=cv2.INTER_AREA)
    front_padded = np.zeros((320, 512, 3), dtype=np.uint8)
    front_padded[6:313] = front_resized
    depth_rgb = np.stack([d[1] for d in decoded], axis=0)
    splat_rgb = np.stack([d[2] for d in decoded], axis=0)
    k_splat = np.stack([d[3] for d in decoded], axis=0)
    return depth_rgb, splat_rgb, k_splat, front_padded


class NativeOrbitFrontend:
    """Sync-free OrbitFrontend reading raw multi-camera JPEG byte streams."""

    def __init__(
        self,
        depth_model,
        jpeg_frames,
        native_ks,
        camera_to_world,
        target_to_world,
        target_intrinsics,
        *,
        size=392,
        flying_pixel_max_log_diff=0.12,
        device=None,
        match_cache_window=True,
        workers=6,
        record_diagnostics=False,
    ):
        self.depth = depth_model
        self.jpeg_frames = jpeg_frames
        self.native_ks = np.asarray(native_ks, dtype=np.float32)
        self.size = int(size)
        self.flying_pixel_max_log_diff = flying_pixel_max_log_diff
        self.match_cache_window = bool(match_cache_window)
        self.record_diagnostics = bool(record_diagnostics)
        self.device = torch.device(device) if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self._poses_all = torch.as_tensor(camera_to_world, device=self.device, dtype=torch.float32)
        self._front_cpu = np.asarray(camera_to_world[:, 0], dtype=np.float64)
        self._target_w2c_cpu = np.asarray(target_to_world, dtype=np.float64)
        self._target_k_all = torch.as_tensor(target_intrinsics, device=self.device, dtype=torch.float32)
        self.world_cache = {}
        self.stage_timings = []
        self.graphs = []
        self.last_pixel_masks = None
        self.last_splat_ms = None
        self._pool = ThreadPoolExecutor(max_workers=workers) if workers > 1 else None

    def close(self):
        if self._pool is not None:
            self._pool.shutdown(wait=False)
            self._pool = None

    def __del__(self):
        self.close()

    @torch.no_grad()
    def prepare(self, native_idx):
        if native_idx in self.world_cache:
            return
        t0 = time.perf_counter() if self.record_diagnostics else 0.0
        depth_np, splat_np, k_np, front_np = decode_and_resize_jpegs(
            self.jpeg_frames[native_idx],
            self.native_ks,
            executor=self._pool,
        )
        t1 = time.perf_counter() if self.record_diagnostics else 0.0
        depth_rgb = torch.from_numpy(depth_np).to(self.device, dtype=torch.float32) / 255.0
        splat_rgb = torch.from_numpy(splat_np).to(self.device, dtype=torch.float32) / 255.0
        front_ref = torch.from_numpy(front_np).to(self.device, dtype=torch.float32).permute(2, 0, 1)[None] / 255.0
        k = torch.from_numpy(k_np).to(self.device, dtype=torch.float32)
        poses = self._poses_all[native_idx]
        if self.record_diagnostics and self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_d0 = time.perf_counter() if self.record_diagnostics else 0.0
        batch = preprocess_rgb(depth_rgb, self.size)
        if self.device.type == 'cuda':
            with torch.autocast('cuda', dtype=torch.float16):
                raw = self.depth(batch)
        else:
            raw = self.depth(batch)
        depth = F.interpolate(raw.float()[:, None], (160, 256), mode='bilinear', align_corners=True)[:, 0]
        if self.record_diagnostics and self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_d1 = time.perf_counter() if self.record_diagnostics else 0.0
        if not torch.isfinite(depth).all():
            raise ValueError('Nonfinite native metric depth')
        aligned, _, edges = align_camera_scales_fast(depth, k, poses, record_edges=self.record_diagnostics)
        if self.record_diagnostics and self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_s1 = time.perf_counter() if self.record_diagnostics else 0.0
        if self.record_diagnostics:
            self.stage_timings.append(
                dict(
                    native_idx=native_idx,
                    jpeg_decode_cpu_ms=(t1 - t0) * 1000.0,
                    depth_ms=(t_d1 - t_d0) * 1000.0,
                    scale_align_ms=(t_s1 - t_d1) * 1000.0,
                )
            )
            if edges is not None:
                self.graphs.append(graph_connected(len(k), edges))
        valid = torch.isfinite(aligned) & (aligned > 0.05) & (aligned < 120.0)
        if self.flying_pixel_max_log_diff is not None:
            valid = valid & filter_flying_pixels(aligned, self.flying_pixel_max_log_diff)
        world = unproject(torch.where(valid, aligned, torch.zeros_like(aligned)), k, poses)
        self.world_cache[native_idx] = (
            splat_rgb.reshape(-1, 3),
            world.reshape(-1, 3),
            valid.reshape(-1),
            front_ref,
        )

    @torch.no_grad()
    def render_eval_index(self, eval_index, yaw=0.0, history=True):
        native_idx = eval_index + 12
        min_hist = 12 if self.match_cache_window else 0
        start_j = max(min_hist, native_idx - 8) if history else native_idx
        for j in range(start_j, native_idx + 1):
            self.prepare(j)
        if self.record_diagnostics and self.device.type == 'cuda':
            torch.cuda.synchronize()
        t_sp0 = time.perf_counter() if self.record_diagnostics else 0.0
        indices = [native_idx] + (list(range(native_idx - 1, start_j - 1, -1)) if history else [])
        colors_seq = torch.stack([self.world_cache[j][0] for j in indices], dim=0)
        points_seq = torch.stack([self.world_cache[j][1] for j in indices], dim=0)
        valid_seq = torch.stack([self.world_cache[j][2] for j in indices], dim=0).clone()
        front_ref = self.world_cache[native_idx][3]
        ego = ego_pose(self._front_cpu[native_idx])
        base = np.linalg.inv(ego) @ self._target_w2c_cpu[eval_index]
        local = orbit_camera(base, float(yaw))
        if len(indices) > 1:
            valid_seq[1:] &= past_point_mask(points_seq[1:], ego)
        target = torch.as_tensor(ego @ local, device=self.device, dtype=torch.float32)
        k = self._target_k_all[eval_index]
        rough, observed, live_depth = rasterize_batched_history(points_seq, colors_seq, valid_seq, target, k, (512, 320))
        rough, mask, _ = pinhole_close_once(rough, observed)
        rough[:6] = 0
        rough[313:] = 0
        mask[:6] = False
        mask[313:] = False
        observed[:6] = False
        observed[313:] = False
        if self.record_diagnostics:
            if self.device.type == 'cuda':
                torch.cuda.synchronize()
            self.last_splat_ms = (time.perf_counter() - t_sp0) * 1000.0
            self.last_pixel_masks = (observed.detach().clone(), mask.detach().clone())
        for old in list(self.world_cache):
            if old < native_idx - 8:
                del self.world_cache[old]
        return (
            rough.permute(2, 0, 1)[None],
            F.avg_pool2d(mask.float()[None, None], 8),
            F.avg_pool2d(observed.float()[None, None], 8),
            np.linalg.inv(local),
            live_depth,
            front_ref,
        )
