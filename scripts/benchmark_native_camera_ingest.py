"""Benchmark true 1920x1080 native JPEG camera ingest vs 256x160 TAESD proxy path."""
import argparse
import copy
import json
import math
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
import torch
from PIL import Image

from scripts.benchmark_depth_frontend_v2 import wall_timing, warmup_compiled_depth
from scripts.render_orbit_geometry_diag import sheet
from scripts.render_unrealityview_demo import car, gif
from scripts.train_difix_taesd_flying import timing
from unrealityview.data.cache import atomic_json
from unrealityview.data.real_world import pose_matrix
from unrealityview.demo.depth_benchmark import FastOrbitFrontend
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.demo.native_ingest import (
    PANDA_FLYING_CAMERAS,
    NativeOrbitFrontend,
    decode_and_resize_jpegs,
)
from unrealityview.demo.orbit import ego_pose, encode_camera_reference, orbit_yaws
from unrealityview.demo.runtime import load_runtime
from unrealityview.pipeline2.difix_refiner import Codec
from unrealityview.pipeline2.losses import ChannelNormalizedVGG16, decoded_rgb_for_loss


def _remote_zip(spec):
    url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['filename']}"
    return fsspec.open(url, 'rb', block_size=256 * 1024, cache_type='blockcache', cache_options={'maxblocks': 8}).open()


def fetch_validation_jpegs(sequence, spec, max_bytes=160 * 2 ** 20):
    """Fetch only scene 047/074 native camera JPEGs + metadata into RAM via HTTP Range."""
    if sequence not in ('047', '074'):
        raise ValueError('Only validation scenes 047 and 074 are authorized')
    with _remote_zip(spec) as remote, zipfile.ZipFile(remote) as archive:
        cam_meta = {}
        for cam in PANDA_FLYING_CAMERAS:
            prefix = f'pandaset/{sequence}/camera/{cam}'
            intr = json.loads(archive.read(f'{prefix}/intrinsics.json'))
            poses = json.loads(archive.read(f'{prefix}/poses.json'))
            ts = np.asarray(json.loads(archive.read(f'{prefix}/timestamps.json')), dtype=np.float64)
            cam_meta[cam] = (
                np.array([[intr['fx'], 0.0, intr['cx']], [0.0, intr['fy'], intr['cy']], [0.0, 0.0, 1.0]], dtype=np.float32),
                poses,
                ts,
            )
    ref_ts = cam_meta[PANDA_FLYING_CAMERAS[0]][2]
    if len(ref_ts) < 80:
        raise ValueError(f'Expected 80 frames for {sequence}')
    plan = []
    for t in range(80):
        stamp = ref_ts[t]
        for cam in PANDA_FLYING_CAMERAS:
            ts = cam_meta[cam][2]
            idx = int(np.abs(ts - stamp).argmin())
            if abs(float(ts[idx] - stamp)) > 0.06:
                raise ValueError(f'Camera timestamp skew > 60ms in {sequence}/{cam}')
            plan.append((t, cam, f'pandaset/{sequence}/camera/{cam}/{idx:02d}.jpg', idx))

    def worker(cam_subset):
        out = {}
        with _remote_zip(spec) as remote, zipfile.ZipFile(remote) as archive:
            for t, cam, member, idx in plan:
                if cam not in cam_subset:
                    continue
                payload = archive.read(member)
                out[(t, cam)] = (payload, pose_matrix(cam_meta[cam][1][idx]))
        return out

    groups = [set(PANDA_FLYING_CAMERAS[:2]), set(PANDA_FLYING_CAMERAS[2:4]), set(PANDA_FLYING_CAMERAS[4:])]
    with ThreadPoolExecutor(max_workers=3) as pool:
        parts = list(pool.map(worker, groups))
    merged = {}
    for part in parts:
        merged.update(part)

    total_bytes = sum(len(v[0]) for v in merged.values())
    if total_bytes > max_bytes:
        raise ValueError(f'Native JPEGs exceeded {max_bytes} byte ceiling: {total_bytes}')
    jpeg_frames = []
    poses_all = np.zeros((80, 6, 4, 4), dtype=np.float32)
    for t in range(80):
        row_jpegs = []
        for c, cam in enumerate(PANDA_FLYING_CAMERAS):
            payload, mat = merged[(t, cam)]
            row_jpegs.append(payload)
            poses_all[t, c] = mat
        jpeg_frames.append(tuple(row_jpegs))
    native_ks = np.stack([cam_meta[cam][0] for cam in PANDA_FLYING_CAMERAS], axis=0)
    return dict(
        jpeg_frames=jpeg_frames,
        native_ks=native_ks,
        camera_to_world=poses_all,
        total_jpeg_bytes=total_bytes,
    )


@torch.no_grad()
def teacher_metrics(preds, data, vgg):
    psnrs, vggs, hole_l1s = [], [], []
    for i in range(len(preds)):
        x = preds[i : i + 1, :, 6:313].cuda()
        y = data['truth'][i : i + 1, :, 6:313].cuda().float() / 255.0
        mse = float((x - y).square().mean().clamp_min(1e-12))
        psnrs.append(-10.0 * math.log10(mse))
        vggs.append(float(vgg(x, y)))
        m0 = (~data['pixel_mask'][i : i + 1, :, 6:313]).cuda().float()
        denom = (m0.sum() * 3.0).clamp_min(1.0)
        hole_l1s.append(float(((x - y).abs() * m0).sum() / denom))
    return dict(
        psnr_db=float(np.mean(psnrs)),
        vgg=float(np.mean(vggs)),
        hole_l1=float(np.mean(hole_l1s)),
        frames=len(preds),
    )


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    for k in ('cache', 'adapter', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    a = p.parse_args()
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    val, model, codec, selected = load_runtime(a.cache, a.adapter)
    from tools.chase_3dgs.explicit_proof import load_depth

    depth, pins = load_depth()
    depth.to(memory_format=torch.contiguous_format)
    compiled_depth_336 = warmup_compiled_depth(depth, (0, 1, 2, 3, 4, 5), 336)

    front_tiny = copy.deepcopy(codec.vae).eval().requires_grad_(False)
    front_codec = Codec(front_tiny)
    model.unet.to(memory_format=torch.channels_last)
    codec.vae.to(memory_format=torch.channels_last)
    model.unet = torch.compile(model.unet, mode='reduce-overhead')
    codec.vae.encoder = torch.compile(codec.vae.encoder, mode='reduce-overhead')
    codec.vae.decoder = torch.compile(codec.vae.decoder, mode='reduce-overhead')

    def refine(raw, mask, observed, ref):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, _ = codec.encode(raw)
            z = model(z, ref, mask, observed)
            rgb = decoded_rgb_for_loss(codec.decode(z)).float().clamp(0, 1)
        rgb[:, :, :6] = 0
        rgb[:, :, 313:] = 0
        return z, rgb

    archive_spec = json.loads(Path('configs/pandaset_archive.json').read_text())
    atomic_json(
        out / 'run_config.json',
        dict(
            checkpoint=selected,
            depth=pins,
            archive=archive_spec,
            validation=val.ids,
            reserved_test_access=False,
            native_persisted=False,
            scope='Ephemeral RAM HTTP-Range fetch of 047/074 native 1920x1080 JPEGs; live front-ref encode included in all steady-state loops',
        ),
    )

    vgg = ChannelNormalizedVGG16().cuda().eval()
    ingest_rows = []
    quality_rows = []

    for s, identity in enumerate(val.ids):
        atomic_json(out / 'progress.json', dict(stage='fetch_native_jpegs', scene=identity))
        native = fetch_validation_jpegs(identity, archive_spec)
        np.testing.assert_allclose(
            native['camera_to_world'][12:80],
            val.data[s]['camera_to_world'].numpy(),
            atol=1e-4,
        )

        # Stage-level measurements at eval index 43 (native frame 55)
        proxy_front = FastOrbitFrontend(front_tiny, val.data[s], depth, cameras=(0, 1, 2, 3, 4, 5), size=392)
        nat_392 = NativeOrbitFrontend(
            depth,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            val.data[s]['target_to_world'].numpy(),
            val.data[s]['target_intrinsics'].numpy(),
            size=392,
            match_cache_window=True,
        )
        nat_336 = NativeOrbitFrontend(
            compiled_depth_336,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            val.data[s]['target_to_world'].numpy(),
            val.data[s]['target_intrinsics'].numpy(),
            size=336,
            match_cache_window=True,
        )

        # Warm up both frontends and refiner at index 43
        raw_p, mask_p, obs_p, cam_p, _ = proxy_front.render(43, 0.0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref_p = encode_camera_reference(front_codec, val.data[s], 43, 0)
        refine(raw_p, mask_p, obs_p, ref_p)

        raw_n, mask_n, obs_n, cam_n, _, fref_n = nat_392.render_eval_index(43, 0.0)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            ref_n = front_codec.encode(fref_n)[0]
        refine(raw_n, mask_n, obs_n, ref_n)

        def _proxy_cam_decode():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return front_tiny.decode(val.data[s]['cameras'][43].cuda()).sample

        def _native_ref_encode():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return front_codec.encode(fref_n)

        def _proxy_ref_encode():
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return encode_camera_reference(front_codec, val.data[s], 43, 0)

        stages = dict(
            native_jpeg_total_mib=native['total_jpeg_bytes'] / (1024 * 1024),
            native_jpeg_decode_resize_cpu_ms=wall_timing(
                lambda: decode_and_resize_jpegs(native['jpeg_frames'][55], native['native_ks'], executor=nat_392._pool),
                repeats=20,
            ),
            proxy_taesd_cam_decode_ms=wall_timing(
                _proxy_cam_decode,
                repeats=20,
            ),
            native_front_ref_encode_ms=wall_timing(
                _native_ref_encode,
                repeats=20,
            ),
            proxy_front_ref_encode_ms=wall_timing(
                _proxy_ref_encode,
                repeats=20,
            ),
            compiled_refiner_ms=timing(lambda: refine(raw_n, mask_n, obs_n, ref_n), warmup=5, repeats=20, autocast=False),
        )

        # Full 68-frame Pose-B (yaw=0) + steady-state 60-frame loop (eval indices 8..67)
        arms = {}
        for arm_name, mode in (
            ('proxy_eager_392', 'proxy'),
            ('native_jpeg_eager_392', 'nat392'),
            ('native_jpeg_compiled_336', 'nat336'),
        ):
            if mode == 'proxy':
                fe = FastOrbitFrontend(front_tiny, val.data[s], depth, cameras=(0, 1, 2, 3, 4, 5), size=392)
            elif mode == 'nat392':
                fe = NativeOrbitFrontend(
                    depth,
                    native['jpeg_frames'],
                    native['native_ks'],
                    native['camera_to_world'],
                    val.data[s]['target_to_world'].numpy(),
                    val.data[s]['target_intrinsics'].numpy(),
                    size=392,
                    match_cache_window=True,
                )
            else:
                fe = NativeOrbitFrontend(
                    compiled_depth_336,
                    native['jpeg_frames'],
                    native['native_ks'],
                    native['camera_to_world'],
                    val.data[s]['target_to_world'].numpy(),
                    val.data[s]['target_intrinsics'].numpy(),
                    size=336,
                    match_cache_window=True,
                )
            preds = []
            wall = []
            overlays = []
            for i in range(68):
                ego = ego_pose(val.data[s]['camera_to_world'][i, 0].numpy())
                local = orbit_camera(np.linalg.inv(ego) @ val.data[s]['target_to_world'][i].numpy(), 0.0)
                car(Image.new('RGB', (512, 320)), val.data[s], i, 'reality', np.linalg.inv(local))
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                if mode == 'proxy':
                    raw, mask, obs, cam, _ = fe.render(i, 0.0)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        ref = encode_camera_reference(front_codec, val.data[s], i, 0)
                else:
                    raw, mask, obs, cam, _, fref = fe.render_eval_index(i, 0.0)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        ref = front_codec.encode(fref)[0]
                _, rgb = refine(raw, mask, obs, ref)
                _, meta = car(rgb[0], val.data[s], i, 'reality', cam)
                torch.cuda.synchronize()
                dt = (time.perf_counter() - t0) * 1000.0
                preds.append(rgb[0].cpu())
                if i >= 8:
                    wall.append(dt)
                    overlays.append(meta['cpu_wall_ms'])
                atomic_json(out / 'progress.json', dict(stage='loop_benchmark', scene=identity, arm=arm_name, frame=i + 12))
            if hasattr(fe, 'close'):
                fe.close()
            del fe
            stacked = torch.stack(preds)
            arms[arm_name] = dict(
                preds=stacked,
                median_ms=float(np.median(wall)),
                p95_ms=float(np.percentile(wall, 95)),
                fps=1000.0 / float(np.median(wall)),
                overlay_median_ms=float(np.median(overlays)),
                frames_measured=60,
            )

        # Render 68-frame orbit GIF with native_jpeg_compiled_336
        nat_orbit = NativeOrbitFrontend(
            compiled_depth_336,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            val.data[s]['target_to_world'].numpy(),
            val.data[s]['target_intrinsics'].numpy(),
            size=336,
            match_cache_window=True,
        )
        orbit_frames = []
        for i, yaw in enumerate(orbit_yaws()):
            raw, mask, obs, cam, _, fref = nat_orbit.render_eval_index(i, yaw)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ref = front_codec.encode(fref)[0]
            _, rgb = refine(raw, mask, obs, ref)
            orbit_frames.append(car(rgb[0], val.data[s], i, 'reality', cam)[0])
        nat_orbit.close()
        gif(orbit_frames, out / f'native_orbit_{identity}.gif')

        teacher_43 = val.data[s]['truth'][43].float() / 255.0
        sheet(
            out / f'proxy_vs_native_{identity}.png',
            [[arms['proxy_eager_392']['preds'][43], arms['native_jpeg_eager_392']['preds'][43], arms['native_jpeg_compiled_336']['preds'][43], teacher_43]],
            [f'Scene {identity}'],
            ['Proxy 392 Eager', 'Native JPEG 392 Eager', 'Native JPEG 336 Compiled', 'Generated Teacher'],
        )

        q_scene = {}
        loop_scene = {}
        for arm_name, data_arm in arms.items():
            q_scene[arm_name] = teacher_metrics(data_arm['preds'], val.data[s], vgg)
            loop_scene[arm_name] = {k: v for k, v in data_arm.items() if k != 'preds'}
        quality_rows.append(dict(scene=identity, variants=q_scene))
        ingest_rows.append(dict(scene=identity, stages=stages, loops=loop_scene))

        nat_392.close()
        nat_336.close()
        del native

    atomic_json(out / 'ingest_benchmark.json', dict(gpu=torch.cuda.get_device_name(0), scenes=ingest_rows))
    atomic_json(out / 'teacher_quality.json', dict(scenes=quality_rows, note='Pose-B (yaw=0) 68 frames/scene vs generated 3DGS+Difix teacher'))
    atomic_json(
        out / 'summary.json',
        dict(
            status='completed',
            training_updates=0,
            validation_frames=136,
            default_promoted=False,
            visual_review_required=True,
            total_seconds=time.monotonic() - started,
        ),
    )


if __name__ == '__main__':
    main()
