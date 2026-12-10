"""Quality-gated sync-free depth frontend v2 matrix and synchronized loop benchmark."""
import argparse
import copy
import json
import os
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scripts.benchmark_reality_v4 import visual_gate
from scripts.render_orbit_geometry_diag import sheet
from scripts.render_unrealityview_demo import car, gif
from scripts.train_difix_taesd_flying import timing
from unrealityview.data.cache import atomic_json
from unrealityview.demo.depth_benchmark import BenchFrontend, FastOrbitFrontend, coverage
from unrealityview.demo.ego_car import orbit_camera
from unrealityview.demo.orbit import OrbitFrontend, ego_pose, encode_camera_reference, orbit_yaws
from unrealityview.demo.runtime import load_runtime
from unrealityview.explicit3d.preprocess import depth_input_shape, preprocess_rgb
from unrealityview.explicit3d.project import align_camera_scales, align_camera_scales_fast
from unrealityview.pipeline2.difix_refiner import Codec
from unrealityview.pipeline2.hybrid_evaluate import temporal
from unrealityview.pipeline2.losses import decoded_rgb_for_loss

VARIANTS = [
    ('baseline_6cam_392_eager', 'orig', (0, 1, 2, 3, 4, 5), 392, False),
    ('fast_6cam_392_eager', 'fast', (0, 1, 2, 3, 4, 5), 392, False),
    ('fast_5cam_392_noback_eager', 'fast', (0, 1, 2, 3, 4), 392, False),
    ('fast_6cam_392_compiled', 'fast', (0, 1, 2, 3, 4, 5), 392, True),
    ('fast_5cam_392_noback_compiled', 'fast', (0, 1, 2, 3, 4), 392, True),
    ('fast_6cam_336_compiled', 'fast', (0, 1, 2, 3, 4, 5), 336, True),
]


def ssim(x, y):
    channels = x.shape[1]
    axis = torch.arange(11, device=x.device, dtype=torch.float32) - 5
    g = torch.exp(-axis.square() / (2 * 1.5 ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None].expand(channels, 1, 11, 11)
    mu = lambda a: F.conv2d(a.float(), kernel, groups=channels)
    a, b = mu(x), mu(y)
    va = mu(x * x) - a * a
    vb = mu(y * y) - b * b
    cov = mu(x * y) - a * b
    return float((((2 * a * b + 0.01 ** 2) * (2 * cov + 0.03 ** 2)) / ((a * a + b * b + 0.01 ** 2) * (va + vb + 0.03 ** 2))).mean())


def wall_timing(fn, repeats=10):
    values = []
    for i in range(repeats + 3):
        torch.cuda.synchronize()
        start = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        if i >= 3:
            values.append((time.perf_counter() - start) * 1000)
    return dict(median_ms=float(np.median(values)), p95_ms=float(np.percentile(values, 95)), repeats=repeats)


def make_frontend(kind, front_tiny, data, net, cameras, size, *, record_graphs=False):
    if kind == 'orig':
        return OrbitFrontend(front_tiny, data, net)
    return FastOrbitFrontend(front_tiny, data, net, cameras=cameras, size=size, record_graphs=record_graphs)


@torch.no_grad()
def warmup_compiled_depth(base_depth, cameras, size):
    """Compile an isolated copy per (camera_count, size) outside the 90s probe alarm."""
    shape_hw = depth_input_shape(160, 256, size)
    net = copy.deepcopy(base_depth).to(memory_format=torch.channels_last)
    net = torch.compile(net, mode='reduce-overhead')
    dummy = torch.zeros((len(cameras), 3, shape_hw[0], shape_hw[1]), device='cuda', dtype=torch.float16)
    for _ in range(3):
        with torch.autocast('cuda', dtype=torch.float16):
            out = net(dummy)
        torch.cuda.synchronize()
        if not torch.isfinite(out).all():
            raise ValueError('Nonfinite compiled depth warmup output')
    return net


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
    front_tiny = copy.deepcopy(codec.vae).eval().requires_grad_(False)
    front_codec = Codec(front_tiny)

    model.unet.to(memory_format=torch.channels_last)
    codec.vae.to(memory_format=torch.channels_last)
    model.unet = torch.compile(model.unet, mode='reduce-overhead')
    codec.vae.encoder = torch.compile(codec.vae.encoder, mode='reduce-overhead')
    codec.vae.decoder = torch.compile(codec.vae.decoder, mode='reduce-overhead')

    refs = {}
    for s in range(2):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            refs[s] = encode_camera_reference(front_codec, val.data[s], 43, 0)

    def refine(raw, mask, observed, ref):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, _ = codec.encode(raw)
            z = model(z, ref, mask, observed)
            rgb = decoded_rgb_for_loss(codec.decode(z)).float().clamp(0, 1)
        rgb[:, :, :6] = 0
        rgb[:, :, 313:] = 0
        return z, rgb

    atomic_json(
        out / 'run_config.json',
        dict(
            checkpoint=selected,
            depth=pins,
            variants=[list(v) for v in VARIANTS],
            training_updates=0,
            validation=val.ids,
            native_archive_download=False,
            reserved_test_access=False,
            filter=0.12,
            refiner='Compiled channels-last BF16 V2/front',
            frontend_reference='Original OrbitFrontend, 6 cameras 392 eager FP16; isolated eager BF16 camera Tiny',
            camera_order=['front', 'front_left', 'front_right', 'left', 'right', 'back'],
            quality_gate='All 10 probes RGB PSNR>=40dB and L1<=0.01; winning temporal sequence must also pass; semantic/car review still required',
            input_shapes={str(size): depth_input_shape(160, 256, size) for size in (392, 336)},
            ssim='11x11 Gaussian, sigma 1.5, C1=0.01^2, C2=0.03^2, active crop 6:313',
            default_promoted=False,
        ),
    )

    baseline = {}
    camera_rows = []
    for s, identity in enumerate(val.ids):
        depth.to(memory_format=torch.contiguous_format)
        front = OrbitFrontend(front_tiny, val.data[s], depth)
        provenance = BenchFrontend(front_tiny, val.data[s], depth)
        for yaw in (-25, -12, 0, 12, 25):
            raw, mask, observed, _, _ = front.render(43, yaw)
            z, rgb = refine(raw, mask, observed, refs[s])
            baseline[s, yaw] = (z.clone(), rgb.clone(), float(observed.mean()) * 320 / 307)
            camera_rows.append(dict(scene=identity, **coverage(provenance, 43, yaw)))
        del front, provenance
    atomic_json(out / 'camera_coverage.json', dict(rows=camera_rows, camera_names=['front', 'front_left', 'front_right', 'left', 'right', 'back']))

    def deadline(*_):
        raise TimeoutError('Depth variant exceeded stage allowance')

    previous = signal.signal(signal.SIGALRM, deadline)
    matrix = []
    pictures = {}
    models = {}
    configs = {}
    wall_budget = float(os.environ.get('UNREALITY_WALL_BUDGET_SECONDS', '1800'))

    try:
        for name, kind, cameras, size, compiled in VARIANTS:
            if time.monotonic() - started > wall_budget - 300:
                matrix.append(dict(name=name, status='skipped_lease_headroom', approved=False))
                continue
            row = dict(name=name, kind=kind, status='failed', approved=False, cameras=list(cameras), size=size, compiled=compiled)
            atomic_json(out / 'progress.json', dict(stage='depth_matrix', variant=name))
            try:
                key = (len(cameras), size)
                if compiled:
                    if key not in models:
                        signal.alarm(240)
                        models[key] = warmup_compiled_depth(depth, cameras, size)
                        signal.alarm(0)
                    net = models[key]
                else:
                    net = depth

                signal.alarm(90)
                probes = []
                component = []
                for s, identity in enumerate(val.ids):
                    front = make_frontend(kind, front_tiny, val.data[s], net, cameras, size, record_graphs=False)
                    for yaw in (-25, -12, 0, 12, 25):
                        raw, mask, observed, _, _ = front.render(43, yaw)
                        z, rgb = refine(raw, mask, observed, refs[s])
                        bz, brgb, obs = baseline[s, yaw]
                        q = visual_gate(z, bz, rgb, brgb)
                        q['ssim'] = ssim(rgb[:, :, 6:313], brgb[:, :, 6:313])
                        q.update(
                            scene=identity,
                            yaw=yaw,
                            rough_observed_ratio=float(observed.mean()) * 320 / 307,
                            baseline_rough_observed_ratio=obs,
                            coverage_denominator='512x307 active pixels',
                        )
                        probes.append(q)
                        if yaw in (0, 25):
                            pictures[name, s, yaw] = rgb[0].cpu()

                    if kind == 'orig':
                        bench_front = BenchFrontend(front_tiny, val.data[s], net, cameras=cameras, size=size, stride=1)
                        bench_front.prepare(43)
                        rgb, batch, d, k, poses = bench_front.inputs[43]
                        align_fn = lambda: align_camera_scales(d, k, poses)
                        graphs = bench_front.graphs
                    else:
                        graph_front = FastOrbitFrontend(front_tiny, val.data[s], net, cameras=cameras, size=size, record_graphs=True)
                        graph_front.prepare(43)
                        rgb, batch, d, k, poses = graph_front.inputs[43]
                        graphs = graph_front.graphs
                        del graph_front
                        align_fn = lambda: align_camera_scales_fast(d, k, poses, record_edges=False)

                    def decode():
                        with torch.autocast('cuda', dtype=torch.bfloat16):
                            return front_tiny.decode(val.data[s]['cameras'][43, list(cameras)].cuda()).sample

                    def infer_depth():
                        with torch.autocast('cuda', dtype=torch.float16):
                            return net(batch)

                    def total():
                        front.history.pop(43, None)
                        if hasattr(front, 'world_cache'):
                            front.world_cache.pop(43, None)
                        return front.render(43, 0)

                    components = {
                        ckey: dict(cuda=timing(fn, warmup=3, repeats=10, autocast=False), wall=wall_timing(fn))
                        for ckey, fn in (
                            ('taesd_cam_decode', decode),
                            ('preprocess', lambda: preprocess_rgb(rgb, size)),
                            ('depth_forward', infer_depth),
                            ('scale_align', align_fn),
                            ('reproject_splat', lambda: front.render(43, 0)),
                            ('total_frontend_ms', total),
                        )
                    }
                    component.append(dict(scene=identity, components=components, alignment_graphs=graphs))
                    del front
                    if kind == 'orig':
                        del bench_front

                row.update(
                    status='completed',
                    probes=probes,
                    components=component,
                    approved=all(p['visual_gate_passed'] for p in probes),
                    median_total_frontend_ms=float(np.mean([r['components']['total_frontend_ms']['wall']['median_ms'] for r in component])),
                    min_psnr_db=float(min(p['decoded_rgb_psnr_db'] for p in probes)),
                    max_l1=float(max(p['decoded_rgb_l1'] for p in probes)),
                    mean_ssim=float(np.mean([p['ssim'] for p in probes])),
                )
                configs[name] = (kind, cameras, size, compiled)
                print(
                    f"DEPTH_V2_COMPLETED {name} median={row['median_total_frontend_ms']:.2f}ms "
                    f"min_psnr={row['min_psnr_db']:.2f}dB approved={row['approved']}",
                    flush=True,
                )
            except Exception as error:
                row['error'] = f'{type(error).__name__}: {str(error)[-1000:]}'
                print(f"DEPTH_V2_FAILED {name}: {row['error']}", flush=True)
            finally:
                signal.alarm(0)
                matrix.append(row)
                atomic_json(
                    out / 'frontend_matrix.json',
                    dict(rows=matrix, precision='FP16 depth; BF16 Tiny/refiner', selection_requires_visual_review=True),
                )
    finally:
        signal.signal(signal.SIGALRM, previous)

    approved = [r for r in matrix if r.get('approved')]
    candidate = min(approved, key=lambda r: r['median_total_frontend_ms'])['name'] if approved else 'baseline_6cam_392_eager'
    compiled_done = [r for r in matrix if r.get('status') == 'completed' and r.get('compiled')]
    fastest_compiled = min(compiled_done, key=lambda r: r['median_total_frontend_ms'])['name'] if compiled_done else None

    for s, identity in enumerate(val.ids):
        names = ['baseline_6cam_392_eager']
        for extra in (candidate, fastest_compiled):
            if extra and extra not in names and (extra, s, 0) in pictures:
                names.append(extra)
        for r in sorted(approved, key=lambda r: r['median_total_frontend_ms']):
            if r['name'] not in names and (r['name'], s, 0) in pictures and len(names) < 4:
                names.append(r['name'])
        rows = []
        labels = []
        for name in names:
            if (name, s, 0) not in pictures:
                continue
            for yaw in (0, 25):
                base = baseline[s, yaw][1][0].cpu()
                current = pictures[name, s, yaw]
                rows.append([base, current, ((current - base).abs() * 10).clamp(0, 1)])
                labels.append(f'{name} yaw{yaw}')
        sheet(out / f'variant_compare_{identity}.png', rows, labels, ['Baseline compiled Reality', 'Depth candidate', 'Absolute diff x10'])

    loop_targets = [('baseline', 'baseline_6cam_392_eager'), ('candidate', candidate)]
    if fastest_compiled and fastest_compiled != candidate:
        loop_targets.append(('fastest_compiled_diag', fastest_compiled))

    temporal_rows = []
    e2e = []
    winning_frames = {}
    for s, identity in enumerate(val.ids):
        scene_outputs = {}
        latencies = {}
        for label, name in loop_targets:
            kind, cameras, size, compiled = configs.get(name, ('orig', (0, 1, 2, 3, 4, 5), 392, False))
            net = models.get((len(cameras), size), depth) if compiled else depth
            front = make_frontend(kind, front_tiny, val.data[s], net, cameras, size, record_graphs=False)
            outputs = []
            frames = []
            wall = []
            overlays = []
            for i, yaw in enumerate(orbit_yaws()):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ref = encode_camera_reference(front_codec, val.data[s], i, 0)
                ego = ego_pose(val.data[s]['camera_to_world'][i, 0].numpy())
                local = orbit_camera(np.linalg.inv(ego) @ val.data[s]['target_to_world'][i].numpy(), float(yaw))
                car(Image.new('RGB', (512, 320)), val.data[s], i, 'reality', np.linalg.inv(local))
                torch.cuda.synchronize()
                begin = time.perf_counter()
                raw, mask, observed, cam, _ = front.render(i, yaw)
                _, rgb = refine(raw, mask, observed, ref)
                image, meta = car(rgb[0], val.data[s], i, 'reality', cam)
                torch.cuda.synchronize()
                elapsed = (time.perf_counter() - begin) * 1000
                outputs.append(rgb[0].cpu())
                frames.append(image)
                if i >= 8:
                    wall.append(elapsed)
                    overlays.append(meta)
                atomic_json(out / 'progress.json', dict(stage='temporal_and_e2e', scene=identity, variant=label, frame=i + 12))
            scene_outputs[label] = torch.stack(outputs)
            latencies[label] = dict(
                variant_name=name,
                median_ms=float(np.median(wall)),
                p95_ms=float(np.percentile(wall, 95)),
                fps=1000.0 / float(np.median(wall)),
                frames_measured=60,
                overlay_cache_hit_fraction=sum(m['cache_hit'] for m in overlays) / len(overlays),
                overlay_cpu_median_ms=float(np.median([m['cpu_wall_ms'] for m in overlays])),
                overlay_preload='Each pose sprite warmed before timed loop; dynamic raster cost excluded',
            )
            if label == 'candidate':
                winning_frames[s] = frames
            del front

        base = scene_outputs['baseline']
        current = scene_outputs['candidate']

        def rgb_quality(x, y):
            psnr = float(-10 * torch.log10((x - y).square().mean().clamp_min(1e-12)))
            l1 = float((x - y).abs().mean())
            return dict(decoded_rgb_psnr_db=psnr, decoded_rgb_l1=l1, visual_gate_passed=psnr >= 40 and l1 <= 0.01)

        per_frame = [rgb_quality(x, y) for x, y in zip(current, base)]
        quality = dict(**rgb_quality(current, base), min_frame_psnr_db=min(x['decoded_rgb_psnr_db'] for x in per_frame), max_frame_l1=max(x['decoded_rgb_l1'] for x in per_frame), per_frame=per_frame)
        quality['visual_gate_passed'] = all(x['visual_gate_passed'] for x in per_frame)
        row_temp = dict(scene=identity, candidate=candidate, quality=quality, temporal=temporal(current[:, :, 6:313], base[:, :, 6:313]))
        if 'fastest_compiled_diag' in scene_outputs:
            fc = scene_outputs['fastest_compiled_diag']
            fc_per = [rgb_quality(x, y) for x, y in zip(fc, base)]
            row_temp['fastest_compiled_diag'] = dict(
                variant_name=fastest_compiled,
                **rgb_quality(fc, base),
                min_frame_psnr_db=min(x['decoded_rgb_psnr_db'] for x in fc_per),
                max_frame_l1=max(x['decoded_rgb_l1'] for x in fc_per),
                all_frames_passed=all(x['visual_gate_passed'] for x in fc_per),
                **temporal(fc[:, :, 6:313], base[:, :, 6:313]),
            )
        temporal_rows.append(row_temp)
        e2e.append(dict(scene=identity, variants=latencies))
        if not quality['visual_gate_passed']:
            winning_frames[s] = None

    temporal_pass = all(x['quality']['visual_gate_passed'] for x in temporal_rows)
    if not temporal_pass:
        candidate_note = 'Candidate failed full-sequence gate; no optimization approved. Fast GIFs use baseline.'
        for s, identity in enumerate(val.ids):
            depth.to(memory_format=torch.contiguous_format)
            front = OrbitFrontend(front_tiny, val.data[s], depth)
            frames = []
            for i, yaw in enumerate(orbit_yaws()):
                raw, mask, observed, cam, _ = front.render(i, yaw)
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    ref = encode_camera_reference(front_codec, val.data[s], i, 0)
                _, rgb = refine(raw, mask, observed, ref)
                frames.append(car(rgb[0], val.data[s], i, 'reality', cam)[0])
            winning_frames[s] = frames
    else:
        candidate_note = 'Numerically parity-qualified candidate; semantic/car/ghost review still required before any default change.'

    for s, identity in enumerate(val.ids):
        gif(winning_frames[s], out / f'fast_orbit_{identity}.gif')

    atomic_json(
        out / 'end_to_end_latency.json',
        dict(
            scenes=e2e,
            temporal=temporal_rows,
            candidate=candidate,
            fastest_compiled=fastest_compiled,
            temporal_gate_passed=temporal_pass,
            note=candidate_note,
            scope='Synchronized loop includes current camera-proxy decode/depth/alignment, causal history reprojection/filter/close, compiled refiner, GPU-to-CPU image transfer and cached OpenCV ego lookup/blend; excludes front-reference preparation, native JPEG/pose ingest and display. First 8 frames excluded.',
        ),
    )
    atomic_json(
        out / 'summary.json',
        dict(
            status='completed' if configs else 'matrix_failed',
            training_updates=0,
            validation_frames=136,
            candidate=candidate,
            fastest_compiled=fastest_compiled,
            temporal_gate_passed=temporal_pass,
            default_promoted=False,
            visual_review_required=True,
            total_seconds=time.monotonic() - started,
        ),
    )


if __name__ == '__main__':
    main()
