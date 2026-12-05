"""Frozen orbit/reference decomposition; save eager evidence before compilation."""
import argparse
import json
import math
import signal
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from unrealityview.data.cache import atomic_json
from unrealityview.demo.runtime import load_runtime, refine
from unrealityview.demo.orbit import OrbitFrontend, orbit_yaws, select_angle_matched_camera, encode_camera_reference, ego_pose
from unrealityview.explicit3d.project import filter_flying_pixels
from unrealityview.pipeline2.hybrid_evaluate import rgb_image
from scripts.render_unrealityview_demo import car, gif
from scripts.train_difix_taesd_flying import timing


def sheet(path, rows, labels, columns):
    canvas = Image.new('RGB', (512 * len(columns), 344 * len(rows)), '#101820')
    draw = ImageDraw.Draw(canvas)
    for r, images in enumerate(rows):
        for c, image in enumerate(images):
            canvas.paste(rgb_image(image) if torch.is_tensor(image) else image, (c * 512, r * 344 + 24))
            draw.text((c * 512 + 5, r * 344 + 5), f'{labels[r]} | {columns[c]}', fill='white')
    canvas.save(path)


@torch.no_grad()
def compile_isolation(model, codec, raw, mask, observed, reference, output):
    unet, encoder, decoder = model.unet, codec.vae.encoder, codec.vae.decoder
    result = {'latent_maxabs_threshold': .01, 'strict_less_than': True,
              'scope': 'encoder + fused Difix; decoded RGB also includes decoder',
              'variants': {}, 'compile_timeout_seconds': 360}
    unet.to(memory_format=torch.contiguous_format)
    codec.vae.to(memory_format=torch.contiguous_format)
    baseline_z, baseline_rgb = refine(model, codec, raw.contiguous(), mask, observed, reference)
    baseline_z, baseline_rgb = baseline_z.clone(), baseline_rgb.clone()
    def timeout_handler(*_):
        raise TimeoutError('Compile isolation exceeded 360-second allowance')
    old_handler = signal.signal(signal.SIGALRM, timeout_handler)
    try:
        for name in ('channels_last_only', 'compile_only'):
            row = {'passed': False}
            try:
                # Every arm starts from the identical contiguous eager baseline.
                model.unet = unet; codec.vae.encoder = encoder; codec.vae.decoder = decoder
                unet.to(memory_format=torch.contiguous_format)
                codec.vae.to(memory_format=torch.contiguous_format)
                torch._dynamo.reset()
                if name == 'channels_last_only':
                    unet.to(memory_format=torch.channels_last)
                    codec.vae.to(memory_format=torch.channels_last)
                else:
                    model.unet = torch.compile(unet, mode='reduce-overhead')
                    codec.vae.encoder = torch.compile(encoder, mode='reduce-overhead')
                    codec.vae.decoder = torch.compile(decoder, mode='reduce-overhead')
                signal.alarm(360)
                z, rgb = refine(model, codec, raw.contiguous(), mask, observed, reference)
                torch.cuda.synchronize()
                delta = float((z.float() - baseline_z.float()).abs().max())
                mse = float((rgb - baseline_rgb).square().mean())
                row.update(max_abs_latent_difference=delta,
                           decoded_rgb_l1=float((rgb - baseline_rgb).abs().mean()),
                           decoded_rgb_psnr_db=-10 * math.log10(max(mse, 1e-12)),
                           passed=delta < .01)
                if row['passed']:
                    row['complete_encode_refine_decode'] = timing(lambda: refine(model, codec, raw, mask, observed, reference))
                else:
                    row['reason'] = 'Unchanged strict latent parity gate failed; path not approved'
            except Exception as error:
                row.update(error=f'{type(error).__name__}: {str(error)[-1000:]}', passed=False)
            finally:
                signal.alarm(0)
                model.unet = unet; codec.vae.encoder = encoder; codec.vae.decoder = decoder
                unet.to(memory_format=torch.contiguous_format)
                codec.vae.to(memory_format=torch.contiguous_format)
                result['variants'][name] = row
                atomic_json(output / 'compile_isolation.json', result)
    finally:
        signal.signal(signal.SIGALRM, old_handler)
    return result


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    for key in ('cache', 'adapter', 'output'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args(); out = args.output; out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    val, model, codec, selection = load_runtime(args.cache, args.adapter)
    from tools.chase_3dgs.explicit_proof import load_depth
    depth, pins = load_depth()
    atomic_json(out / 'run_config.json', dict(checkpoint=selection, depth=pins, validation=val.ids,
        native_archive_download=False, reserved_test_access=False, training_updates=0,
        flying_pixel_max_log_diff=.12, stencil='3x3', history='v3 causal 9 timestamps; ground/distant past mask',
        common_postprocess='one pinhole close; active rows 6:313', reference='max optical-axis cosine, including all 6 cameras',
        no_reference='true V1 with ordinary attention; mask adapter retained'))
    records = []; candidates = []; benchmark = None
    for scene, identity in enumerate(val.ids):
        data = val.data[scene]; front = OrbitFrontend(codec.vae, data, depth)
        rows = [[] for _ in range(5)]; ablation = [[] for _ in range(3)]
        for yaw in (-25, -12, 0, 12, 25):
            atomic_json(out / 'progress.json', dict(stage='decomposition', scene=identity, yaw=yaw))
            variants = [front.render(43, yaw, history=False, flying_pixel_max_log_diff=None), front.render(43, yaw, flying_pixel_max_log_diff=None),
                        front.render(43, yaw, flying_pixel_max_log_diff=.12)]
            cam = variants[-1][3]
            ego = ego_pose(data['camera_to_world'][43, 0].numpy())
            target = torch.as_tensor(ego @ np.linalg.inv(cam), dtype=torch.float32)
            camera, scores = select_angle_matched_camera(data['camera_to_world'][43], target)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                fixed = encode_camera_reference(codec, data, 43, 0)
                angle = encode_camera_reference(codec, data, 43, camera)
            for i, value in enumerate(variants): rows[i].append(value[0][0].cpu())
            raw, mask, observed = variants[1][:3]
            rows[3].append(refine(model, codec, raw, mask, observed, fixed)[1][0].cpu())
            raw, mask, observed = variants[2][:3]
            for i, ref in enumerate((fixed, angle, None)):
                ablation[i].append(refine(model, codec, raw, mask, observed, ref)[1][0].cpu())
            rows[4].append(ablation[1][-1])
            records.append(dict(scene=identity, frame=55, yaw=yaw, selected_camera=camera,
                                optical_axis_cosines=scores.tolist(),
                                observed_fraction=[float(x[2].mean()) for x in variants],
                                rough_l1_history_vs_live=float((variants[1][0]-variants[0][0]).abs().mean()),
                                rough_l1_filter_vs_history=float((variants[2][0]-variants[1][0]).abs().mean())))
            if benchmark is None and yaw == 0:
                batch_depth = front.history[43][1]
                benchmark = dict(gpu=torch.cuda.get_device_name(0), precision='BF16 refiner / FP16 depth',
                    flying_pixel_filter_six_cameras=timing(lambda: filter_flying_pixels(batch_depth, .12)),
                    paired_v2=timing(lambda: refine(model, codec, raw, mask, observed, angle)),
                    single_view_v1=timing(lambda: refine(model, codec, raw, mask, observed)),
                    reference_prepare=timing(lambda: encode_camera_reference(codec, data, 43, camera)),
                    timing_scope='Warmed CUDA events; paired/V1 include rough encode, refinement and decode; reference preparation measured separately, excluded from paired timing; depth/reprojection/CPU transfer excluded')
                compile_inputs = tuple(x.clone() for x in (raw, mask, observed, angle))
        sheet(out / f'orbit_decomp_{identity}.png', rows,
              ['Live only', 'V3 history', 'History + depth filter', 'V3 + fixed front refine', 'Filtered + angle refine'],
              [f'yaw {v:+d}' for v in (-25,-12,0,12,25)])
        sheet(out / f'ref_ablation_{identity}.png', ablation,
              ['Fixed front V2', 'Angle-matched V2', 'No reference V1'], [f'yaw {v:+d}' for v in (-25,-12,0,12,25)])
        frames = []; path = []
        for index, yaw in enumerate(orbit_yaws()):
            raw, mask, observed, cam, _ = front.render(index, yaw, flying_pixel_max_log_diff=.12)
            target = torch.as_tensor(ego_pose(data['camera_to_world'][index,0].numpy()) @ np.linalg.inv(cam), dtype=torch.float32)
            camera, scores = select_angle_matched_camera(data['camera_to_world'][index], target)
            with torch.autocast('cuda', dtype=torch.bfloat16): ref = encode_camera_reference(codec, data, index, camera)
            rgb = refine(model, codec, raw, mask, observed, ref)[1][0]
            image, _ = car(rgb, data, index, 'reality', cam)
            frames.append(image); path.append(dict(frame=index+12, yaw=float(yaw), selected_camera=camera))
        gif(frames, out / ('orbit_047_improved.gif' if identity=='047' else 'orbit_074_night_orbit.gif'))
        candidates.append(dict(scene=identity, frames=path, frontend_depth_wall_ms=front.timings))
        del front
    atomic_json(out / 'diagnostic_metrics.json', dict(decomposition=records, orbit=candidates,
        latency=benchmark, visual_review_required=True,
        interpretation='Coverage and image differences are diagnostics, not geometry ground truth or proof of improvement. Filename improved is a requested candidate label.'))
    atomic_json(out / 'progress.json', dict(stage='eager_media_saved_compile_isolation'))
    compile_isolation(model, codec, *compile_inputs, out)
    atomic_json(out / 'summary.json', dict(status='completed', training_updates=0, validation_frames=136,
        orbit_frames=136, total_seconds=time.monotonic()-started, visual_review_required=True))


if __name__ == '__main__': main()
