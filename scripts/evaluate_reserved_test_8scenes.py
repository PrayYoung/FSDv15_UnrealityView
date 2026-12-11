"""Strictly frozen, zero-tuning evaluation across all 8 reserved PandaSet test scenes."""
import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import fsspec
import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from PIL import Image
from safetensors.torch import load_file

from scripts.benchmark_depth_frontend_v2 import warmup_compiled_depth
from scripts.render_orbit_geometry_diag import sheet
from scripts.render_unrealityview_demo import car, gif, grid
from tools.chase_3dgs.flying_plan import resize_geometry
from unrealityview.data.cache import atomic_json
from unrealityview.data.real_world import CV_TO_FLU, pose_matrix
from unrealityview.demo.native_ingest import PANDA_FLYING_CAMERAS, NativeOrbitFrontend
from unrealityview.demo.orbit import orbit_yaws
from unrealityview.demo.runtime import pinned_files
from unrealityview.pipeline2.difix_refiner import Codec, DifixRefiner
from unrealityview.pipeline2.hybrid_evaluate import rgb_image, temporal
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.pipeline2.painter_lora import ConvLinearPainterLoRA
from unrealityview.pipeline2.painter_losses import PainterLoss, light_mask, luma

EXPECTED_TEST_SCENES = ('001', '005', '008', '020', '035', '051', '055', '065')
REALITY_ADAPTER_SHA256 = '8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8'
STYLE_PINNED_SHA256 = {
    'comic_lora.safetensors': 'cdf15e1d9435d845af4c6ad6ed64f58b9fd94999762f9675dd5e91fe5261c8c9',
    'ukiyoe_lora.safetensors': '41980acb3f661034371aed730efefca1847b800726a0c0e66f306319a527cf8e',
    'comic_prompt.safetensors': 'b14d99dbbebf08b5fac61466740d06447432c95741426a5239a97b1bae950c0d',
    'ukiyoe_prompt.safetensors': '0a43e1cf6cf98892eeb27bde48bfbaf8c3211be593823b0116a9fce91dc29418',
}
YAWS = (-25, -12, 0, 12, 25)
SOURCE_SIZE = (640, 384)


def chase_pose_b(front_pose, width=640, height=384, back=5.5, height_m=3.0, pitch=17.0, fov=75.0):
    ego = np.asarray(front_pose, dtype=np.float64).copy()
    ego[:3, :3] = ego[:3, :3] @ CV_TO_FLU.T
    angle = math.radians(pitch)
    c, s = math.cos(angle), math.sin(angle)
    relative = np.eye(4, dtype=np.float64)
    relative[:3, :3] = np.array([[0.0, -s, c], [-1.0, 0.0, 0.0], [0.0, -c, -s]], dtype=np.float64)
    relative[:3, 3] = [-back, 0.0, height_m]
    focal = width / (2.0 * math.tan(math.radians(fov) / 2.0))
    k = np.array([[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return ego @ relative, k


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(2 ** 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _remote_zip(spec):
    url = f"https://huggingface.co/datasets/{spec['repo']}/resolve/{spec['revision']}/{spec['filename']}"
    return fsspec.open(url, 'rb', block_size=256 * 1024, cache_type='blockcache', cache_options={'maxblocks': 8}).open()


def fetch_scene_jpegs(sequence, spec, allowed_scenes=EXPECTED_TEST_SCENES, max_bytes=180 * 2 ** 20):
    """Fetch 80 frames x 6 cameras of native JPEGs + poses/intrinsics into RAM with retry."""
    if sequence not in allowed_scenes:
        raise ValueError(f'Unauthorized sequence for frozen test evaluator: {sequence}')
    last_err = None
    for attempt in range(3):
        try:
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
        except Exception as err:
            last_err = err
            if attempt < 2:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f'Failed to stream scene {sequence} after 3 attempts: {last_err}')


def synthesize_pose_b(camera_to_world):
    """Build exact Pose-B target poses and 512x320 intrinsics for frames 12..79."""
    targets = []
    target_ks = []
    for t in range(12, 80):
        pose_b, k_b = chase_pose_b(np.asarray(camera_to_world[t, 0], dtype=np.float64))
        k_512, _ = resize_geometry(SOURCE_SIZE, (512, 320), k_b)
        targets.append(pose_b)
        target_ks.append(k_512)
    return np.asarray(targets, dtype=np.float32), np.asarray(target_ks, dtype=np.float32)


def _median_or_none(values):
    return float(np.median(values)) if values else None


def _p95_or_none(values):
    return float(np.percentile(values, 95)) if values else None


@torch.no_grad()
def style_preservation_metrics(styled, reality, hole_mask_active, criterion):
    """Style-vs-Reality diagnostics on active rows 6:313."""
    contents = []
    hole_lumas = []
    light_l1s = []
    holes = hole_mask_active.float()
    for start in range(0, len(styled), 4):
        x = styled[start : start + 4, :, 6:313].cuda().float()
        b = reality[start : start + 4, :, 6:313].cuda().float()
        h = holes[start : start + 4, None].cuda().float()
        with torch.autocast('cuda', dtype=torch.bfloat16):
            fx = criterion.extract(x)
            fb = criterion.extract(b)
            contents.append(
                float(
                    sum(
                        (
                            F.normalize(fx[k].float(), dim=1, eps=1e-6)
                            - F.normalize(fb[k].float(), dim=1, eps=1e-6)
                        )
                        .square()
                        .sum(1)
                        .mean()
                        for k in (8, 15, 22)
                    )
                    / 3.0
                )
            )
        hole_lumas.append(float(((luma(x) - luma(b)).abs() * h).sum() / h.sum().clamp_min(1.0)))
        lm = light_mask(b)
        light_l1s.append(float(((x - b).abs() * lm).sum() / (lm.sum() * 3.0).clamp_min(1.0)))
    return dict(
        vgg_content_vs_reality=float(np.mean(contents)),
        luma_hole_l1_vs_reality=float(np.mean(hole_lumas)),
        signal_light_l1_vs_reality=float(np.mean(light_l1s)),
    )


def _macro_avg(rows, path):
    vals = []
    for r in rows:
        cur = r
        for k in path:
            cur = cur[k]
        vals.append(float(cur))
    return float(np.mean(vals))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--adapter', type=Path, required=True)
    parser.add_argument('--styles-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=False)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required for reserved test evaluation')
    import cv2

    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    started = time.monotonic()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)

    # 1. Hard verification of test split & frozen weights
    split_cfg = json.loads(Path('configs/pandaset_validated_pilot.json').read_text())
    test_scenes = tuple(row['sequence'] for row in split_cfg['sequences'] if row['split'] == 'test')
    if test_scenes != EXPECTED_TEST_SCENES:
        raise ValueError(f'Unexpected test split: {test_scenes}')
    if file_sha256(args.adapter) != REALITY_ADAPTER_SHA256:
        raise ValueError('Frozen Reality adapter SHA256 mismatch')
    for fname, expected_sha in STYLE_PINNED_SHA256.items():
        if file_sha256(args.styles_dir / fname) != expected_sha:
            raise ValueError(f'Frozen style SHA256 mismatch: {fname}')

    archive_spec = json.loads(Path('configs/pandaset_archive.json').read_text())
    contract = json.loads(Path('configs/difix_taesd_contract.json').read_text())
    pinned_files(contract)

    # 2. Load Difix + Reality adapter + TAESD + style LoRAs & prompts, pre-fuse, then compile once
    sys.path.insert(0, str(Path('.cache/third_party/difix/src').resolve()))
    from pipeline_difix import DifixPipeline

    pipe = DifixPipeline.from_pretrained(
        contract['model_repo'],
        revision=contract['model_revision'],
        code_revision=contract['model_revision'],
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).to('cuda')
    prompts = {
        'reality': pipe.encode_prompt('remove degradation', 'cuda', 1, False)[0].to(torch.bfloat16).detach().clone(),
        'comic': load_file(str(args.styles_dir / 'comic_prompt.safetensors'))['prompt'].to('cuda', dtype=torch.bfloat16).detach().clone(),
        'ukiyoe': load_file(str(args.styles_dir / 'ukiyoe_prompt.safetensors'))['prompt'].to('cuda', dtype=torch.bfloat16).detach().clone(),
    }
    model = DifixRefiner(pipe.unet, pipe.scheduler, prompts['reality'].clone(), 16, 32)
    model.restore_adapter(load_file(str(args.adapter)))
    model.eval().fuse()
    model.requires_grad_(False)

    tiny_pin = json.loads(Path('configs/pixart_stateless_pins.json').read_text())['taesd']
    tiny = AutoencoderTiny.from_pretrained(
        tiny_pin['repo'],
        revision=tiny_pin['revision'],
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).cuda().eval().requires_grad_(False)
    pipe.vae.to('cpu')
    pipe.text_encoder.to('cpu')
    pipe.vae = None
    pipe.text_encoder = None
    del pipe
    torch.cuda.empty_cache()

    codec = Codec(tiny)
    front_tiny = copy.deepcopy(tiny).eval().requires_grad_(False)
    front_codec = Codec(front_tiny)

    style = ConvLinearPainterLoRA(model, 16, 32)
    zero_state = style.state()
    comic_state = load_file(str(args.styles_dir / 'comic_lora.safetensors'))
    ukiyoe_state = load_file(str(args.styles_dir / 'ukiyoe_lora.safetensors'))
    fused_target_weights = {}
    for mode_name, st_dict, alpha in (
        ('reality', zero_state, 0.0),
        ('comic', comic_state, 1.0),
        ('ukiyoe', ukiyoe_state, 1.0),
    ):
        style.restore(st_dict)
        with style.fused(alpha):
            fused_target_weights[mode_name] = {
                name: model.unet.get_submodule(name).weight.detach().cpu().clone()
                for name in style.names
            }
    style.restore(zero_state)
    style.set_scale(0.0)
    for name in style.names:
        parent, _, leaf = name.rpartition('.')
        target_parent = model.unet.get_submodule(parent) if parent else model.unet
        layer = model.unet.get_submodule(name)
        setattr(target_parent, leaf, layer.fused())
    target_params = {name: model.unet.get_submodule(name).weight for name in style.names}
    del style, zero_state, comic_state, ukiyoe_state

    model.unet.to(memory_format=torch.channels_last)
    codec.vae.to(memory_format=torch.channels_last)
    model.unet = torch.compile(model.unet, mode='reduce-overhead')
    codec.vae.encoder = torch.compile(codec.vae.encoder, mode='reduce-overhead')
    codec.vae.decoder = torch.compile(codec.vae.decoder, mode='reduce-overhead')

    active_mode = [None]

    def set_mode(mode_name):
        if active_mode[0] == mode_name:
            return
        wmap = fused_target_weights[mode_name]
        for mod_name, w_cpu in wmap.items():
            target_params[mod_name].copy_(w_cpu.to(device=target_params[mod_name].device, dtype=target_params[mod_name].dtype))
        model.prompt.copy_(prompts[mode_name])
        torch.cuda.synchronize()
        active_mode[0] = mode_name

    def refine_step(raw, mask_lat, obs_lat, ref_lat):
        with torch.autocast('cuda', dtype=torch.bfloat16):
            z, _ = codec.encode(raw)
            z = model(z, ref_lat, mask_lat, obs_lat)
            rgb = decoded_rgb_for_loss(codec.decode(z)).float().clamp(0, 1)
        rgb[:, :, :6] = 0
        rgb[:, :, 313:] = 0
        return rgb

    # Warm compiled refiner + verify mode weight swap survives reduce-overhead graph replay
    dummy_raw = torch.zeros(1, 3, 320, 512, device='cuda', dtype=torch.float32)
    dummy_m = torch.ones(1, 1, 40, 64, device='cuda', dtype=torch.float32)
    dummy_ref = torch.zeros(1, 4, 40, 64, device='cuda', dtype=torch.bfloat16)
    set_mode('reality')
    warm_r0 = refine_step(dummy_raw, dummy_m, dummy_m, dummy_ref).clone()
    set_mode('comic')
    warm_c = refine_step(dummy_raw, dummy_m, dummy_m, dummy_ref).clone()
    set_mode('reality')
    warm_r1 = refine_step(dummy_raw, dummy_m, dummy_m, dummy_ref).clone()
    if float((warm_r0 - warm_c).abs().max()) < 1e-3 or float((warm_r0 - warm_r1).abs().max()) > 1e-4:
        raise RuntimeError('Compiled in-place weight swap verification failed')
    del dummy_raw, dummy_m, dummy_ref, warm_r0, warm_c, warm_r1

    from tools.chase_3dgs.explicit_proof import load_depth

    depth_392, depth_pins = load_depth()
    depth_392.to(memory_format=torch.contiguous_format)
    compiled_depth_336 = warmup_compiled_depth(depth_392, (0, 1, 2, 3, 4, 5), 336)
    criterion = PainterLoss().cuda().eval()

    atomic_json(
        out / 'run_config.json',
        dict(
            test_scenes=list(test_scenes),
            frames_evaluated=68,
            frame_indices=list(range(12, 80)),
            total_unseen_frames=544,
            reality_adapter_sha256=REALITY_ADAPTER_SHA256,
            style_sha256=STYLE_PINNED_SHA256,
            depth=depth_pins,
            archive=archive_spec,
            flying_pixel_max_log_diff=0.12,
            gpu=torch.cuda.get_device_name(0),
            note='Strictly frozen zero-tuning 8-scene out-of-sample test; no offline 3DGS teacher is fitted on test scenes.',
        ),
    )

    eval_rows = []
    latency_rows = []
    data_receipt_rows = []
    overview_rows = []
    orbit_rows = []

    for sequence in test_scenes:
        atomic_json(out / 'progress.json', dict(stage='fetch_native_test_scene', scene=sequence))
        native = fetch_scene_jpegs(sequence, archive_spec)
        target_to_world_np, target_k_np = synthesize_pose_b(native['camera_to_world'])
        scene_stub = dict(
            camera_to_world=torch.from_numpy(native['camera_to_world'][12:80]),
            target_to_world=torch.from_numpy(target_to_world_np),
            target_intrinsics=torch.from_numpy(target_k_np),
        )
        data_receipt_rows.append(dict(scene=sequence, native_jpeg_bytes=native['total_jpeg_bytes'], frames=80, eval_frames=68))

        # --- Mode 1: reality_392_eager + cache frontend outputs for Comic/Ukiyo-e ---
        fe_392 = NativeOrbitFrontend(
            depth_392,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            target_to_world_np,
            target_k_np,
            size=392,
            flying_pixel_max_log_diff=0.12,
            match_cache_window=True,
            record_diagnostics=True,
        )
        set_mode('reality')
        preds_392 = []
        raw_392_cpu = []
        front_refs_cpu = []
        obs_masks_cpu = []
        hole_masks_cpu = []
        cached_inputs_392 = []
        wall_392 = []
        yaw5_imgs = None
        frame55_r392_ego = None
        frame55_raw = None
        frame55_front = None

        for i in range(68):
            car(Image.new('RGB', (512, 320)), scene_stub, i, 'reality')
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw, mask_lat, obs_lat, cam, _, fref = fe_392.render_eval_index(i, 0.0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ref_lat = front_codec.encode(fref)[0]
            rgb = refine_step(raw, mask_lat, obs_lat, ref_lat)
            ego_img, _ = car(rgb[0], scene_stub, i, 'reality', cam)
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) * 1000.0
            if i >= 8:
                wall_392.append(dt)

            obs_px, mask_px = fe_392.last_pixel_masks
            obs_masks_cpu.append(obs_px.cpu())
            hole_masks_cpu.append((~mask_px).cpu())
            preds_392.append(rgb[0].cpu().half())
            raw_392_cpu.append(raw[0].cpu().half())
            front_refs_cpu.append(fref[0].cpu().half())
            cached_inputs_392.append((raw.cpu().half(), mask_lat.cpu().half(), obs_lat.cpu().half(), ref_lat.cpu().half(), cam))

            if i == 43:
                frame55_r392_ego = ego_img
                frame55_raw = rgb_image(raw[0])
                frame55_front = rgb_image(fref[0])
                yaw5_imgs = []
                for y in YAWS:
                    ry, my, oy, cy, _, fyref = fe_392.render_eval_index(43, float(y))
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        ry_lat = front_codec.encode(fyref)[0]
                    y_rgb = refine_step(ry, my, oy, ry_lat)
                    yaw5_imgs.append(car(y_rgb[0], scene_stub, 43, 'reality', cy)[0])

            atomic_json(out / 'progress.json', dict(stage='eval_392_eager', scene=sequence, frame=i + 12))

        fe_392_timings = list(fe_392.stage_timings)
        conn_frac = float(np.mean(fe_392.graphs)) if fe_392.graphs else 0.0
        fe_392.close()
        del fe_392

        # --- Mode 2: reality_336_compiled ---
        fe_336 = NativeOrbitFrontend(
            compiled_depth_336,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            target_to_world_np,
            target_k_np,
            size=336,
            flying_pixel_max_log_diff=0.12,
            match_cache_window=True,
            record_diagnostics=True,
        )
        preds_336 = []
        wall_336 = []
        splat_336_ms = []
        frontref_336_ms = []
        refiner_336_ms = []
        overlay_336_ms = []
        for i in range(68):
            car(Image.new('RGB', (512, 320)), scene_stub, i, 'reality')
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            raw, mask_lat, obs_lat, cam, _, fref = fe_336.render_eval_index(i, 0.0)
            torch.cuda.synchronize()
            t1 = time.perf_counter()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ref_lat = front_codec.encode(fref)[0]
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            rgb = refine_step(raw, mask_lat, obs_lat, ref_lat)
            torch.cuda.synchronize()
            t3 = time.perf_counter()
            _, ov_meta = car(rgb[0], scene_stub, i, 'reality', cam)
            torch.cuda.synchronize()
            t4 = time.perf_counter()
            if i >= 8:
                wall_336.append((t4 - t0) * 1000.0)
                splat_336_ms.append(float(fe_336.last_splat_ms or 0.0))
                frontref_336_ms.append((t2 - t1) * 1000.0)
                refiner_336_ms.append((t3 - t2) * 1000.0)
                overlay_336_ms.append(float(ov_meta['cpu_wall_ms']))
            preds_336.append(rgb[0].cpu().half())
            atomic_json(out / 'progress.json', dict(stage='eval_336_compiled', scene=sequence, frame=i + 12))

        fe_336_timings = list(fe_336.stage_timings[8:]) if len(fe_336.stage_timings) > 8 else list(fe_336.stage_timings)
        fe_336.close()
        del fe_336

        # --- Modes 3 & 4: comic_v2_a1 & ukiyoe_v2_a1 ---
        style_preds = {}
        frame55_style = {}
        for mode_name in ('comic', 'ukiyoe'):
            set_mode(mode_name)
            seq_list = []
            for i, (raw_h, m_h, o_h, r_h, cam) in enumerate(cached_inputs_392):
                rgb = refine_step(raw_h.cuda().float(), m_h.cuda().float(), o_h.cuda().float(), r_h.cuda().to(torch.bfloat16))
                seq_list.append(rgb[0].cpu().half())
                if i == 43:
                    frame55_style[mode_name] = car(rgb[0], scene_stub, i, 'reality', cam)[0]
            style_preds[mode_name] = torch.stack(seq_list)

        preds_392_t = torch.stack(preds_392).float()
        preds_336_t = torch.stack(preds_336).float()
        raw_392_t = torch.stack(raw_392_cpu).float()
        front_refs_t = torch.stack(front_refs_cpu).float()
        obs_masks_t = torch.stack(obs_masks_cpu)
        hole_masks_t = torch.stack(hole_masks_cpu)

        # Metrics on active rows 6:313
        obs_active = obs_masks_t[:, 6:313]
        hole_active = hole_masks_t[:, 6:313]
        luma_weights = torch.tensor([0.2126, 0.7152, 0.0722])[None, :, None, None]
        mean_luma = float((front_refs_t[:, :, 6:313] * luma_weights).sum(1).mean())

        obs_psnrs = []
        obs_l1s = []
        for idx in range(68):
            m_i = obs_active[idx]
            cnt = int(m_i.sum()) * 3
            if cnt == 0:
                continue
            diff = preds_392_t[idx, :, 6:313][:, m_i] - raw_392_t[idx, :, 6:313][:, m_i]
            mse = float(diff.square().mean().clamp_min(1e-12))
            obs_psnrs.append(-10.0 * math.log10(mse))
            obs_l1s.append(float(diff.abs().mean()))

        comic_t = style_preds['comic'].float()
        ukiyoe_t = style_preds['ukiyoe'].float()

        eval_rows.append(
            dict(
                scene=sequence,
                frames=68,
                geometry_coverage=dict(
                    rough_observed_ratio=float(obs_active.float().mean()),
                    hole_ratio=float(hole_active.float().mean()),
                    scale_align_connected_frac=conn_frac,
                    mean_front_camera_luminance=mean_luma,
                ),
                observed_real_pixel_fidelity=dict(
                    psnr_db=float(np.mean(obs_psnrs)),
                    l1=float(np.mean(obs_l1s)),
                    frames=len(obs_psnrs),
                ),
                temporal=dict(
                    reality_392_eager=temporal(preds_392_t[:, :, 6:313], raw_392_t[:, :, 6:313]),
                    reality_336_compiled=temporal(preds_336_t[:, :, 6:313], raw_392_t[:, :, 6:313]),
                    comic_v2_a1=temporal(comic_t[:, :, 6:313], preds_392_t[:, :, 6:313]),
                    ukiyoe_v2_a1=temporal(ukiyoe_t[:, :, 6:313], preds_392_t[:, :, 6:313]),
                ),
                style_vs_reality=dict(
                    comic_v2_a1=style_preservation_metrics(comic_t, preds_392_t, hole_active, criterion),
                    ukiyoe_v2_a1=style_preservation_metrics(ukiyoe_t, preds_392_t, hole_active, criterion),
                ),
            )
        )

        latency_rows.append(
            dict(
                scene=sequence,
                frames_measured=60,
                reality_392_eager=dict(
                    median_ms=float(np.median(wall_392)),
                    p95_ms=float(np.percentile(wall_392, 95)),
                    fps=1000.0 / float(np.median(wall_392)),
                ),
                reality_336_compiled=dict(
                    median_ms=float(np.median(wall_336)),
                    p95_ms=float(np.percentile(wall_336, 95)),
                    fps=1000.0 / float(np.median(wall_336)),
                ),
                reality_336_compiled_breakdown_ms=dict(
                    jpeg_decode_cpu_ms=_median_or_none([r['jpeg_decode_cpu_ms'] for r in fe_336_timings]),
                    depth_ms=_median_or_none([r['depth_ms'] for r in fe_336_timings]),
                    scale_align_ms=_median_or_none([r['scale_align_ms'] for r in fe_336_timings]),
                    splat_ms=_median_or_none(splat_336_ms),
                    front_ref_ms=_median_or_none(frontref_336_ms),
                    refiner_ms=_median_or_none(refiner_336_ms),
                    overlay_ms=_median_or_none(overlay_336_ms),
                ),
                reality_392_prepare_ms=dict(
                    jpeg_decode_cpu_ms=_median_or_none([r['jpeg_decode_cpu_ms'] for r in fe_392_timings]),
                    depth_ms=_median_or_none([r['depth_ms'] for r in fe_392_timings]),
                    scale_align_ms=_median_or_none([r['scale_align_ms'] for r in fe_392_timings]),
                ),
            )
        )

        overview_rows.append([frame55_front, frame55_raw, frame55_r392_ego, frame55_style['comic'], frame55_style['ukiyoe']])
        orbit_rows.append(yaw5_imgs)

        del native, cached_inputs_392, preds_392, preds_336, style_preds
        del preds_392_t, preds_336_t, raw_392_t, front_refs_t, obs_masks_t, hole_masks_t, comic_t, ukiyoe_t
        gc.collect()
        torch.cuda.empty_cache()

    # 3. Render 8-row uncurated overview & 5-yaw orbit proof sheets
    sheet(
        out / 'test_8scenes_overview_frame55.png',
        overview_rows,
        list(test_scenes),
        ['Native Front Cam', 'Raw Rough Projection', 'Reality v4 (ego)', 'Comic v2 1-step (ego)', 'Ukiyo-e v2 1-step (ego)'],
    )
    sheet(
        out / 'test_8scenes_orbits_5yaw.png',
        orbit_rows,
        list(test_scenes),
        ['-25 deg', '-12 deg', '0 deg', '+12 deg', '+25 deg'],
    )

    # 4. Programmatic brightest-day and darkest-night scene selection
    luma_table = [
        dict(scene=r['scene'], mean_luma=r['geometry_coverage']['mean_front_camera_luminance'])
        for r in eval_rows
    ]
    brightest = max(luma_table, key=lambda r: r['mean_luma'])
    darkest = min(luma_table, key=lambda r: r['mean_luma'])
    selection_receipt = dict(
        rule='Programmatic argmax/argmin of mean_front_camera_luminance (Rec.709 Y = 0.2126R + 0.7152G + 0.0722B over active rows 6:313, 68 frames/scene); zero manual cherry-picking.',
        brightest_day=brightest,
        darkest_night=darkest,
        all_scenes=luma_table,
    )
    atomic_json(out / 'selection_receipt.json', selection_receipt)

    # 5. Render 68-frame 4-panel + orbit GIFs & 5-angle strips for brightest and darkest scenes
    selected_sequences = []
    for seq_id in (brightest['scene'], darkest['scene']):
        if seq_id not in selected_sequences:
            selected_sequences.append(seq_id)

    for sequence in selected_sequences:
        atomic_json(out / 'progress.json', dict(stage='highlight_media', scene=sequence))
        native = fetch_scene_jpegs(sequence, archive_spec)
        target_to_world_np, target_k_np = synthesize_pose_b(native['camera_to_world'])
        scene_stub = dict(
            camera_to_world=torch.from_numpy(native['camera_to_world'][12:80]),
            target_to_world=torch.from_numpy(target_to_world_np),
            target_intrinsics=torch.from_numpy(target_k_np),
        )
        fe = NativeOrbitFrontend(
            depth_392,
            native['jpeg_frames'],
            native['native_ks'],
            native['camera_to_world'],
            target_to_world_np,
            target_k_np,
            size=392,
            flying_pixel_max_log_diff=0.12,
            match_cache_window=True,
        )

        # Render 4-panel world+ego GIF across 68 frames
        frames_4p = []
        yaws_68 = orbit_yaws(68)
        orbit_frames = {'reality_v4': [], 'comic_v2': [], 'ukiyoe_v2': []}
        angle5 = {'reality_v4': [], 'comic_v2': [], 'ukiyoe_v2': []}

        for i in range(68):
            raw, mask_lat, obs_lat, cam, _, fref = fe.render_eval_index(i, 0.0)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                ref_lat = front_codec.encode(fref)[0]
            imgs = [rgb_image(fref[0])]
            for mode_name in ('reality', 'comic', 'ukiyoe'):
                set_mode(mode_name)
                rgb = refine_step(raw, mask_lat, obs_lat, ref_lat)
                imgs.append(car(rgb[0], scene_stub, i, 'reality', cam)[0])
            tile = grid(imgs, ['Native Front Cam', 'Reality v4', 'Comic v2 1-step', 'Ukiyo-e v2 1-step'])
            frames_4p.append(tile)
            if i == 43:
                tile.save(out / f'hero_{sequence}_test_4panel_ego.png')

            # Orbit frame at yaws_68[i]
            y_raw, y_m, y_o, y_cam, _, y_fref = fe.render_eval_index(i, float(yaws_68[i]))
            with torch.autocast('cuda', dtype=torch.bfloat16):
                y_ref = front_codec.encode(y_fref)[0]
            for mode_name, out_key in (('reality', 'reality_v4'), ('comic', 'comic_v2'), ('ukiyoe', 'ukiyoe_v2')):
                set_mode(mode_name)
                y_rgb = refine_step(y_raw, y_m, y_o, y_ref)
                orbit_frames[out_key].append(car(y_rgb[0], scene_stub, i, 'reality', y_cam)[0])

            if i == 43:
                for yaw in YAWS:
                    a_raw, a_m, a_o, a_cam, _, a_fref = fe.render_eval_index(43, float(yaw))
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        a_ref = front_codec.encode(a_fref)[0]
                    for mode_name, out_key in (('reality', 'reality_v4'), ('comic', 'comic_v2'), ('ukiyoe', 'ukiyoe_v2')):
                        set_mode(mode_name)
                        a_rgb = refine_step(a_raw, a_m, a_o, a_ref)
                        angle5[out_key].append(car(a_rgb[0], scene_stub, 43, 'reality', a_cam)[0])

        gif(frames_4p, out / f'unreality_{sequence}_test_4panel_ego.gif')
        for out_key, label in (('reality_v4', 'Reality v4'), ('comic_v2', 'Comic v2'), ('ukiyoe_v2', 'Ukiyo-e v2')):
            gif(orbit_frames[out_key], out / f'orbit_{sequence}_{out_key}_test.gif')
            sheet(
                out / f'orbit_{sequence}_{out_key}_test_angles.png',
                [angle5[out_key]],
                [f'{sequence} {label}'],
                [f'{y:+d} deg' for y in YAWS],
            )
        fe.close()
        del fe, native, frames_4p, orbit_frames, angle5
        gc.collect()
        torch.cuda.empty_cache()

    # 6. Write final JSON reports & summary
    eval_macro = dict(
        geometry_coverage=dict(
            rough_observed_ratio=_macro_avg(eval_rows, ('geometry_coverage', 'rough_observed_ratio')),
            hole_ratio=_macro_avg(eval_rows, ('geometry_coverage', 'hole_ratio')),
            scale_align_connected_frac=_macro_avg(eval_rows, ('geometry_coverage', 'scale_align_connected_frac')),
            mean_front_camera_luminance=_macro_avg(eval_rows, ('geometry_coverage', 'mean_front_camera_luminance')),
        ),
        observed_real_pixel_fidelity=dict(
            psnr_db=_macro_avg(eval_rows, ('observed_real_pixel_fidelity', 'psnr_db')),
            l1=_macro_avg(eval_rows, ('observed_real_pixel_fidelity', 'l1')),
        ),
        temporal={
            mode: dict(
                frame_delta_l1=_macro_avg(eval_rows, ('temporal', mode, 'frame_delta_l1')),
                motion_residual_l1=_macro_avg(eval_rows, ('temporal', mode, 'motion_residual_l1')),
            )
            for mode in ('reality_392_eager', 'reality_336_compiled', 'comic_v2_a1', 'ukiyoe_v2_a1')
        },
        style_vs_reality={
            mode: dict(
                vgg_content_vs_reality=_macro_avg(eval_rows, ('style_vs_reality', mode, 'vgg_content_vs_reality')),
                luma_hole_l1_vs_reality=_macro_avg(eval_rows, ('style_vs_reality', mode, 'luma_hole_l1_vs_reality')),
                signal_light_l1_vs_reality=_macro_avg(eval_rows, ('style_vs_reality', mode, 'signal_light_l1_vs_reality')),
            )
            for mode in ('comic_v2_a1', 'ukiyoe_v2_a1')
        },
    )
    atomic_json(
        out / 'evaluation_8scenes.json',
        dict(
            scenes=eval_rows,
            macro_average=eval_macro,
            teacher_disclosure='No offline 3DGS teacher is fitted on the 8 reserved test scenes; all metrics are teacher-free real-camera / Reality-relative diagnostics.',
        ),
    )

    lat_macro = dict(
        reality_392_eager=dict(
            median_ms=_macro_avg(latency_rows, ('reality_392_eager', 'median_ms')),
            p95_ms=_macro_avg(latency_rows, ('reality_392_eager', 'p95_ms')),
            fps=_macro_avg(latency_rows, ('reality_392_eager', 'fps')),
        ),
        reality_336_compiled=dict(
            median_ms=_macro_avg(latency_rows, ('reality_336_compiled', 'median_ms')),
            p95_ms=_macro_avg(latency_rows, ('reality_336_compiled', 'p95_ms')),
            fps=_macro_avg(latency_rows, ('reality_336_compiled', 'fps')),
        ),
        reality_336_compiled_breakdown_ms={
            k: _macro_avg(latency_rows, ('reality_336_compiled_breakdown_ms', k))
            for k in ('jpeg_decode_cpu_ms', 'depth_ms', 'scale_align_ms', 'splat_ms', 'front_ref_ms', 'refiner_ms', 'overlay_ms')
        },
    )
    atomic_json(
        out / 'latency_8scenes.json',
        dict(
            gpu=torch.cuda.get_device_name(0),
            scenes=latency_rows,
            macro_average=lat_macro,
            scope='60 steady-state native-JPEG frames after 8-frame warmup per scene; includes JPEG decode+resize, depth, scale alignment, 9-ts history splat, live front-ref TAESD encode, fused compiled 1-step refiner, and OpenCV ego overlay.',
        ),
    )
    atomic_json(out / 'data_receipt.json', dict(scenes=data_receipt_rows, ephemeral_ram_only=True, jpegs_persisted=False))
    atomic_json(
        out / 'summary.json',
        dict(
            status='completed',
            training_updates=0,
            scenes_evaluated=len(eval_rows),
            unseen_frames_evaluated=sum(r['frames'] for r in eval_rows),
            test_split_locked=True,
            visual_review_required=True,
            total_seconds=time.monotonic() - started,
        ),
    )


if __name__ == '__main__':
    main()
