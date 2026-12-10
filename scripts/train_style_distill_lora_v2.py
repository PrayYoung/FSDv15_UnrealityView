"""Stronger single-pass style LoRA v2: Conv+Linear LoRA, style prompts, dual-view + spatial-tile distillation."""
import argparse
import gc
import hashlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from safetensors.torch import load_file, save_file

from scripts.benchmark_depth_frontend_v2 import ssim
from scripts.painter_v2_evaluate import black, compile_benchmark, four_panel_media, metrics
from scripts.render_orbit_geometry_diag import sheet
from scripts.render_unrealityview_demo import car, gif
from scripts.train_difix_taesd_flying import preencode, prepare, refs, timing
from scripts.train_style_distill_lora import render_student, teacher_fidelity, to_u8
from unrealityview.data.cache import atomic_json
from unrealityview.demo.controlnet import WildStyler, canny_map, reality_depth
from unrealityview.demo.depth_benchmark import FastOrbitFrontend
from unrealityview.demo.orbit import encode_camera_reference
from unrealityview.demo.runtime import pinned_files, refine
from unrealityview.pipeline2.difix_refiner import Codec, DifixRefiner
from unrealityview.pipeline2.distill_losses import DistillLossV2
from unrealityview.pipeline2.flying_data import FlyingScenes
from unrealityview.pipeline2.losses import decoded_rgb_for_loss
from unrealityview.pipeline2.painter_lora import ConvLinearPainterLoRA
from unrealityview.pipeline2.painter_pairs import augment_pairs, consecutive_pairs


def seed():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)


def load_runtime_with_prompts(cache, adapter, prompt_map):
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA required')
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
        contract['model_repo'],
        revision=contract['model_revision'],
        code_revision=contract['model_revision'],
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16,
    ).to('cuda')
    difix_prompts = {
        name: pipe.encode_prompt(text, 'cuda', 1, False)[0].to(torch.bfloat16).detach()
        for name, text in prompt_map.items()
    }
    model = DifixRefiner(pipe.unet, pipe.scheduler, difix_prompts['reality'], 16, 32)
    model.restore_adapter(load_file(str(adapter)))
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
    return val, model, Codec(tiny), selection, difix_prompts


def predict_both(model, codec, b):
    rough = b['rough_z'].detach().requires_grad_(torch.is_grad_enabled())
    z, ref_z = model.forward_both(rough, b['reference_z'], b['mask'], b['observed'])
    rgb = decoded_rgb_for_loss(codec.decode(z)).float()
    return z, ref_z, rgb


def prepare_distill_v2(dataset, pairs, codec, style_name, hole_prob, ref_drop, augment=True):
    b = prepare(dataset, pairs, codec, False)
    if augment:
        b, _ = augment_pairs(b, hole_prob, ref_drop)
        b['rough_z'], _ = codec.encode(b['rough_rgb'])
    b['teacher_rgb'] = torch.stack([dataset.data[s][f'teacher_{style_name}_u8'][i] for s, i in pairs]).cuda().float() / 255.0
    b['teacher_z'] = torch.stack([dataset.data[s][f'teacher_{style_name}_z'][i] for s, i in pairs]).cuda().float()
    b['teacher_ref_z'] = torch.stack([dataset.data[s][f'teacher_{style_name}_ref_z'][i] for s, i in pairs]).cuda().float()
    b['reality_rgb'] = torch.stack([dataset.data[s]['reality_u8'][i] for s, i in pairs]).cuda().float() / 255.0
    return b


@torch.no_grad()
def generate_teachers_v2(train, val, model, codec, depth_model, styler, config, out):
    styles = config['styles']
    teacher_cfg = config['teacher_settings']
    teacher_bench = None
    for split_name, dataset in (('train', train), ('val', val)):
        for s, identity in enumerate(dataset.ids):
            data = dataset.data[s]
            reality_list = []
            t_u8 = {name: [] for name in styles}
            t_z = {name: [] for name in styles}
            t_ref_z = {name: [] for name in styles}
            for i in range(68):
                atomic_json(out / 'progress.json', dict(stage='teacher_cache_v2', split=split_name, scene=identity, frame=i + 12))
                raw = data['rough_rgb'][i : i + 1].cuda().float() / 255.0
                mask = data['mask'][i : i + 1].cuda().float()
                observed = data['observed'][i : i + 1].cuda().float()
                ref_z = data['reference_z'][i : i + 1].cuda()
                _, reality = refine(model, codec, raw, mask, observed, ref_z)
                ref_rgb = data['reference_rgb'][i : i + 1].cuda().float()
                pair_rgb = torch.cat((reality, ref_rgb), dim=0)
                depth_cond = reality_depth(depth_model, pair_rgb)
                canny_cond = canny_map(pair_rgb)
                reality_list.append(to_u8(reality))
                for name in styles:
                    cfg = teacher_cfg[name]
                    trgb = styler(
                        pair_rgb,
                        depth_cond,
                        canny_cond,
                        name,
                        seed=int(cfg['seed_base']) + s,
                        strength=float(cfg['strength']),
                        scale=float(cfg['depth_scale']),
                        steps=int(cfg['steps']),
                        use_canny=bool(cfg['use_canny']),
                        canny_scale=float(cfg.get('canny_scale', 0.30)),
                    )
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        tz, _ = codec.encode(trgb)
                    t_u8[name].append(to_u8(trgb[0:1]))
                    t_z[name].append(tz[0].to(torch.bfloat16).cpu())
                    t_ref_z[name].append(tz[1].to(torch.bfloat16).cpu())
                if split_name == 'val' and s == 0 and i == 43:
                    teacher_bench = dict(
                        teacher_depth_canny_4step_single=timing(
                            lambda: styler(
                                reality,
                                depth_cond[0:1],
                                canny_cond[0:1],
                                'comic',
                                seed=917,
                                strength=float(teacher_cfg['comic']['strength']),
                                scale=float(teacher_cfg['comic']['depth_scale']),
                                steps=int(teacher_cfg['comic']['steps']),
                                use_canny=bool(teacher_cfg['comic']['use_canny']),
                                canny_scale=float(teacher_cfg['comic'].get('canny_scale', 0.30)),
                            ),
                            warmup=3,
                            repeats=10,
                            autocast=False,
                        )
                    )
            data['reality_u8'] = torch.stack(reality_list)
            for name in styles:
                data[f'teacher_{name}_u8'] = torch.stack(t_u8[name])
                data[f'teacher_{name}_z'] = torch.stack(t_z[name])
                data[f'teacher_{name}_ref_z'] = torch.stack(t_ref_z[name])
        if split_name == 'val':
            for s, identity in enumerate(val.ids):
                d = val.data[s]
                row = [d['reality_u8'][43].float() / 255.0] + [d[f'teacher_{name}_u8'][43].float() / 255.0 for name in styles]
                sheet(out / f'teacher_preview_{identity}.png', [row], [f'Scene {identity}'], ['Reality'] + [f'{n} 4-step CN teacher' for n in styles])
    return teacher_bench


def main():
    p = argparse.ArgumentParser()
    for k in ('cache', 'adapter', 'output'):
        p.add_argument('--' + k, type=Path, required=True)
    args = p.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    seed()

    config = json.loads(Path('configs/style_distill_lora_v2.json').read_text())
    val, model, codec, selection, difix_prompts = load_runtime_with_prompts(args.cache, args.adapter, config['difix_prompts'])
    if torch.cuda.get_device_properties(0).total_memory < 22 * 2 ** 30:
        raise RuntimeError('At least 22 GiB usable VRAM required')
    selection_data = json.loads(Path('configs/flying_export_selection.json').read_text())
    train = FlyingScenes(args.cache, selection_data, 'train')
    if set(train.ids) & set(val.ids):
        raise ValueError('Train/validation overlap')

    for pname, ptensor in difix_prompts.items():
        if pname != 'reality':
            save_file({'prompt': ptensor.float().cpu().contiguous()}, str(out / f'{pname}_prompt.safetensors'))

    atomic_json(
        out / 'data_receipt.json',
        dict(
            train=train.ids,
            val=val.ids,
            manifests=train.receipts + val.receipts,
            reserved_test_access=False,
            native_archive_download=False,
            target='Paired dual-view (chase + front reference) 4-step Depth+Canny ControlNet/LCM teachers',
        ),
    )

    refs(train, codec)
    preencode(train, codec)
    refs(val, codec)
    preencode(val, codec)

    from tools.chase_3dgs.explicit_proof import load_depth

    depth_model, depth_pins = load_depth()
    styler = WildStyler(codec.vae, extra_prompts={'ukiyoe': config['prompts']['ukiyoe']})
    atomic_json(
        out / 'run_config.json',
        dict(
            **config,
            checkpoint=selection,
            depth=depth_pins,
            controlnet_pins=styler.pins,
            gpu=torch.cuda.get_device_name(0),
            adapter_kind='ConvLinearPainterLoRA (attention+FFN linears + ResNet 3x3 conv1/conv2/conv_out)',
            inference='Single merged Difix+TAESD UNet pass with style prompt; 4-step ControlNet teacher offline',
        ),
    )

    teacher_bench = generate_teachers_v2(train, val, model, codec, depth_model, styler, config, out)
    del styler, depth_model
    gc.collect()
    torch.cuda.empty_cache()

    criterion = DistillLossV2(weights=config['weights']).cuda().eval()
    style = ConvLinearPainterLoRA(model, config['rank'], config['alpha'])
    zero = style.state()
    params = style.parameters()
    if any('lora_' not in key for key in params):
        raise ValueError('Only fresh style LoRA may train')
    frozen = {n: p.detach().clone() for n, p in model.mask_embed.named_parameters()}
    atomic_json(
        out / 'parameters.json',
        dict(
            trainable=sum(p.numel() for p in params.values()),
            bytes_fp32=sum(p.numel() * 4 for p in params.values()),
            module_count=len(style.names),
            shapes={n: list(p.shape) for n, p in params.items()},
            mask_embed_frozen=True,
            taesd_frozen=True,
        ),
    )

    model.unet.enable_gradient_checkpointing()

    def optimizer():
        return torch.optim.AdamW(params.values(), lr=config['learning_rate'], weight_decay=config['weight_decay'])

    opt = optimizer()

    def update(name):
        model.train()
        model.prompt.copy_(difix_prompts[name])
        opt.zero_grad(set_to_none=True)
        terms = {}
        for _ in range(config['grad_accum']):
            pairs = consecutive_pairs(len(train.data), 68)
            with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                b = prepare_distill_v2(
                    train,
                    pairs,
                    codec,
                    name,
                    config['hole_dropout_prob'],
                    config['reference_dropout_prob'],
                    augment=True,
                )
                z, pred_ref_z, rgb = predict_both(model, codec, b)
                ref_active = b['reference_z'].flatten(1).abs().sum(1) > 0
                p_ref = pred_ref_z[ref_active] if ref_active.any() else None
                t_ref = b['teacher_ref_z'][ref_active] if ref_active.any() else None
                loss, parts = criterion(z, b['teacher_z'], rgb, b['teacher_rgb'], b['reality_rgb'], pred_ref_z=p_ref, teacher_ref_z=t_ref)
            if not torch.isfinite(loss):
                raise ValueError('Nonfinite distill v2 loss')
            (loss / config['grad_accum']).backward()
            for key, value in dict(total=loss, **parts).items():
                terms[key] = terms.get(key, 0.0) + float(value.detach()) / config['grad_accum']
        norm = float(torch.nn.utils.clip_grad_norm_(params.values(), config['gradient_clip'], error_if_nonfinite=True))
        opt.step()
        return dict(**terms, gradient_norm=norm)

    torch.cuda.reset_peak_memory_stats()
    durations = []
    preflight = []
    first_style = config['styles'][0]
    for i in range(3):
        torch.cuda.synchronize()
        t = time.monotonic()
        terms = update(first_style)
        torch.cuda.synchronize()
        durations.append(time.monotonic() - t)
        preflight.append(terms)
        for pname, param in params.items():
            if param.grad is None or not torch.isfinite(param.grad).all():
                raise ValueError('Missing/nonfinite distill v2 gradient:' + pname)
        if not any(p.grad.abs().sum() > 0 for n, p in params.items() if n.endswith('lora_b')):
            raise ValueError('No nonzero style LoRA-B gradient')
        print('DISTILL_V2_CUDA_PREFLIGHT', i + 1, flush=True)

    seconds = float(np.mean(durations[1:]))
    total_updates = len(config['styles']) * int(config['updates_per_style'])
    remaining = float(os.environ.get('UNREALITY_WALL_BUDGET_SECONDS', '10800')) - (time.monotonic() - started)
    estimated = seconds * total_updates + 700
    atomic_json(
        out / 'cuda_preflight.json',
        dict(
            status='passed',
            seconds_per_update=seconds,
            update_seconds=durations,
            initial_loss_terms=preflight,
            weighted_terms=[{k: v * config['weights'].get(k, 1.0) for k, v in row.items()} for row in preflight],
            peak_vram_bytes=torch.cuda.max_memory_allocated(),
            estimated_remaining_seconds=estimated,
            available_seconds=remaining,
            preflight_updates_excluded=3,
            all_losses_finite=True,
            nonzero_lora_b_gradient=True,
        ),
    )
    if estimated > remaining:
        atomic_json(
            out / 'summary.json',
            dict(status='stopped_at_throughput_gate', completed_training_updates=0, estimated_seconds=estimated, remaining_seconds=remaining),
        )
        return
    for n, p in model.mask_embed.named_parameters():
        if not torch.equal(p, frozen[n]):
            raise ValueError('Frozen mask changed')

    style.restore(zero)
    del opt
    seed()
    curves = {}
    states = {}
    progression = {}
    updates_per_style = int(config['updates_per_style'])
    warmup = int(config['warmup_updates'])

    @torch.no_grad()
    def validation(name):
        model.eval()
        model.prompt.copy_(difix_prompts[name])
        rows = []
        images = {}
        for s in range(2):
            for idx in (0, 23, 43, 63):
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    b = prepare_distill_v2(val, [(s, idx), (s, idx + 1)], codec, name, 0.0, 0.0, augment=False)
                    z, pred_ref_z, rgb = predict_both(model, codec, b)
                    _, parts = criterion(z, b['teacher_z'], rgb, b['teacher_rgb'], b['reality_rgb'], pred_ref_z=pred_ref_z, teacher_ref_z=b['teacher_ref_z'])
                rows.append({k: float(v) for k, v in parts.items()})
                if idx == 43:
                    images[s] = black(rgb)[0].cpu()
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}, images

    for name in config['styles']:
        style.restore(zero)
        style.set_scale(1.0)
        opt = optimizer()
        ema = {n: p.detach().clone() for n, p in params.items()}
        curve = []
        score, images = validation(name)
        progression[name] = {s: [img] for s, img in images.items()}
        curve.append(dict(step=0, **score))
        for step in range(1, updates_per_style + 1):
            if step <= warmup:
                rate = config['learning_rate'] * step / warmup
            else:
                rate = config['minimum_learning_rate'] + (config['learning_rate'] - config['minimum_learning_rate']) * 0.5 * (
                    1.0 + math.cos(math.pi * (step - warmup) / max(1, updates_per_style - warmup))
                )
            for group in opt.param_groups:
                group['lr'] = rate
            terms = update(name)
            with torch.no_grad():
                for n, p in params.items():
                    ema[n].lerp_(p, 1.0 - config['ema_decay'])
            atomic_json(out / 'progress.json', dict(stage='training_v2', style=name, completed_updates=step, total_updates=updates_per_style))
            if step == 1:
                print(f'DISTILL_V2_TRAINING_STARTED {name} optimizer_update=1', flush=True)
            if step == 1 or step % 20 == 0:
                curves.setdefault(name, []).append(
                    dict(
                        step=step,
                        learning_rate=rate,
                        seconds=time.monotonic() - started,
                        weighted_terms={k: v * config['weights'].get(k, 1.0) for k, v in terms.items()},
                        **terms,
                    )
                )
                atomic_json(out / 'training_curve.json', curves)
            if step in (100, 200, updates_per_style):
                raw = style.state()
                style.restore(ema)
                score, images = validation(name)
                curve.append(dict(step=step, **score))
                save_file(
                    style.state(),
                    str(out / f'{name}_distill_v2_lora.safetensors'),
                    metadata=dict(style=name, step=str(step), format='unrealityview-style-distill-v2', base_sha256=selection['adapter_sha256']),
                )
                for s, img in images.items():
                    progression[name][s].append(img)
                    sheet(
                        out / f'progression_{name}_{val.ids[s]}.png',
                        [progression[name][s]],
                        [name],
                        [str(x) for x in (0, 100, 200, updates_per_style)[: len(progression[name][s])]],
                    )
                atomic_json(out / f'validation_{name}.json', curve)
                style.restore(raw)
        states[name] = load_file(str(out / f'{name}_distill_v2_lora.safetensors'))
        del opt, ema
        gc.collect()
        torch.cuda.empty_cache()

    model.eval()
    model.unet.disable_gradient_checkpointing()
    torch.cuda.empty_cache()

    # Stage C: compiled benchmark, teacher vs student evaluation, media & fast-frontend orbits
    benchmark = dict(
        gpu=torch.cuda.get_device_name(0),
        teacher_4step=teacher_bench,
        variants={},
        merge_ms={},
        scope='Warmed merged one-pass encode/refine/decode with Conv+Linear LoRA fused, excludes reference prep, depth, IO and merge; gate PSNR>=40, L1<=0.01',
    )
    for name in ('reality', *config['styles']):
        model.prompt.copy_(difix_prompts[name])
        style.restore(states[config['styles'][0] if name == 'reality' else name])
        begin = time.perf_counter()
        with style.fused(0.0 if name == 'reality' else 1.0):
            torch.cuda.synchronize()
            benchmark['merge_ms'][name] = (time.perf_counter() - begin) * 1000.0
            benchmark['variants'][name if name == 'reality' else f'{name}_distill_v2'] = compile_benchmark(model, codec, val)
        atomic_json(out / 'latency_benchmark.json', benchmark)

    reality_preds = {s: torch.stack([val.data[s]['reality_u8'][i].float() / 255.0 for i in range(68)]) for s in range(2)}
    teacher_preds = {
        name: {s: torch.stack([val.data[s][f'teacher_{name}_u8'][i].float() / 255.0 for i in range(68)]) for s in range(2)}
        for name in config['styles']
    }
    student_preds = {}
    for name, state in states.items():
        style.restore(state)
        for alpha in (0.4, 0.7, 1.0):
            blended_prompt = ((1.0 - alpha) * difix_prompts['reality'].float() + alpha * difix_prompts[name].float()).to(model.prompt.dtype)
            model.prompt.copy_(blended_prompt)
            with style.fused(alpha):
                student_preds[name, alpha] = {s: torch.cat([render_student(model, codec, val, s, i).cpu() for i in range(68)]) for s in range(2)}
    model.prompt.copy_(difix_prompts['reality'])

    eval_rows = []
    for s, identity in enumerate(val.ids):
        blend_rows = []
        tvs_rows = []
        variants = {}
        r_seq = reality_preds[s]
        for name in config['styles']:
            t_seq = teacher_preds[name][s]
            blend_rows.append([r_seq[43]] + [student_preds[name, a][s][43] for a in (0.4, 0.7, 1.0)])
            s1 = student_preds[name, 1.0][s]
            tvs_rows.append([r_seq[43], t_seq[43], s1[43], ((s1[43] - t_seq[43]).abs() * 4.0).clamp(0, 1)])
            variants[f'{name}_teacher_4step'] = metrics(t_seq, r_seq, val.data[s], criterion)
            for alpha in (0.4, 0.7, 1.0):
                seq = student_preds[name, alpha][s]
                m = metrics(seq, r_seq, val.data[s], criterion)
                m.update(teacher_fidelity(seq, t_seq, criterion))
                variants[f'{name}_distill_v2_alpha_{alpha}'] = m
        sheet(out / f'blend_{identity}.png', blend_rows, list(config['styles']), ['Reality a=0', 'v2 a=.4', 'v2 a=.7', 'v2 a=1'])
        sheet(out / f'teacher_vs_student_{identity}.png', tvs_rows, list(config['styles']), ['Reality', '4-step CN teacher', '1-step v2 a=1', 'Abs diff vs teacher x4'])
        eval_rows.append(dict(scene=identity, variants=variants))

    baselines = {}
    for bname in ('controlnet', 'sd_turbo', 'painter_v1'):
        bpath = Path(f'inputs/baselines/{bname}_temporal.json')
        if bpath.exists():
            baselines[bname] = json.loads(bpath.read_text())
    atomic_json(
        out / 'evaluation.json',
        dict(
            scenes=eval_rows,
            baselines=baselines,
            scope='Distill v2 student-vs-4-step-teacher fidelity plus Reality-relative preservation/temporal diagnostics',
        ),
    )

    four_panel_media(
        out,
        'distill_v2_4panel',
        val,
        [reality_preds, student_preds['comic', 1.0], student_preds['ukiyoe', 1.0], teacher_preds['comic']],
        ['Reality', 'Comic v2 1-step', 'Ukiyo-e v2 1-step', 'Comic 4-step Teacher'],
    )

    depth_model, _ = load_depth()
    for name, state in states.items():
        model.prompt.copy_(difix_prompts[name])
        style.restore(state)
        with style.fused(1.0):
            for s, identity in enumerate(val.ids):
                front = FastOrbitFrontend(codec.vae, val.data[s], depth_model)
                frames = []

                def orbit(index, yaw):
                    raw, mask, observed, cam, _ = front.render(index, yaw)
                    with torch.autocast('cuda', dtype=torch.bfloat16):
                        ref = encode_camera_reference(codec, val.data[s], index, 0)
                        z, _ = codec.encode(raw)
                        z = model(z, ref, mask, observed)
                        rgb = black(decoded_rgb_for_loss(codec.decode(z)))
                    return car(rgb[0], val.data[s], index, 'reality', cam)[0]

                for i in range(68):
                    atomic_json(out / 'progress.json', dict(stage='distill_v2_orbit', style=name, scene=identity, frame=i + 12))
                    frames.append(orbit(i, 25))
                gif(frames, out / f'orbit_{identity}_{name}_distill_v2.gif')
                angles = [orbit(43, yaw) for yaw in (-25, -12, 0, 12, 25)]
                sheet(out / f'orbit_{identity}_{name}_distill_v2_angles.png', [angles], [f'{name} v2 a=1'], ['-25', '-12', '0', '12', '25'])
                del front

    atomic_json(
        out / 'summary.json',
        dict(
            status='completed',
            completed_training_updates=total_updates,
            styles=config['styles'],
            updates_per_style=updates_per_style,
            preflight_updates_excluded=3,
            train_scenes=len(train.ids),
            validation_frames=136,
            total_seconds=time.monotonic() - started,
            visual_review_required=True,
            semantic_truthfulness_guaranteed=False,
            teacher='Dual-view 4-step Depth+Canny ControlNet/LCM generated offline on Reality + front reference',
        ),
    )


if __name__ == '__main__':
    main()
