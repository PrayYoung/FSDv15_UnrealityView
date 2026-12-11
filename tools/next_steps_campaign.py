"""Orchestrate depth_accel_v2, style_distill_v1, native_ingest_v1, and style_distill_v2 on Colab L4 with Vast RTX 3090 fallback."""
import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from safetensors.torch import load_file

from tools.chase_3dgs.flying_campaign import terminal_receipt
from tools.colab_brushwork_campaign import extract, sha
from tools.colab_difix_pilot import Parts, prepare
from tools.colab_reality_painter import check_gif
from tools.colab_recovery import download_archive, download_json
from tools.hybrid_p25_v2_report import verify_v1
from tools.remote_runner.artifact_sync import validate_return
from unrealityview.data.cache import atomic_json

EXCLUDED_VAST_HOSTS = (102063, 47374, 78246, 173122, 108684, 558902, 302421)

SPECS = {
    'depth_accel_v2': dict(
        result='docs/results/pandaset-depth-frontend-accel-v2',
        units=1.5,
        colab_max_seconds=2400,
        vast_cap_usd=0.35,
        vast_max_seconds=2100,
        split=('val',),
        required_files=(
            'scripts/benchmark_depth_frontend_v2.py',
            'src/unrealityview/demo/depth_benchmark.py',
            'src/unrealityview/explicit3d/project.py',
        ),
    ),
    'style_distill_v1': dict(
        result='docs/results/pandaset-style-distill-lora-512',
        units=4.5,
        colab_max_seconds=7200,
        vast_cap_usd=0.75,
        vast_max_seconds=6900,
        split=('train', 'val'),
        required_files=(
            'scripts/train_style_distill_lora.py',
            'src/unrealityview/pipeline2/distill_losses.py',
            'configs/style_distill_lora.json',
            'src/unrealityview/demo/controlnet.py',
        ),
    ),
    'native_ingest_v1': dict(
        result='docs/results/pandaset-native-camera-ingest-512',
        units=1.5,
        colab_max_seconds=2400,
        vast_cap_usd=0.35,
        vast_max_seconds=2100,
        split=('val',),
        required_files=(
            'scripts/benchmark_native_camera_ingest.py',
            'src/unrealityview/demo/native_ingest.py',
        ),
    ),
    'style_distill_v2': dict(
        result='docs/results/pandaset-style-distill-lora-v2-512',
        units=5.5,
        colab_max_seconds=7800,
        vast_cap_usd=0.85,
        vast_max_seconds=7200,
        split=('train', 'val'),
        required_files=(
            'scripts/train_style_distill_lora_v2.py',
            'configs/style_distill_lora_v2.json',
            'src/unrealityview/pipeline2/distill_losses.py',
            'src/unrealityview/pipeline2/painter_lora.py',
            'src/unrealityview/pipeline2/difix_refiner.py',
            'src/unrealityview/demo/controlnet.py',
        ),
    ),
    'reserved_test_8scenes': dict(
        result='docs/results/pandaset-reserved-test-8scenes-frozen',
        units=3.0,
        colab_max_seconds=3600,
        vast_cap_usd=0.45,
        vast_max_seconds=3300,
        split=(),
        required_files=(
            'docs/RESERVED_TEST_EVAL_PROTOCOL.md',
            'scripts/evaluate_reserved_test_8scenes.py',
            'src/unrealityview/demo/native_ingest.py',
        ),
    ),
}

FROZEN_STYLE_SHA256 = {
    'comic_lora.safetensors': 'cdf15e1d9435d845af4c6ad6ed64f58b9fd94999762f9675dd5e91fe5261c8c9',
    'ukiyoe_lora.safetensors': '41980acb3f661034371aed730efefca1847b800726a0c0e66f306319a527cf8e',
    'comic_prompt.safetensors': 'b14d99dbbebf08b5fac61466740d06447432c95741426a5239a97b1bae950c0d',
    'ukiyoe_prompt.safetensors': '0a43e1cf6cf98892eeb27bde48bfbaf8c3211be593823b0116a9fce91dc29418',
}


def stage_campaign(repo, kind, backend='colab'):
    repo = Path(repo).resolve()
    spec = SPECS[kind]
    prepared = prepare(repo, make_parts=False, backend=backend, allowed_splits=spec['split'])
    root = Path(prepared['stage'])
    for rel in spec['required_files']:
        if not (root / rel).is_file():
            raise RuntimeError(f'Missing tracked file in staged bundle (did you git add {rel}?): {rel}')

    prior = json.loads((repo / '.private/difix_sharp_state.json').read_text())
    adapter = Path(prior['result_dir']) / 'best_val_ema.safetensors'
    if sha(adapter) != '8430d14b59756f9fef987188d31e8b1f215b8f5bc2a04f798e373c843397c7d8':
        raise ValueError('Wrong frozen Reality adapter checksum')
    (root / 'inputs').mkdir(parents=True, exist_ok=True)
    os.link(adapter, root / 'inputs/model_adapter.safetensors')
    atomic_json(
        root / 'inputs/checkpoint_selection.json',
        dict(
            source_result_commit='77b3a6a',
            step=700,
            adapter_sha256=sha(adapter),
            adapter_bytes=adapter.stat().st_size,
            visual_review_basis='User-selected sharp EMA; earlier PSNR/VGG regression remains disclosed',
        ),
    )
    extra = ['inputs/model_adapter.safetensors', 'inputs/checkpoint_selection.json']

    if kind == 'reserved_test_8scenes':
        style_dir = repo / '.private/flying_style_adapters'
        for fname, expected_sha in FROZEN_STYLE_SHA256.items():
            src = style_dir / fname
            if not src.is_file() or sha(src) != expected_sha:
                raise ValueError(f'Frozen style artifact mismatch: {fname}')
            dst = root / 'inputs/styles' / fname
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dst)
            extra.append(str(dst.relative_to(root)))

    if kind in ('style_distill_v1', 'style_distill_v2'):
        baselines = {
            'controlnet': 'docs/results/pandaset-controlnet-unreality-512-retry1/temporal_metrics.json',
            'sd_turbo': 'docs/results/pandaset-unrealityview-demo-512-v3/temporal_metrics.json',
            'painter_v1': 'docs/results/pandaset-painter-lora-512/evaluation.json',
        }
        for name, relative in baselines.items():
            src = repo / relative
            if src.is_file():
                target = root / f'inputs/baselines/{name}_temporal.json'
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, target)
                extra.append(str(target.relative_to(root)))

    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text())
    for name in extra:
        p = root / name
        manifest['files'][name] = dict(bytes=p.stat().st_size, sha256=sha(p))
    atomic_json(root / 'SOURCE_MANIFEST.json', manifest)

    if backend == 'vast':
        return prepared

    directory = Path(tempfile.mkdtemp(prefix=f'uv-{kind}-upload-', dir='/private/tmp'))
    writer = Parts(directory)
    try:
        with tarfile.open(fileobj=writer, mode='w|') as archive:
            for name in sorted([*manifest['files'], 'SOURCE_MANIFEST.json']):
                archive.add(root / name, arcname=name, recursive=False)
    finally:
        writer.close()
    return dict(
        **prepared,
        parts_dir=str(directory),
        parts=[str(p) for p in writer.paths],
        upload_bytes=writer.total,
        archive_sha256=writer.digest.hexdigest(),
    )


def verify_campaign(root, kind):
    validate_return(root)
    s = json.loads((root / 'summary.json').read_text())
    if s['status'].startswith('stopped_at_'):
        return dict(complete=False, scientific_gate_stop=True, summary=s)
    if s['status'] != 'completed':
        return dict(complete=False, summary=s)
    if kind == 'depth_accel_v2':
        if s['training_updates'] != 0 or s['default_promoted']:
            raise ValueError('Depth campaign changed frozen scope')
        for scene in ('047', '074'):
            check_gif(root / f'fast_orbit_{scene}.gif', (512, 320))
        for name in ('camera_coverage.json', 'frontend_matrix.json', 'end_to_end_latency.json'):
            if not (root / name).exists():
                raise ValueError('Missing depth evidence: ' + name)
    elif kind == 'native_ingest_v1':
        if s['training_updates'] != 0 or s['default_promoted']:
            raise ValueError('Native ingest campaign changed frozen scope')
        for scene in ('047', '074'):
            check_gif(root / f'native_orbit_{scene}.gif', (512, 320))
            if not (root / f'proxy_vs_native_{scene}.png').exists():
                raise ValueError(f'Missing proxy vs native sheet: {scene}')
        for name in ('ingest_benchmark.json', 'teacher_quality.json'):
            if not (root / name).exists():
                raise ValueError('Missing native ingest evidence: ' + name)
    elif kind == 'style_distill_v2':
        if s['completed_training_updates'] != 800 or s['updates_per_style'] != 400:
            raise ValueError('Wrong distill v2 training scope')
        for name in ('comic', 'ukiyoe'):
            weights = load_file(str(root / f'{name}_distill_v2_lora.safetensors'))
            if not weights or any('lora_' not in key or not value.isfinite().all() for key, value in weights.items()):
                raise ValueError('Invalid distilled v2 style adapter: ' + name)
            prompt_w = load_file(str(root / f'{name}_prompt.safetensors'))
            if 'prompt' not in prompt_w or not prompt_w['prompt'].isfinite().all():
                raise ValueError('Invalid distilled v2 prompt tensor: ' + name)
        for scene in ('047', '074'):
            for suffix in ('', '_ego'):
                check_gif(root / f'unreality_{scene}_distill_v2_4panel{suffix}.gif', (1024, 640))
            for name in ('comic', 'ukiyoe'):
                check_gif(root / f'orbit_{scene}_{name}_distill_v2.gif', (512, 320))
    elif kind == 'reserved_test_8scenes':
        if s['training_updates'] != 0 or s['scenes_evaluated'] != 8 or s['unseen_frames_evaluated'] != 544:
            raise ValueError('Wrong reserved 8-scene evaluation scope')
        for name in ('evaluation_8scenes.json', 'latency_8scenes.json', 'selection_receipt.json', 'test_8scenes_overview_frame55.png', 'test_8scenes_orbits_5yaw.png'):
            if not (root / name).exists():
                raise ValueError('Missing reserved test evidence: ' + name)
        sel = json.loads((root / 'selection_receipt.json').read_text())
        for key in ('brightest_day', 'darkest_night'):
            sc = sel[key]['scene']
            check_gif(root / f'unreality_{sc}_test_4panel_ego.gif', (1024, 640))
            for mode in ('reality_v4', 'comic_v2', 'ukiyoe_v2'):
                check_gif(root / f'orbit_{sc}_{mode}_test.gif', (512, 320))
    else:
        if s['completed_training_updates'] != 800 or s['updates_per_style'] != 400:
            raise ValueError('Wrong distill training scope')
        for name in ('comic', 'ukiyoe'):
            weights = load_file(str(root / f'{name}_distill_lora.safetensors'))
            if not weights or any('lora_' not in key or not value.isfinite().all() for key, value in weights.items()):
                raise ValueError('Invalid distilled style adapter: ' + name)
        for scene in ('047', '074'):
            for suffix in ('', '_ego'):
                check_gif(root / f'unreality_{scene}_distill_4panel{suffix}.gif', (1024, 640))
            for name in ('comic', 'ukiyoe'):
                check_gif(root / f'orbit_{scene}_{name}_distill.gif', (512, 320))
    return dict(complete=True, visual_review_required=True)


def publish_campaign(repo, root, s):
    verify_v1(repo, s['baseline_files'])
    kind = s['kind']
    verification = verify_campaign(root, kind) if (root / 'summary.json').exists() else dict(complete=False, reason='No terminal summary')
    relative = SPECS[kind]['result']
    destination = repo / relative
    if destination.exists():
        raise ValueError('Refusing to overwrite existing result directory: ' + relative)
    destination.mkdir(parents=True)
    for p in root.iterdir():
        if p.is_file() and p.suffix in ('.json', '.png', '.gif'):
            shutil.copy2(p, destination / p.name)

    fields = (
        'backend',
        'source_commit',
        'classification',
        'gpu',
        'released_verified',
        'returned_bytes',
    )
    atomic_json(
        destination / 'execution.json',
        dict(**{k: s[k] for k in fields if k in s}, verification=verification),
    )

    titles = {
        'depth_accel_v2': 'Sync-free depth frontend v2 acceleration',
        'style_distill_v1': 'Paired ControlNet-distilled single-pass style LoRAs',
        'native_ingest_v1': 'Native 1920x1080 JPEG camera ingest vs 256x160 TAESD proxy',
        'style_distill_v2': 'Conv+Linear dual-view ControlNet-distilled single-pass style LoRAs v2',
        'reserved_test_8scenes': 'Strictly frozen 8-scene reserved test evaluation (544 unseen frames)',
    }
    title = titles[kind]
    hw_note = f"GPU **{s.get('gpu')}** ({s.get('backend')})."
    scope_note = (
        'Only validation scenes (`047`, `074`) were fetched ephemerally in RAM via HTTP Range (zero JPEGs persisted, zero reserved test scenes accessed) along with the compact val cache and sharp step-700 Reality adapter.'
        if kind == 'native_ingest_v1'
        else (
            'Evaluates all 8 reserved test scenes (`001, 005, 008, 020, 035, 051, 055, 065`, 544 unseen frames) strictly frozen with zero tuning via ephemeral native-JPEG RAM streaming; no offline 3DGS teacher is fitted on test scenes.'
            if kind == 'reserved_test_8scenes'
            else 'Only existing compact train/val caches (`047`/`074` or `10 train + 2 val`) and the sharp step-700 Reality adapter were used. No native PandaSet archives, reserved test scenes, or prior-result modifications.'
        )
    )
    lines = [
        f'# {title}',
        '',
        f"Execution **{s.get('classification')}**. Complete **{verification.get('complete', False)}**. Session release verified **{s.get('released_verified')}**. {hw_note}",
        '',
        scope_note,
        '',
        '## Evidence',
        '',
    ]
    for p in sorted(destination.glob('*.png')):
        lines += [f'![{p.stem}]({p.name})', '']
    for p in sorted(destination.glob('*.gif')):
        lines += [f'![{p.stem}]({p.name})', '']
    proto_file = 'RESERVED_TEST_EVAL_PROTOCOL.md' if kind == 'reserved_test_8scenes' else 'NEXT_CAMPAIGNS_PROTOCOL.md'
    lines += [f'[Frozen protocol](../../{proto_file})', '']
    (destination / 'README.md').write_text('\n'.join(lines))

    analysis = [
        f'# {title}: execution analysis',
        '',
        f'Verification: `{verification}`. Visual inspection is still required before promoting any default.',
        '',
    ]
    for name in (('summary.json',) if kind in ('depth_accel_v2', 'native_ingest_v1', 'reserved_test_8scenes') else ('cuda_preflight.json', 'summary.json')):
        p = root / name
        if p.exists():
            data = json.loads(p.read_text())
            if name == 'cuda_preflight.json':
                data = {
                    k: data.get(k)
                    for k in ('status', 'seconds_per_update', 'peak_vram_bytes', 'estimated_remaining_seconds', 'available_seconds', 'preflight_updates_excluded')
                }
            analysis += [f'## {name}', '', '```json', json.dumps(data, indent=2), '```', '']

    if (root / 'frontend_matrix.json').exists():
        fm = json.loads((root / 'frontend_matrix.json').read_text())
        analysis += [
            '## Frontend matrix',
            '',
            '| Variant | Status | Median ms | Min PSNR dB | Max L1 | Approved |',
            '| --- | --- | ---: | ---: | ---: | --- |',
        ]
        for r in fm.get('rows', []):
            med = f"{r['median_total_frontend_ms']:.2f}" if 'median_total_frontend_ms' in r else '—'
            psnr = f"{r['min_psnr_db']:.2f}" if 'min_psnr_db' in r else '—'
            l1 = f"{r['max_l1']:.4f}" if 'max_l1' in r else '—'
            analysis.append(f"| {r['name']} | {r['status']} | {med} | {psnr} | {l1} | {r.get('approved', False)} |")
        analysis.append('')

    if (root / 'end_to_end_latency.json').exists():
        e2e = json.loads((root / 'end_to_end_latency.json').read_text())
        analysis += [
            '## Synchronized pipeline',
            '',
            f"Candidate: `{e2e['candidate']}`. Fastest compiled: `{e2e.get('fastest_compiled')}`. Temporal gate passed: **{e2e['temporal_gate_passed']}**.",
            '',
            '| Scene | Path | Variant | Median ms | P95 ms | Loop FPS |',
            '| --- | --- | --- | ---: | ---: | ---: |',
        ]
        for sc in e2e['scenes']:
            for label, row in sc['variants'].items():
                analysis.append(
                    f"| {sc['scene']} | {label} | {row.get('variant_name', label)} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} | {row['fps']:.2f} |"
                )
        analysis += ['', e2e['scope'], '']

    if (root / 'latency_benchmark.json').exists():
        lb = json.loads((root / 'latency_benchmark.json').read_text())
        analysis += [
            '## Inference timing',
            '',
            '| Variant | Eager median ms | Compiled median ms | RGB gate |',
            '| --- | ---: | ---: | --- |',
        ]
        for name, row in lb.get('variants', {}).items():
            analysis.append(
                f"| {name} | {row['eager']['median_ms']:.2f} | {row.get('compiled', {}).get('median_ms', 'unavailable')} | {row.get('compiled', {}).get('passed', False)} |"
            )
        analysis.append('')

    if (root / 'evaluation.json').exists():
        ev = json.loads((root / 'evaluation.json').read_text())
        analysis += [
            '## Distillation & preservation diagnostics',
            '',
            '| Variant | PSNR vs teacher | L1 vs teacher | SSIM vs teacher | Content vs Reality | Lights/Reality L1 | Frame delta | Motion residual |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        names = ev['scenes'][0]['variants']
        for name in names:
            vals = []
            for key in (
                'psnr_vs_teacher_db',
                'l1_vs_teacher',
                'ssim_vs_teacher',
                'vgg_content_vs_reality',
                'signal_light_l1_vs_reality',
                'frame_delta_l1',
                'motion_residual_l1',
            ):
                present = [sc['variants'][name].get(key) for sc in ev['scenes'] if key in sc['variants'][name]]
                vals.append(f'{sum(present) / len(present):.4f}' if present else '—')
            analysis.append(f"| {name} | " + ' | '.join(vals) + ' |')
        analysis.append('')

    if (root / 'ingest_benchmark.json').exists() and (root / 'teacher_quality.json').exists():
        ib = json.loads((root / 'ingest_benchmark.json').read_text())
        tq = json.loads((root / 'teacher_quality.json').read_text())
        analysis += [
            '## Stage timings (ms)',
            '',
            '| Scene | Native JPEG decode+resize (CPU) | Proxy TAESD cam decode | Native front-ref encode | Proxy front-ref encode | Compiled refiner |',
            '| --- | ---: | ---: | ---: | ---: | ---: |',
        ]
        for sc in ib.get('scenes', []):
            st = sc['stages']
            analysis.append(
                f"| {sc['scene']} | {st['native_jpeg_decode_resize_cpu_ms']['median_ms']:.2f} | {st['proxy_taesd_cam_decode_ms']['median_ms']:.2f} | {st['native_front_ref_encode_ms']['median_ms']:.2f} | {st['proxy_front_ref_encode_ms']['median_ms']:.2f} | {st['compiled_refiner_ms']['median_ms']:.2f} |"
            )
        analysis += [
            '',
            '## Steady-state synchronized loop (60 frames + live front-ref encode)',
            '',
            '| Scene | Arm | Median ms | P95 ms | Loop FPS | Overlay ms |',
            '| --- | --- | ---: | ---: | ---: | ---: |',
        ]
        for sc in ib.get('scenes', []):
            for arm_name, row in sc['loops'].items():
                analysis.append(
                    f"| {sc['scene']} | {arm_name} | {row['median_ms']:.2f} | {row['p95_ms']:.2f} | {row['fps']:.2f} | {row['overlay_median_ms']:.2f} |"
                )
        analysis += [
            '',
            '## Teacher fidelity (Pose-B yaw=0, 68 frames/scene)',
            '',
            '| Scene | Arm | PSNR dB | VGG | Hole L1 |',
            '| --- | --- | ---: | ---: | ---: |',
        ]
        for sc in tq.get('scenes', []):
            for arm_name, row in sc['variants'].items():
                analysis.append(
                    f"| {sc['scene']} | {arm_name} | {row['psnr_db']:.2f} | {row['vgg']:.4f} | {row['hole_l1']:.4f} |"
                )
        analysis.append('')

    if (root / 'evaluation_8scenes.json').exists() and (root / 'latency_8scenes.json').exists():
        ev8 = json.loads((root / 'evaluation_8scenes.json').read_text())
        lat8 = json.loads((root / 'latency_8scenes.json').read_text())
        sel = json.loads((root / 'selection_receipt.json').read_text())
        analysis += [
            '## Reserved 8-scene out-of-sample evaluation (544 unseen frames, zero 3DGS teacher)',
            '',
            f"Programmatic highlight selection (`mean_front_camera_luminance`): brightest day `{sel['brightest_day']['scene']}` ({sel['brightest_day']['mean_luma']:.4f}), darkest night `{sel['darkest_night']['scene']}` ({sel['darkest_night']['mean_luma']:.4f}).",
            '',
            '| Scene | Luma | ObsRatio | HoleRatio | ConnFrac | Obs PSNR | Obs L1 | R-392 Delta | R-336 Delta | Comic VGG / Delta | Ukiyo-e VGG / Delta |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |',
        ]
        for sc in ev8.get('scenes', []):
            g = sc['geometry_coverage']
            ob = sc['observed_real_pixel_fidelity']
            tm = sc['temporal']
            st = sc['style_vs_reality']
            analysis.append(
                f"| {sc['scene']} | {g['mean_front_camera_luminance']:.3f} | {g['rough_observed_ratio']:.3f} | {g['hole_ratio']:.3f} | {g['scale_align_connected_frac']:.3f} | "
                f"{ob['psnr_db']:.2f} | {ob['l1']:.4f} | {tm['reality_392_eager']['frame_delta_l1']:.4f} | {tm['reality_336_compiled']['frame_delta_l1']:.4f} | "
                f"{st['comic_v2_a1']['vgg_content_vs_reality']:.3f} / {tm['comic_v2_a1']['frame_delta_l1']:.4f} | "
                f"{st['ukiyoe_v2_a1']['vgg_content_vs_reality']:.3f} / {tm['ukiyoe_v2_a1']['frame_delta_l1']:.4f} |"
            )
        m = ev8['macro_average']
        analysis += [
            f"| **Macro avg (8)** | **{m['geometry_coverage']['mean_front_camera_luminance']:.3f}** | **{m['geometry_coverage']['rough_observed_ratio']:.3f}** | **{m['geometry_coverage']['hole_ratio']:.3f}** | **{m['geometry_coverage']['scale_align_connected_frac']:.3f}** | "
            f"**{m['observed_real_pixel_fidelity']['psnr_db']:.2f}** | **{m['observed_real_pixel_fidelity']['l1']:.4f}** | **{m['temporal']['reality_392_eager']['frame_delta_l1']:.4f}** | **{m['temporal']['reality_336_compiled']['frame_delta_l1']:.4f}** | "
            f"**{m['style_vs_reality']['comic_v2_a1']['vgg_content_vs_reality']:.3f} / {m['temporal']['comic_v2_a1']['frame_delta_l1']:.4f}** | "
            f"**{m['style_vs_reality']['ukiyoe_v2_a1']['vgg_content_vs_reality']:.3f} / {m['temporal']['ukiyoe_v2_a1']['frame_delta_l1']:.4f}** |",
            '',
            '## Reserved 8-scene native-JPEG synchronized latency (60 steady-state frames)',
            '',
            '| Scene | R-392 Eager ms (FPS) | R-336 Compiled ms (FPS) | JPEG decode ms | Depth ms | Scale align ms | Splat ms | Front ref ms | Refiner ms | Overlay ms |',
            '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |',
        ]
        for sc in lat8.get('scenes', []):
            b = sc['reality_336_compiled_breakdown_ms']
            r1 = sc['reality_392_eager']
            r2 = sc['reality_336_compiled']
            analysis.append(
                f"| {sc['scene']} | {r1['median_ms']:.1f} ({r1['fps']:.2f}) | {r2['median_ms']:.1f} ({r2['fps']:.2f}) | "
                f"{b['jpeg_decode_cpu_ms']:.1f} | {b['depth_ms']:.1f} | {b['scale_align_ms']:.1f} | {b['splat_ms']:.1f} | {b['front_ref_ms']:.1f} | {b['refiner_ms']:.1f} | {b['overlay_ms']:.1f} |"
            )
        lm = lat8['macro_average']
        lb = lm['reality_336_compiled_breakdown_ms']
        analysis += [
            f"| **Macro avg (8)** | **{lm['reality_392_eager']['median_ms']:.1f} ({lm['reality_392_eager']['fps']:.2f})** | **{lm['reality_336_compiled']['median_ms']:.1f} ({lm['reality_336_compiled']['fps']:.2f})** | "
            f"**{lb['jpeg_decode_cpu_ms']:.1f}** | **{lb['depth_ms']:.1f}** | **{lb['scale_align_ms']:.1f}** | **{lb['splat_ms']:.1f}** | **{lb['front_ref_ms']:.1f}** | **{lb['refiner_ms']:.1f}** | **{lb['overlay_ms']:.1f}** |",
            '',
        ]

    (destination / 'ANALYSIS.md').write_text('\n'.join(analysis))
    verify_v1(repo, s['baseline_files'])
    return verification


def _run_colab(repo, state_dir, kind, baseline_files):
    spec = SPECS[kind]
    path = state_dir / f'{kind}_colab.json'
    session = f'uv-{kind}-' + datetime.now(timezone.utc).strftime('%m%d-%H%M%S')
    ret_dir = repo / '.private/next_campaigns_returns' / session
    ret_dir.mkdir(parents=True, exist_ok=True)
    guard = (
        subprocess.Popen(['caffeinate', '-i', '-w', str(os.getpid())], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        if sys.platform == 'darwin' and shutil.which('caffeinate')
        else None
    )
    s = dict(
        state='preparing',
        backend='colab',
        gpu='L4',
        unit_ceiling=spec['units'],
        kind=kind,
        session=session,
        controller_pid=os.getpid(),
        created_at=datetime.now(timezone.utc).isoformat(),
        baseline_files=baseline_files,
    )
    save = lambda: atomic_json(path, dict(s, last_updated_at=datetime.now(timezone.utc).isoformat()))
    save()
    log = path.with_suffix('.log').open('a', buffering=1)
    bundle = None
    root = None
    process = None

    def cli(args, timeout=180):
        r = subprocess.run(['colab', *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=timeout)
        log.write(r.stdout)
        log.flush()
        return r

    try:
        bundle = stage_campaign(repo, kind, backend='colab')
        s['package'] = bundle
        s['source_commit'] = bundle['source_commit']
        save()
        s['usage_before'] = cli(['usage']).stdout
        start = time.monotonic()
        s['state'] = 'allocating'
        save()
        created = cli(['new', '-s', session, '--gpu', 'L4'], timeout=300)
        if created.returncode:
            raise RuntimeError('L4 allocation failed:' + created.stdout[-1500:])
        usage = cli(['usage'])
        s['usage_allocated'] = usage.stdout
        match = re.search(r'Usage rate:\s*([0-9.]+)/hr', usage.stdout)
        if not match or float(match[1]) <= 0:
            raise RuntimeError('Cannot establish compute-unit lease')
        rate = float(match[1])
        s['unit_rate_per_hour'] = rate
        lease = min(spec['colab_max_seconds'], 0.9 * spec['units'] / rate * 3600.0)
        probe = cli(
            ['exec', '-s', session, '-f', str(repo / 'scripts/colab_reality_painter_resource.py'), '--timeout', '120', '--env', f'UV_EARLY_LEASE_SECONDS={lease + 120}'],
            timeout=180,
        )
        if probe.returncode:
            raise RuntimeError('L4 resource/early-lease preflight failed:' + probe.stdout[-1000:])
        resource = next((json.loads(line.split(' ', 1)[1]) for line in probe.stdout.splitlines() if line.startswith('COLAB_RESOURCE_JSON ')), None)
        if not resource:
            raise RuntimeError('Missing actual GPU resource receipt')
        s['resource_preflight'] = resource
        s['state'] = 'uploading'
        save()
        print('COLAB_ALLOCATED', session, 'L4', rate, 'CU/hr; ceiling', spec['units'], flush=True)
        for index, name in enumerate(bundle['parts']):
            result = cli(['upload', '-s', session, name, f'/content/uv-input-{index:03d}'], timeout=240)
            if result.returncode:
                raise RuntimeError('Compact upload failed:' + result.stdout[-800:])
            Path(name).unlink()
        remaining = lease - (time.monotonic() - start)
        if remaining < 600:
            raise TimeoutError('Lease consumed before workload startup')
        s.update(state='running_remote', wall_budget_seconds=remaining)
        save()
        print('COLAB_UPLOADED', bundle['upload_bytes'], 'bytes; starting', kind, flush=True)
        argv = [
            'colab',
            'exec',
            '-s',
            session,
            '-f',
            str(repo / 'scripts/colab_reality_painter_remote.py'),
            '--timeout',
            '0',
            '--env',
            f"UV_UPLOAD_PARTS={len(bundle['parts'])}",
            '--env',
            f"UV_UPLOAD_SHA256={bundle['archive_sha256']}",
            '--env',
            f'UV_MAX_SECONDS={remaining}',
            '--env',
            'UV_GPU=L4',
            '--env',
            f'UV_UNIT_RATE={rate}',
            '--env',
            f'UV_SCIENCE_KIND={kind}',
            '--env',
            f"UV_UNIT_CEILING={spec['units']}",
        ]
        with path.with_suffix('.exec.log').open('a', buffering=1) as execution_log:
            process = subprocess.Popen(argv, stdout=execution_log, stderr=subprocess.STDOUT, text=True)
            s['exec_cli_pid'] = process.pid
            save()
            began = time.monotonic()
            last_contact = began
            last_progress = None
            while time.monotonic() - began < remaining + 120:
                worker = download_json(cli, session, '/content/uv-reality-painter-state.json', ret_dir / 'worker_state.json')
                if worker:
                    last_contact = time.monotonic()
                    s['worker_status'] = worker
                    if worker.get('state') == 'archive_ready':
                        s['return_archive'] = worker['archive']
                        s['classification'] = 'SUCCESS' if worker['exit_code'] == 0 else 'WORKLOAD_FAILED'
                        save()
                        break
                    if worker.get('state') == 'failed':
                        s.update(classification='WORKLOAD_FAILED', error=worker.get('reason'))
                        save()
                        break
                    progress = worker.get('progress', {})
                    key = (worker.get('stage'), progress.get('style'), progress.get('completed_updates', 0) // 100)
                    if key != last_progress:
                        print('COLAB_PROGRESS', json.dumps(worker), flush=True)
                        last_progress = key
                if time.monotonic() - last_contact > 600:
                    raise RuntimeError('Worker HTTP status unavailable for ten minutes')
                save()
                time.sleep(60)
            else:
                raise TimeoutError('Campaign lease reached')
    except Exception as error:
        s.update(state='failed', error=f'{type(error).__name__}: {error}', classification=s.get('classification', 'INFRASTRUCTURE_FAILED'))
        save()
        print('COLAB_CAMPAIGN_ERROR', s['error'], flush=True)
    finally:
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=10)
        if s.get('return_archive'):
            try:
                archive = ret_dir / 'critical_return.tar.gz'
                download_archive(cli, session, s['return_archive'], archive)
                root = extract(archive, ret_dir)
                s['returned_bytes'] = archive.stat().st_size
                s['result_dir'] = str(root)
                archive.unlink()
                save()
            except Exception as error:
                s['artifact_error'] = str(error)
                save()
        s['released_verified'] = False
        for _ in range(3):
            try:
                stopped = cli(['stop', '-s', session], timeout=90)
                s['release_exit_code'] = stopped.returncode
                s['release_message'] = stopped.stdout[-1000:]
                if stopped.returncode == 0:
                    sessions = cli(['sessions'], timeout=60)
                    s['released_verified'] = sessions.returncode == 0 and session not in sessions.stdout
            except Exception as error:
                s['release_error'] = str(error)
            save()
            if s['released_verified']:
                break
        try:
            s['usage_after'] = cli(['usage'], timeout=60).stdout
        except Exception as error:
            s['usage_after_error'] = str(error)
        if bundle:
            shutil.rmtree(bundle['stage'], ignore_errors=True)
            shutil.rmtree(bundle['parts_dir'], ignore_errors=True)
        if guard is not None and guard.poll() is None:
            guard.terminate()
            guard.wait(timeout=10)
        log.close()
        save()
    return s, Path(root) if root is not None else None


def _run_vast(repo, state_dir, kind, baseline_files):
    spec = SPECS[kind]
    cap = spec['vast_cap_usd']
    seconds = spec['vast_max_seconds']
    state_path = state_dir / f'{kind}_vast.json'
    bundle = stage_campaign(repo, kind, backend='vast')
    stage = Path(bundle['stage'])
    output = 'outputs/science_return'
    job = 'scripts/vast_science_job.sh'
    (stage / job).write_text(
        '#!/usr/bin/env bash\nset -euo pipefail\n'
        'export PYTHONPATH="$PWD/src:$PWD" HF_HOME="$PWD/.cache/huggingface"\n'
        'export HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4\n'
        f'export UNREALITY_WALL_BUDGET_SECONDS={seconds}\n'
        f'mkdir -p {output}\n'
        f'cp SOURCE_MANIFEST.json {output}/source_manifest.json\n'
        f'''trap '.venv/bin/python scripts/seal_return.py {output}' EXIT\n'''
        f'timeout --kill-after=15s {seconds}s bash scripts/science_stage.sh {kind}\n'
    )
    state = dict(
        kind=kind,
        backend='vast',
        destination=spec['result'],
        gpu='RTX 3090',
        max_cost_usd=cap,
        baseline_files=baseline_files,
        source_commit=bundle['source_commit'],
        state='submitting',
    )
    atomic_json(state_path, state)
    args = [
        'vast-run',
        'run',
        '--project-root',
        str(stage),
        '--gpu-model',
        'RTX 3090',
        '--min-reliability',
        '.99',
        '--min-cuda-version',
        '12.4',
        '--preferred-price',
        '.20',
        '--max-price',
        '.30',
        '--disk-gb',
        '50',
        '--max-infra-retries',
        '1',
        '--max-cost-usd',
        str(cap),
        '--remote-setup-command-file',
        'scripts/demo_setup.sh',
        '--command-file',
        job,
        '--sync-path',
        output,
        '--discard-snapshot-after-upload',
    ]
    for host in EXCLUDED_VAST_HOSTS:
        args += ['--exclude-host-id', str(host)]
    root = None
    try:
        with (state_dir / f'{kind}_vast.log').open('a', buffering=1) as log:
            with subprocess.Popen(args, cwd=stage, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
                for line in process.stdout:
                    log.write(line)
                    if line.startswith(('PHASE ', 'FINAL_RESULT ', 'Selected offer:')):
                        print(line.rstrip(), flush=True)
                    match = re.search(r'run_id=(vast-[\w-]+)', line)
                    if match and 'run_id' not in state:
                        state.update(run_id=match[1], state='submitted')
                        atomic_json(state_path, state)
            if 'run_id' not in state:
                raise RuntimeError('The Vast runner did not return a job ID')
            metadata_path, metadata, cost = terminal_receipt('vast-run', state['run_id'], log)
        active = subprocess.run(['vast-run', 'list-active'], capture_output=True, text=True, timeout=60)
        state.update(
            classification=metadata['final_classification'],
            approx_cost_usd=cost,
            released_verified=(active.returncode == 0 and state['run_id'] not in active.stdout),
            metadata_path=str(metadata_path),
        )
        candidate_root = Path(metadata['outputs_dir']) / output
        if (candidate_root / 'artifact_manifest.json').is_file():
            validate_return(candidate_root)
            root = candidate_root
            state.update(
                result_dir=str(root),
                returned_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
            )
        return state, root
    finally:
        atomic_json(state_path, state)
        if state.get('released_verified'):
            shutil.rmtree(stage, ignore_errors=True)


def run_campaign(repo, state_dir, kind):
    repo = Path(repo).resolve()
    state_dir = Path(state_dir).resolve()
    state_dir.mkdir(parents=True, exist_ok=True)
    spec = SPECS[kind]
    if (repo / spec['result']).exists():
        raise RuntimeError(f"Result directory already exists: {spec['result']}")
    overall_path = state_dir / f'{kind}.json'
    with overall_path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if overall_path.exists():
            raise RuntimeError(f'Existing campaign state already exists: {overall_path}')
        baseline_files = {str(p.relative_to(repo)): sha(p) for p in (repo / 'docs/results').rglob('*') if p.is_file()}
        for cfg in ('configs/painter_lora.json', 'configs/painter_lora_v2.json'):
            baseline_files[cfg] = sha(repo / cfg)

        colab_state, root = _run_colab(repo, state_dir, kind, baseline_files)
        active_state = colab_state
        if root is None:
            launch_err = colab_state.get('error', '')
            pre_workload_fail = (
                colab_state.get('classification') == 'INFRASTRUCTURE_FAILED'
                and colab_state.get('released_verified')
                and not colab_state.get('exec_cli_pid')
                and ('L4 allocation failed' in launch_err or 'preflight failed' in launch_err)
            )
            if not pre_workload_fail:
                atomic_json(overall_path, dict(state='needs_review', colab=colab_state))
                raise RuntimeError(f'Colab failed post-startup or release unverified: {launch_err}')
            print('FALLBACK_TO_VAST', kind, 'reason:', launch_err, flush=True)
            vast_state, root = _run_vast(repo, state_dir, kind, baseline_files)
            active_state = vast_state
            active_state['colab_fallback_reason'] = launch_err

        if root is not None and active_state.get('released_verified'):
            verification = verify_campaign(root, kind) if (root / 'summary.json').exists() else dict(complete=False, reason='No terminal summary')
            if verification.get('complete') or verification.get('scientific_gate_stop'):
                publish_campaign(repo, root, active_state)
                final_state = 'complete'
                atomic_json(overall_path, dict(state=final_state, verification=verification, runner=active_state))
                return overall_path
            atomic_json(overall_path, dict(state='needs_review', verification=verification, runner=active_state))
            raise RuntimeError(f'Campaign {kind} failed verification: {verification}')
        atomic_json(overall_path, dict(state='needs_review', runner=active_state))
        raise RuntimeError(f'Campaign {kind} did not produce a verified return')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--kind', choices=tuple(SPECS), required=True)
    p.add_argument('--state-dir', type=Path, default=Path('.private/next_campaigns_20261210'))
    a = p.parse_args()
    out = run_campaign(Path.cwd(), a.state_dir, a.kind)
    print('CAMPAIGN_COMPLETE', out, flush=True)


if __name__ == '__main__':
    main()
