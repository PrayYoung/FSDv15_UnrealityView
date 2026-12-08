"""Run the frozen brushwork experiments through the canonical Vast runner."""
import argparse
import fcntl
import json
import re
import shutil
import subprocess
from pathlib import Path

from tools.chase_3dgs.flying_campaign import terminal_receipt
from tools.colab_brushwork_campaign import package, publish, result_path, sha
from tools.remote_runner.artifact_sync import validate_return
from unrealityview.data.cache import atomic_json


RENTALS = {'painter_v2': (.75, 6900), 'depth_accel': (.30, 1800)}


def run(repo, directory, kind, *, retry=False):
    cap, seconds = RENTALS[kind]
    state_path = directory / f'{kind}.json'
    destination = result_path(kind, retry, backend='vast')
    if state_path.exists() or (repo / destination).exists():
        raise RuntimeError(f'An existing {kind} attempt or report needs review')
    baseline = {str(p.relative_to(repo)): sha(p) for p in (repo / 'docs/results').rglob('*') if p.is_file()}
    baseline['configs/painter_lora.json'] = sha(repo / 'configs/painter_lora.json')
    bundle = package(repo, kind, backend='vast')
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
    state = dict(kind=kind, backend='vast', retry=retry, destination=destination,
                 gpu='RTX 3090', max_cost_usd=cap,
                 baseline_files=baseline, source_commit=bundle['source_commit'], state='submitting')
    atomic_json(state_path, state)
    args = ['vast-run', 'run', '--project-root', str(stage), '--gpu-model', 'RTX 3090',
            '--min-reliability', '.99', '--min-cuda-version', '12.4', '--preferred-price', '.20',
            '--max-price', '.30', '--disk-gb', '50', '--max-infra-retries', '0',
            '--max-cost-usd', str(cap), '--remote-setup-command-file', 'scripts/demo_setup.sh',
            '--command-file', job, '--sync-path', output, '--discard-snapshot-after-upload']
    try:
        with (directory / f'{kind}.log').open('a', buffering=1) as log:
            with subprocess.Popen(args, cwd=stage, stdout=subprocess.PIPE,
                                  stderr=subprocess.STDOUT, text=True) as process:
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
        state.update(classification=metadata['final_classification'], approx_cost_usd=cost,
                     released_verified=True, metadata_path=str(metadata_path))
        root = Path(metadata['outputs_dir']) / output
        state['state'] = 'needs_review'
        if (root / 'artifact_manifest.json').is_file():
            validate_return(root)
            state.update(result_dir=str(root), returned_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
            atomic_json(state_path, state)
            state['verification'] = publish(repo, root, state)
            if state['verification'].get('complete') or state['verification'].get('scientific_gate_stop'):
                state['state'] = 'complete'
        return state['released_verified']
    except Exception as error:
        state.update(state='needs_review', error=str(error))
        raise
    finally:
        atomic_json(state_path, state)
        if state.get('released_verified'):
            shutil.rmtree(stage)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--colab-state', type=Path, required=True)
    parser.add_argument('--depth-colab-state', type=Path)
    parser.add_argument('--state-dir', type=Path, required=True)
    parser.add_argument('--retry', action='store_true')
    args = parser.parse_args()
    if args.retry:
        if args.depth_colab_state is None:
            parser.error('--retry requires --depth-colab-state')
        depth_colab = json.loads(args.depth_colab_state.read_text())
        if (depth_colab.get('kind') != 'depth_accel' or not depth_colab.get('released_verified')
                or depth_colab.get('classification') != 'INFRASTRUCTURE_FAILED'):
            raise RuntimeError('Depth retry requires verified Colab release and infrastructure failure')
    colab = json.loads(args.colab_state.read_text())
    launch_error = colab.get('error', '')
    allocation_failed = 'L4 allocation failed' in launch_error
    preflight_failed = ('colab_reality_painter_resource.py' in launch_error
                        or 'L4 resource/early-lease preflight failed' in launch_error)
    if (colab.get('classification') != 'INFRASTRUCTURE_FAILED'
            or not colab.get('released_verified')
            or colab.get('exec_cli_pid')
            or not (allocation_failed or preflight_failed)):
        raise RuntimeError('Vast fallback requires a confirmed Colab startup failure and cleanup')
    before, after = (re.search(r'Current balance:\s*([0-9.]+)', colab.get(key, ''))
                     for key in ('usage_before', 'usage_after'))
    if not before or not after or (allocation_failed and before[1] != after[1]):
        raise RuntimeError('The Colab startup attempt has no verified usage receipt')
    args.state_dir.mkdir(parents=True, exist_ok=True)
    with (args.state_dir / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        kinds = ('depth_accel', 'painter_v2') if args.retry else tuple(RENTALS)
        for kind in kinds:
            if not run(Path.cwd(), args.state_dir.resolve(), kind, retry=args.retry):
                break


if __name__ == '__main__':
    main()
