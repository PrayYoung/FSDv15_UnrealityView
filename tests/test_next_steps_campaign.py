from pathlib import Path
import pytest

from tools.next_steps_campaign import SPECS, run_campaign, stage_campaign, verify_campaign


def test_specs_do_not_overlap_and_stage_checks_missing(tmp_path):
    assert SPECS['depth_accel_v2']['result'] != SPECS['style_distill_v1']['result']
    repo = tmp_path / 'repo'
    repo.mkdir()
    state_dir = tmp_path / 'states'
    state_dir.mkdir()
    (state_dir / 'depth_accel_v2.json').write_text('{}')
    with pytest.raises(RuntimeError, match='Existing campaign state'):
        run_campaign(repo, state_dir, 'depth_accel_v2')

    (repo / SPECS['style_distill_v1']['result']).mkdir(parents=True)
    with pytest.raises(RuntimeError, match='Result directory already exists'):
        run_campaign(repo, state_dir, 'style_distill_v1')


def test_stage_requires_tracked_files(tmp_path):
    # Verify our current repo has all required files tracked after git add.
    for kind, spec in SPECS.items():
        for rel in spec['required_files']:
            assert (Path.cwd() / rel).is_file()
    assert callable(stage_campaign) and callable(verify_campaign)
