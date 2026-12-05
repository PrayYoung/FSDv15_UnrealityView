import json
import pytest
from tools.diagnostic_pilots import stage, run, verify, SPECS
from scripts.seal_return import seal


def test_existing_trial_and_result_are_never_replaced(tmp_path):
    state=tmp_path/'trial.json';state.write_text('{}')
    with pytest.raises(ValueError,match='Never replace'):stage(tmp_path,'geometry',state)
    state.unlink();(tmp_path/SPECS['geometry']['result']).mkdir(parents=True)
    with pytest.raises(ValueError,match='Never replace'):stage(tmp_path,'geometry',state)


def test_no_second_paid_attempt_or_mutated_budget(tmp_path):
    state=tmp_path/'trial.json'
    state.write_text(json.dumps(dict(state='submitted',run_id='vast-already-paid')))
    with pytest.raises(ValueError,match='already consumed'):run(state)
    state.write_text(json.dumps(dict(state='ready',kind='geometry',**{**SPECS['geometry'],'cap':1.})))
    with pytest.raises(ValueError,match='authorized cap changed'):run(state)


def test_workload_failure_can_preserve_sealed_partial_evidence(tmp_path):
    (tmp_path/'progress.json').write_text('{"stage":"failed_setup"}')
    seal(tmp_path)
    assert verify(tmp_path,'geometry','WORKLOAD_FAILED')['complete'] is False
    (tmp_path/'progress.json').write_text('corrupted')
    with pytest.raises(Exception):verify(tmp_path,'geometry','WORKLOAD_FAILED')
