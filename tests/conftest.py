import torch


def pytest_sessionstart(session):
    torch.set_num_threads(2)


# These five integration checks patch the separately installed owner CLI.
# Hosted CI has no personal/global Vast installation; pure runtime tests still run.
import pytest
from pathlib import Path


@pytest.fixture
def installed_vast_runner_source():
    path=Path.home()/'vast-run/vast_run.py'
    if not path.is_file():
        pytest.skip('Optional installed-runner integration: ~/vast-run/vast_run.py is unavailable')
    return path.read_text()
