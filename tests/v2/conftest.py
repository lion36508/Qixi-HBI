import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
torch.set_num_threads(2)

from qixi_v2.config import tiny_config


def pytest_configure(config):
    config.addinivalue_line("markers", "cuda: requires a CUDA device")


def pytest_collection_modifyitems(config, items):
    if not torch.cuda.is_available():
        skip = pytest.mark.skip(reason="needs CUDA")
        for it in items:
            if "cuda" in it.keywords:
                it.add_marker(skip)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


@pytest.fixture
def cfg():
    return tiny_config()


@pytest.fixture
def model(cfg):
    from qixi_v2.model.brain import QixiV2
    return QixiV2(cfg).eval()
