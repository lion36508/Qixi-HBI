"""QIXI-HBI v2: sparse cortical cognitive architecture."""
import sys
from pathlib import Path

_root = str(Path(__file__).resolve().parent.parent)
if _root not in sys.path:
    sys.path.append(_root)   # v1 lives in the sibling 'src' namespace

from .config import QixiV2Config, load_config

__version__ = "2.0.0"


def __getattr__(name):
    if name == "QixiV2":
        from .model.brain import QixiV2
        return QixiV2
    if name == "Agent":
        from .runtime.agent import Agent
        return Agent
    raise AttributeError(name)


__all__ = ["load_config", "QixiV2", "Agent", "QixiV2Config"]
