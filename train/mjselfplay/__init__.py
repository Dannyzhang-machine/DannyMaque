"""Self-play RL & paired-wall branch training (`train/mjselfplay`).

Core modules:
- engines / league / rollout: policy & Mortal inference wrappers, opponent pool, patched libriichi table rollouts
- labels / advantage / ppo / ppo_inputs: trajectory encoding, GRP labels, GAE & clipped PPO updates
- branch / branch_selection / branch_process / branch_service: 5%-threshold candidate selection & parallel branch rollouts
- table_pool / train_league / train_rl: single-line multi-rule training & 5-model merged rule-pool league training
- critic / human_replay / monitor / calibrate / evaluate / paired: online critic refresh & paired evaluation
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading
from pathlib import Path

TRAIN_DIR = Path(__file__).resolve().parents[1]
REPO = TRAIN_DIR.parent
UTILS = REPO / "utils"
LOCAL_LIBRIICHI = Path(__file__).resolve().parent  # scripts/build_libriichi.sh places libriichi here


def import_deps():
    """Import sibling backbone packages from `utils/{value,policy,grp}`."""
    for sub in ("value", "policy", "grp"):
        root = str(UTILS / sub)
        if root not in sys.path:
            sys.path.insert(0, root)
    import mjvalue  # noqa: PLC0415

    mjvalue.import_mjgrp()


_LOAD_LOCK = threading.RLock()


def load_libriichi():
    """Load the patched libriichi Python extension (`LIBRIICHI_PY_DIR` or `train/mjselfplay/`)."""
    with _LOAD_LOCK:
        return _load_libriichi()


def _load_libriichi():
    if "libriichi" in sys.modules:
        return sys.modules["libriichi"]
    candidates = []
    env_dir = os.environ.get("LIBRIICHI_PY_DIR")
    if env_dir:
        p = Path(env_dir)
        candidates.extend(sorted(p.glob("libriichi*.so")))
        candidates.extend(sorted(p.glob("libriichi*.pyd")))
    candidates.extend(sorted(LOCAL_LIBRIICHI.glob("libriichi*.so")))
    candidates.extend(sorted(LOCAL_LIBRIICHI.glob("libriichi*.pyd")))
    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("libriichi", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["libriichi"] = module
            spec.loader.exec_module(module)
            return module
    raise ImportError(
        "libriichi extension not found: run 'python scripts/setup_engine.py' from the repo root, "
        "then 'cd train && bash scripts/build_libriichi.sh'"
    )


def load_mortal_model_module():
    """Load the standalone Mortal network definitions from `utils/mortal_model.py`."""
    with _LOAD_LOCK:
        return _load_mortal_model_module()


def _load_mortal_model_module():
    if "mortal_model" in sys.modules:
        return sys.modules["mortal_model"]
    try:
        load_libriichi()
    except ImportError:
        pass
    mortal_path = UTILS / "mortal_model.py"
    spec = importlib.util.spec_from_file_location("mortal_model", mortal_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["mortal_model"] = module
    spec.loader.exec_module(module)
    return module
