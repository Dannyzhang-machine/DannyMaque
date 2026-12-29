"""Shared paths, v4 observation masks, log readers, settlements, and statistics."""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RL = ROOT / "training/selfplay_v2_20261119"
if not (RL / "mjselfplay").is_dir():
    RL = ROOT / "training/selfplay"
VALUE_DIR = ROOT / "training/value"
GRP_DIR = ROOT / "training/grp"
for _p in (str(RL), str(VALUE_DIR), str(GRP_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from mjselfplay import load_libriichi  # noqa: E402

TILES = [f"{n}{s}" for s in "mps" for n in range(1, 10)] + list("ESWNPFC") + ["5mr", "5pr", "5sr"]
BASE = np.array([*range(34), 4, 13, 22], dtype=np.int64)

# Exact libriichi v4 (1012, 34) channel layout verified against obs_repr.rs.
OBS_CHANNELS = 1012
SELF_KAWA_SLICE = slice(35, 132)       # self ordered river + decay
OPP_KAWA_SLICE = slice(132, 717)       # 3 opponents ordered rivers + tedashi + riichi + decay
ALL_KAWA_SLICE = slice(35, 717)        # all ordered river history
KAWA_OVERVIEW_SLICE = slice(723, 751)  # 4 players x 7 rows unordered discard bag (genbutsu)
OPP_KAWA_OVERVIEW_START = 730          # 3 opponents x 7 rows
FUURO_OVERVIEW_SLICE = slice(751, 831)
ANKAN_OVERVIEW_SLICE = slice(831, 835)
TILES_SEEN_ROW = 835                   # exact physical conservation
LAST_TEDASHI_SLICE = slice(836, 845)   # 3 opponents x 3 rows
RIICHI_SUTEHAI_SLICE = slice(845, 854) # 3 opponents x 3 rows
RIICHI_DECLARED_SLICE = slice(854, 857)
RIICHI_ACCEPTED_SLICE = slice(857, 860)
KAN_SELECT_ROW = 870
SP_MAX_EV_ROW = 889
SP_REQ_START = 891                     # 68 rows (0..33 keep/advance, 34..67 shanten-down)
SP_WIN_ROW = 978                       # -34
SP_EV_ROW = 995                        # -17


def apply_obs_mask(obs, level: str):
    """Apply exact v4 channel ablation for L0 (conservation), L0_bag (unordered river), or L1/L2 (full).

    Works on both numpy arrays and torch tensors of shape [..., 1012, 34].
    Returns a masked copy without mutating the caller's input.
    """
    if level in ("L1", "L2") or level.startswith("L2"):
        return obs
    if hasattr(obs, "clone"):
        out = obs.clone()
    else:
        out = np.array(obs, copy=True)
    if level == "L0":
        out[..., ALL_KAWA_SLICE, :] = 0
        out[..., KAWA_OVERVIEW_SLICE, :] = 0
        out[..., LAST_TEDASHI_SLICE, :] = 0
        out[..., RIICHI_SUTEHAI_SLICE, :] = 0
    elif level == "L0_bag":
        out[..., ALL_KAWA_SLICE, :] = 0
        out[..., LAST_TEDASHI_SLICE, :] = 0
        out[..., RIICHI_SUTEHAI_SLICE, :] = 0
    else:
        raise ValueError(f"Unknown observation level: {level}")
    return out


def genbutsu_from_obs(obs: np.ndarray) -> np.ndarray:
    """Extract [..., 3, 34] boolean genbutsu indicator for opponents (rel seats 1, 2, 3)."""
    parts = [obs[..., OPP_KAWA_OVERVIEW_START + j * 7, :] > 0.5 for j in range(3)]
    return np.stack(parts, axis=-2)


def opp_riichi_from_obs(obs: np.ndarray) -> np.ndarray:
    """Extract [..., 3] boolean riichi-accepted indicator for opponents (rel seats 1, 2, 3)."""
    return obs[..., RIICHI_ACCEPTED_SLICE, 0] > 0.5


def opp_open_count_from_obs(obs: np.ndarray) -> np.ndarray:
    """Extract [..., 3] integer open-meld count for opponents (rel seats 1, 2, 3)."""
    counts = []
    # fuuro_overview: player 0 is [751..771), opp j+1 is [771 + j*20 .. 771 + (j+1)*20), 4 melds x 5 rows
    for j in range(3):
        base = 771 + j * 20
        melds = np.stack([(obs[..., base + m * 5 : base + m * 5 + 4, :] > 0.5).any(axis=(-2, -1)) for m in range(4)], axis=-1)
        counts.append(melds.sum(axis=-1))
    return np.stack(counts, axis=-1)


def stable(*parts) -> int:
    return int.from_bytes(hashlib.sha256(json.dumps(parts).encode()).digest()[:8], "big")


def split(block: str) -> str:
    n = stable(block) % 10
    return "train" if n < 7 else "valid" if n == 7 else "test"


def read(path: Path | str):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def save(path: Path | str, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")
    temp.replace(path)


def _decode_bytes(raw: bytes, name: str) -> list[dict]:
    if name.endswith(".zst"):
        import zstandard
        with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)) as reader:
            text = reader.read().decode("utf-8")
    elif name.endswith(".gz"):
        text = gzip.decompress(raw).decode("utf-8")
    else:
        text = raw.decode("utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def events(path: Path | str) -> list[dict]:
    path = Path(path)
    return _decode_bytes(path.read_bytes(), path.name)


def iter_tar_games(tar_path: Path | str, limit: int = 0):
    """Stream MJAI games from a .tar archive without extracting to disk.

    Yields (member_name, sha256_hex, events_list).
    """
    count = 0
    with tarfile.open(tar_path, "r") as tf:
        for member in tf:
            if not member.isfile():
                continue
            f = tf.extractfile(member)
            if f is None:
                continue
            raw = f.read()
            digest = hashlib.sha256(raw).hexdigest()
            try:
                log = _decode_bytes(raw, member.name)
            except Exception:
                continue
            if not log or log[0].get("type") != "start_game":
                continue
            yield member.name, digest, log
            count += 1
            if limit and count >= limit:
                break


def utilities(scores, rank) -> tuple[np.ndarray, np.ndarray]:
    """Return (symmetric_rank_utility, saint3_pt) arrays.

    - symmetric_rank_utility: (3, 1, -1, -3) / 3 for ranks 0..3.
    - saint3_pt: Majsoul Throne Saint-3 settlement [135, 65, -5, -255] + score_component(score),
      matching training/saint3/check_settlement.py.
    """
    rank = np.asarray(rank, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.int64)
    return (1.0 - 2.0 * rank / 3.0,
            np.array([135, 65, -5, -255], dtype=np.float64)[rank] - ((25000 - scores) // 1000))


def interval(values, *, n_boot: int = 1000, seed: int = 737) -> dict:
    """Mean, standard error, and 95% block-bootstrap confidence interval."""
    x = np.asarray(values, dtype=np.float64)
    if not len(x):
        raise ValueError("empty sample")
    mean = x.mean(axis=0)
    if len(x) == 1:
        return dict(mean=mean.tolist(), se=None, ci95=None, blocks=1)
    se = x.std(axis=0, ddof=1) / np.sqrt(len(x))
    rng = np.random.default_rng(seed)
    idx = rng.integers(len(x), size=(n_boot, len(x)))
    means = x[idx].mean(axis=1)
    ci = np.quantile(means, [0.025, 0.975], axis=0)
    return dict(mean=mean.tolist(), se=se.tolist(), ci95=ci.tolist(), blocks=len(x))
