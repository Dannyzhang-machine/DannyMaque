from pathlib import Path
import json
import os
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent))
OUT = HERE / "results"
HIST = ROOT / "explanation/runs/paper_3090"
AI = ROOT / "explanation/runs/paper_4080"
FIX = ROOT / "explanation/runs/fix_4080"
RAW = ROOT / "training/data/pretrain_data/raw"
HUMAN_MODELS = HIST / "human_models"
AI_MODEL = FIX / "ai_models/L1.pt"
HUMANS = [f"H{i:02d}" for i in range(1, 7)]
SPECS = {
    "it240": "policy:" + str(ROOT / "models/policy/rl_it240_20261124.pt"),
    "saint3": "policy:" + str(ROOT / "models/policy/saint3_it200_20261124.pt"),
    "rl_v1": "policy:" + str(ROOT / "models/policy/rl_v1_20261019.pt"),
    "pi0": "policy:" + str(ROOT / "models/policy/pi0_bc_20261016.pt"),
    "S42": "mortal:" + str(ROOT / "models/baselines/mortal_s42/s42-inference.pth"),
    **{c: "policy:" + str(HIST / "clones" / (c + ".pt")) for c in ["Clone_Furo", "Clone_Menzen"]},
    "L1": "reader:" + str(FIX / "calib/reader_rank.json"),
    "sp_open": "reader:" + str(FIX / "calib/reader_sp_open.json"),
    "random": "random",
}
TABLES = ["it240", "S42", "pi0", "Clone_Furo", "Clone_Menzen", "sp_open"]
SEED = 2026112900
KEY = 0x56323131
BOOT = 10_000


def read(path):
    return json.loads(Path(path).read_text(encoding="utf8"))


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path_tmp = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf8", dir=path.parent,
                                         delete=False, suffix=".tmp") as stream:
            path_tmp = Path(stream.name)
            json.dump(data, stream, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
        os.replace(path_tmp, path)
    finally:
        if path_tmp is not None:
            path_tmp.unlink(missing_ok=True)


def archive(year):
    return RAW / f"tenhou-houou-{year}.tar"
