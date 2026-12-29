"""麻将里换对手后动作好坏还一不一致，改成与小游戏同一口径：全部合法动作、全部局面按取样概率加权，三家对手同为 L−3、L0、L+3 之一。其余同 harm_run.py。
python agree_run.py run LO HI 0,1 OUT --all-actions --walls 1 --pre 16 --k 64 --origin 880000000"""
import hashlib, inspect, os, sys
from pathlib import Path
SP = Path(os.getenv("SPB_DIR", Path.home() / "DannyMaque/training/sp_threshold_20261223")); sys.path.insert(0, str(SP))
import space
space.LINES = ("L0", "L-3", "L+3"); space.TABLES = {"A": 1, "Z": 0, "C": 2}; space.KEY = 0x41475231
if __name__ == "__main__":
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True); (out / f"agree_run_{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}.py").write_bytes(Path(__file__).read_bytes()); space.main()
