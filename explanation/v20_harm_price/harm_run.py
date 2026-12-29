"""麻将里专门害一家的价格，加牌山重测。一席 L0，三家也是 L0。取样的每个局面把全部合法动作各接 512 副共用牌山，打到本局结束，四家名次都存。
续打、推理、取样都用 sp_threshold_20261223/space.py（--all-actions），这里只换对手表。
python harm_run.py run LO HI 0,1 OUT --all-actions --walls 1 --pre 16 --k 512 --origin 860000000"""
import hashlib, inspect, os, sys
from pathlib import Path
SP = Path(os.getenv("SPB_DIR", Path.home() / "DannyMaque/training/sp_threshold_20261223")); sys.path.insert(0, str(SP))
import space
FOCAL, OPP = os.getenv("SPB_FOCAL", "L0"), os.getenv("SPB_OPP", "L0"); space.LINES = tuple(dict.fromkeys((FOCAL, OPP))); space.TABLES = {"Z": space.LINES.index(OPP)}; space.KEY = 0x48524D31
_worker, _src = space.worker, inspect.getsource(space.save_block); assert _src.count(".max(initial=0)), 3, a.k)") == 1; exec(_src.replace(".max(initial=0)), 3, a.k)", ".max(initial=0)), len(TABLES), a.k)"), space.__dict__)
def worker(slot, a, groups, cursor): _worker(slot, a, groups, cursor)
space.worker = worker
if __name__ == "__main__":
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True); (out / f"harm_run_{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}.py").write_bytes(Path(__file__).read_bytes()); space.main()
