"""换对手后动作的好坏变不变，存原始续打，不训练。调度、推理和取样都用优化版 space.py（sp_threshold_20261223，训练同款 5% 阈值），这里只换对手表。
SPB_FOCAL=L0 python sig_run.py run LO HI 0,1 OUT --walls 4 --pre 48 --k 32 --origin ...
焦点模型坐一席，另三家同为 L-3、L0、L+3、副露型、门清型，局面按块号除 5 的余数取自这五种桌，每个局面分别接五种对手续打，共用牌山。
rank 的第三维依次为这五种对手。首批 signal_L0 用 sig_run_v1.py 的前身，前三种对手，候选最多三个。"""
import os, sys, hashlib, inspect
from pathlib import Path
SP = Path(os.getenv("SPB_DIR", Path.home() / "DannyMaque/training/sp_threshold_20261223")); sys.path.insert(0, str(SP))
import space
FOCAL = os.environ["SPB_FOCAL"]; OPP = (("A", "L-3"), ("Z", "L0"), ("C", "L+3"), ("F", "Clone_Furo"), ("M", "Clone_Menzen"))
space.LINES = tuple(dict.fromkeys((FOCAL, *(l for _, l in OPP)))); space.TABLES = {t: space.LINES.index(l) for t, l in OPP}; space.KEY = 0x53494731
_model, _worker, _src = space.model, space.worker, inspect.getsource(space.save_block)
space.model = lambda l: space.ROOT / f"explanation/runs/paper_3090/clones/{l}.pt" if l.startswith("Clone_") else _model(l)
assert _src.count(".max(initial=0)), 3, a.k)") == 1; exec(_src.replace(".max(initial=0)), 3, a.k)", ".max(initial=0)), len(TABLES), a.k)"), space.__dict__)      # 原版把对手数写死为 3
def worker(slot, a, groups, cursor): _worker(slot, a, groups, cursor)
space.worker = worker
if __name__ == "__main__":
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True); (out / f"sig_run_{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}.py").write_bytes(Path(__file__).read_bytes()); space.main()
