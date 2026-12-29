"""完全信息 + 轮流行动 + 有限步 → 倒推必有纯策略子博弈完美均衡。
反复取（不掺旧策略的）最优应对，最多 T 轮逐层定下来。记录每个规则需要的轮数与可剥削度曲线。"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from race import Race, Rules

HERE = Path(__file__).resolve().parent


def spe(g, start=None, log=None):
    """返回 (纯策略均衡表 float32, 每轮开始时的可剥削度, 收敛轮数)。"""
    cur = (start if start is not None else g.onehot(torch.zeros((g.T, g.S), dtype=torch.int8, device=g.dev))).float()
    z = np.zeros((1, g.n - 1), int)
    ex, prev = [], None
    for k in range(g.T + 2):
        _, V, Act = g.focal_q(cur[None], z, want_q=False)
        ex.append(float(V[0]))
        if prev is not None and bool((Act[0] == prev).all()):
            return cur, ex, k
        prev = Act[0].clone()
        cur = g.onehot(Act[0]).float()
    return cur, ex, None


if __name__ == "__main__":
    from sweep import groups
    allr = {k: v for gr in groups().values() for k, v in gr.items()}
    path = HERE / "results" / "spe.json"
    out = json.load(open(path)) if path.exists() else {}
    for name, ru in allr.items():
        if name in out:
            continue
        t0 = time.time()
        g = Race(ru)
        _, ex, k = spe(g)
        out[name] = dict(T=g.T, iters=k, expl=ex[-1], curve=ex)
        print(f"{name:20s} T={g.T:3d} iters={k} expl={ex[-1]:.2e} max along path={max(ex):.3f} ({time.time() - t0:.0f}s)", flush=True)
        json.dump(out, open(path, "w"))
        del g
        torch.cuda.empty_cache()
