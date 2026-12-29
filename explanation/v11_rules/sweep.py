"""逐个旋钮扫描。结果写 results/sweep/<name>.json，已存在的跳过。

用法：python sweep.py [组名 ...]   不给组名则全部跑。
"""
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

from race import Rules
from shape11 import run

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "sweep"

BASE = Rules()


def groups():
    G = {}
    G["theta"] = {f"theta{t:+d}": replace(BASE, theta=t) for t in (-3, -2, -1, 0, 1, 2, 3)}
    G["attack"] = {f"D{D}c{c}": replace(BASE, D=D, c=c) for D in (1, 2, 3) for c in (0, 1)}
    G["players"] = {f"n{n}D{D}": replace(BASE, n=n, D=D, N=8 if n < 4 else 8)
                    for n in (2, 3) for D in (0, 2)}
    G["dealin"] = {f"qd{q}": replace(BASE, qd=q, g=2) for q in (0.25, 0.5, 1.0)}
    G["end"] = {f"horizon_theta{t:+d}": replace(BASE, end="horizon", R=12, theta=t) for t in (-3, 0, 3)}
    G["length"] = {f"N{N}": replace(BASE, N=N, R=3 * N) for N in (5, 11)}
    G["premium"] = {f"prem{m}": replace(BASE, pr=m * BASE.ps / BASE.r) for m in (0.7, 0.85, 1.15, 1.3)}
    G["target"] = {f"{t}D{D}c{c}": replace(BASE, D=D, c=c, target=t)
                   for t in ("leader", "forced") for D in (1, 2) for c in (0, 1)}
    G["target3"] = {f"n3{t}D2c0": replace(BASE, n=3, D=2, target=t) for t in ("leader", "forced")}
    G["steal"] = {f"{'n3' if n == 3 else ''}leaderD{D}c{c}steal": replace(BASE, n=n, D=D, c=c, target="leader", steal=True)
                  for n in (3, 4) for D in (1, 2) for c in (0, 1)}
    G["n2leader"] = {f"n2leaderD{D}c{c}": replace(BASE, n=2, D=D, c=c, target="leader") for D in (1, 2) for c in (0, 1)}
    return G


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    G = groups()
    want = sys.argv[1:] or list(G)
    for gname in want:
        for name, rules in G[gname].items():
            path = OUT / f"{name}.json"
            if path.exists():
                continue
            print(f"[{time.strftime('%H:%M:%S')}] {gname}/{name}", flush=True)
            res = run(rules, log=lambda *a: print(*a, flush=True))
            res["name"], res["group"] = name, gname
            json.dump(res, open(path, "w"))
