"""核对原始输出并整理成 games.npz。用法: python pack.py <压缩包名>"""
import json, os, sys, tarfile, numpy as np
from pathlib import Path
import schedule as S
R = Path(os.getenv("ELO_OUT", Path(__file__).resolve().parents[3] / "runs/round_robin_lines"))
B = {}; cfg = None
t = tarfile.open(R / sys.argv[1], "r|xz")
for m in t:
    n = m.name.split("/")[-1]
    if m.name.startswith("raw/") and n[0].isdigit() and n.endswith(".json"):
        d = json.loads(t.extractfile(m).read()); b = (d["seeds"][0][0] - S.ORIGIN) // S.WALLS
        s, w = S.batch(b); r = d["responses"]
        assert d["seats"] == s and [tuple(x) for x in d["seeds"]] == w and b not in B and len(r) == len(s), (m.name, b)
        B[b] = (np.array(s, "i1"), np.array([x[0] for x in r], "i4"), np.array([x[1] for x in r], "i1"), np.array([[x[2], x[3]] for x in r], "i2"), np.array([x[4] for x in r], "i4"))
    elif m.name == "config.json":
        cfg = json.loads(t.extractfile(m).read())
assert sorted(B) == list(range(len(B))) and cfg["names"] == S.NAMES
seats, score, rank, rounds, stats = [np.concatenate([B[b][i] for b in range(len(B))]) for i in range(5)]
assert (np.sort(rank, 1) == np.arange(4)).all() and (score.sum(1) <= 100000).all()
assert (np.diff(np.take_along_axis(score, np.argsort(rank, 1), 1), axis=1) <= 0).all()
g = np.bincount(seats.ravel()); assert len(set(g[39:])) == 1 and len(set(g[:39])) == 1
print("batches", len(B), "games", len(seats), "per new model", g[-1], "PASS")
np.savez(R / "games.npz", seats=seats, score=score, rank=rank, rounds=rounds, stats=stats)
