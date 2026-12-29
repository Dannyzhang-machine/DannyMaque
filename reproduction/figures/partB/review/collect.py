"""从 12 月 17 日归档取出 B 主图的数据，写成 data.json。只读归档，不跑模拟。
用法（仓库根目录）: python reproduction/figures/partB/review/collect.py"""
import io, json, sys
from pathlib import Path
import numpy as np

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parents[3] / "reproduction/analysis"))
from recheck import records, paired  # noqa: E402

D = {}
# a. 两次轨迹训练，每 50 轮在同一批牌山上打 4,000 场
runs, comp = {}, {}
for host in ("3090", "4080"):
    for name, data in records(host + "/records", lambda s: s.startswith("training/") and "/runs/" in s and (
            s.endswith(("rl_gae/metrics.jsonl", "rl_v2/metrics.jsonl"))
            or "/eval" in s and s.endswith(".json") and "/parts/" not in s)):
        parts = name.split("/runs/")[-1].split("/")
        if parts[-1] == "metrics.jsonl":
            rows = [json.loads(x) for x in data.splitlines() if x.strip()]
            ev = [(r["iteration"], r["eval"]["mortal_582500"]) for r in rows if "eval" in r]
            runs[parts[0]] = dict(it=[i for i, _ in ev], rank=[e["avg_rank"] for _, e in ev], ci=[e["ci95"] for _, e in ev])
        elif len(parts) == 3:
            a = json.loads(data)
            if "blocks" in a and "champion" in a:
                comp.setdefault("/".join(parts[:2]), {})[Path(name).stem] = a
D["monitor"] = runs
# d. 各版本与轨迹版在同一批牌山上的配对差，正值更好
D["paired"] = {}
for run, m in comp.items():
    if len(m) == 2:
        ref, new = sorted(m, key=lambda k: k not in ("rl_v1", "v1"))
        D["paired"][run] = dict(games=m[ref]["games"], gain=paired(np.subtract(m[ref]["blocks"], m[new]["blocks"])).tolist())
# b. 首选减次选，次选概率不低于 5% 的局面，每招续打四次
A = {"separate": [], "shared": [], "four": []}
for f, data in records("4080/rollouts", lambda s: "/headroom/test/chunk_" in s):
    with np.load(io.BytesIO(data)) as z:
        u = z["u"][~z["control"].astype(bool), :2].astype(float)
    A["separate"].append(u[:, 0, 0] - u[:, 1, 1]); A["shared"].append(u[:, 0, 0] - u[:, 1, 0]); A["four"].append((u[:, 0] - u[:, 1]).mean(1))
edges = np.linspace(-1.2, 1.2, 241)
D["ridge"] = dict(edges=edges.tolist(), **{k: np.histogram(np.concatenate(v), edges)[0].tolist() for k, v in A.items()})
for k, v in A.items():
    v = np.concatenate(v); print(k, len(v), "sd", v.std(), "exact zero", (v == 0).mean())
# c. 一个局面，三种弃牌，同样 16 副牌山
U, P, q = [], [], None
for f, data in records("3090/decisions-and-results", lambda s: "/probe/rollout/part_" in s or s.endswith("/probe/rollout_positions.npz")):
    with np.load(io.BytesIO(data)) as z:
        if "part_" in f: U.append(z["u"]); P.append(z["pos"])
        else: q = {k: z[k] for k in z.files}
U, P = np.concatenate(U).astype(float), np.concatenate(P)
cand = q["cand"][P]
ok = q["contested"][P] & ((cand[:, :3] >= 0) & (cand[:, :3] < 37)).all(1) & np.isfinite(U[:, :3]).all((1, 2))
idx = np.flatnonzero(ok); X = U[idx, :3]
wall = X.mean(1).std(1)                                   # 牌山之间的起落
gap = np.ptp(X.mean(2), axis=1)                           # 三招均值的跨度
resid = (X - X.mean(1, keepdims=True)).std((1, 2))        # 同一牌山上三招的差别
print("three-discard positions", len(idx), "medians wall, gap, resid", np.median(wall), np.median(gap), np.median(resid))
# 规则：三项都离中位数最近的局面，避免挑好看的
z = sum((np.log((v + 1e-4) / np.median(v))) ** 2 for v in (wall, gap, resid))
D["cases"] = []
for i in np.argsort(z)[:6]:
    p = int(P[idx[i]])
    D["cases"].append(dict(pos=p, cand=cand[idx[i], :3].tolist(), u=X[i].tolist(), game=int(q["game"][p]), seat=int(q["seat"][p]), kyoku=int(q["kyoku"][p]), event=int(q["event_idx"][p])))
    print(p, cand[idx[i], :3], "wall %.3f gap %.3f resid %.3f" % (wall[i], gap[i], resid[i])); print(np.round(X[i], 2))
(OUT / "data.json").write_text(json.dumps(D), encoding="utf-8")
print(json.dumps(D["paired"], indent=0)); print({k: v["it"][-1] for k, v in runs.items()})
