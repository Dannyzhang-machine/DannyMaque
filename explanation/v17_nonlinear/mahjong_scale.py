"""把小游戏换成 D 循环赛的口径再和麻将比：四家互不相同，M[i,j] = j 在场时 i 的平均名次，去掉行列效应，余下每个自由度的标准差。
麻将来自 ../v14_elo/analysis/i_width_lines.txt（7 条计分线）：余下的 95% 上限 0.0019 名，实力跨度约 0.077 名。只用四人规则。"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; S = {r["rule"]: r for r in json.load(open(H / "summary.json"))}
def stat(f):
    z = np.load(f); V = z["V"][:5] * 1.5; T = z["T"]; K = 5; ij = [(i, j) for i in range(K) for j in range(K) if i != j]; y = []
    for i, j in ij: y.append(V[i, [len({i, *t}) == 4 and j in t for t in T]].mean())
    D = np.zeros((len(ij), 2 * K))
    for a, (i, j) in enumerate(ij): D[a, i] = D[a, K + j] = 1
    k = np.linalg.pinv(D) @ y; e = np.array(y) - D @ k; return (e @ e / (len(ij) - 2 * K + 1))**.5, np.ptp(k[:K])
SKIP = {"old_D1c0", "old_D1c1", "old_D2c0", "old_leaderD1c0", "old_forcedD1c0", "old_forcedD2c0"}; R = []
for f in sorted((H / "results").glob("*.npz")):
    s = S[f.stem]
    if s["n"] != 4 or f.stem.startswith("rev") or f.stem in SKIP: continue
    sd, rg = stat(f); act = s["D"] > 0 and s["target"] != "forced"; use = act and max(s["hit_eq"], s["hit_br"]) >= .01
    R.append(dict(rule=f.stem, sd=sd, range=rg, dist=s["dist"], use=use))
json.dump(R, open(H / "mahjong_scale.json", "w"), indent=0, default=float); q = lambda x: np.round(np.quantile(x, [0, .1, .5, .9, 1]), 4)
print("最小、10%、中位、90%、最大")
for u in (False, True): a = [r for r in R if r["use"] == u]; print("会用害人动作" if u else "没有或几乎不用", len(a), "余下(名)", q([r["sd"] for r in a]), "实力跨度", q([r["range"] for r in a]), "距离", q([r["dist"] for r in a]))
print("余下与距离秩相关", round(spearmanr([r["sd"] for r in R], [r["dist"] for r in R])[0], 2))
for c in (.001, .0019, .0032):
    a = [r for r in R if r["sd"] <= c]; print(f"余下≤{c}: {len(a)} 个, 会用害人的 {sum(r['use'] for r in a)}, 距离 {q([r['dist'] for r in a])}", [(r["rule"], round(r["dist"], 3)) for r in a if r["use"]])
a=[r for r in R if .05 <= r["range"] <= .12]; print("实力跨度与麻将相近(0.05-0.12)", len(a), "其中余下≤0.0019", len([r for r in a if r["sd"]<=.0019]), "最大距离", max([r["dist"] for r in a if r["sd"]<=.0019], default=None), "; 会用害人的最小余下", min(r["sd"] for r in a if r["use"]))
