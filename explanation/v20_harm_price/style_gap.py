"""麻将里几种对手到底有多不一样。同一批局面（L0 自战牌谱，四席都取），比较五个模型的动作概率。
两个数：贪心动作不同的比例（比赛和续打都用贪心，应与小游戏的确定性打法比这个）；概率的全变差。python style_gap.py 牌谱目录"""
import gzip, json, sys; from pathlib import Path; import numpy as np
SP = Path.home() / "DannyMaque/training/sp_threshold_20261223"; sys.path.insert(0, str(SP)); import space; from arena import FrozenArena
R = space.ROOT; M = ["L-3", "L0", "L+3", "Clone_Furo", "Clone_Menzen"]; path = lambda l: R / f"explanation/runs/paper_3090/clones/{l}.pt" if l.startswith("Clone") else space.model(l)
rng = np.random.default_rng(0); files = sorted(Path(sys.argv[1]).glob("logs_*/*"))[:160]; hands, pos = [], []
with FrozenArena([f"policy:{path(l)}" for l in M], 0) as ar:
    for f in files:
        L = [x.rstrip("\n") for x in gzip.open(f, "rt", encoding="utf-8") if x.strip()]
        for s in range(4):
            st = ar.native.state.PlayerState(s); at = [i for i, x in enumerate(L) if st.update(x).can_act]; pos += [(len(hands), int(i), s) for i in rng.choice(at, min(16, len(at)), False)]
        hands.append(L)
    c = ar.prepare_branches(hands, pos); A, Q = [], []; mk = None
    for k in range(len(M)): a, q, mk = ar.root_policy(c, k); q = np.where(mk, q.astype("d"), -np.inf); p = np.exp(q - q.max(1, keepdims=True)); A.append(a); Q.append(p / p.sum(1, keepdims=True))
u = mk.sum(1) > 1; print("局面", len(u), "多于一个合法动作", int(u.sum())); out = {}
for i in range(5):
    for j in range(i + 1, 5): d = float((A[i][u] != A[j][u]).mean()); t = float(np.abs(Q[i] - Q[j])[u].sum(1).mean() / 2); out[f"{M[i]}|{M[j]}"] = (d, t); print(M[i], M[j], f"贪心不同 {d:.1%} 全变差 {t:.1%}")
print("十对平均", np.mean(list(out.values()), 0).round(3)); json.dump(out, open("style_gap.json", "w"))
