"""两人 Kuhn 的精确均衡（序列式线性规划），检验“混合均衡 → G ∝ ε”。

FP 参照只是近似均衡，混合决策的 gap 被抹成 ~1e-3，斜率夹在 1 和 2 之间。
这里用精确均衡作参照：预测 G 斜率 → 1，宽度斜率仍为 2。
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog

import shape11
from kuhn import Kuhn, KRules, gen_pool, matrix, homog_dependence

HERE = Path(__file__).resolve().parent


def exact_equilibrium(k: Kuhn):
    assert k.n == 2
    seq = [{(): 0}, {(): 0}]           # 每个玩家：序列 → 下标
    infos = [dict(), dict()]           # (nid, card) → 父序列
    A = {}

    def sid(p, key):
        if key not in seq[p]:
            seq[p][key] = len(seq[p])
        return seq[p][key]

    for d in range(k.M):
        def walk(node, last):
            if node[0] == "leaf":
                A[(last[0], last[1])] = A.get((last[0], last[1]), 0.0) + node[1][d, 0] / k.M
                return
            nid = node[1]
            nd = k.nodes[nid]
            p = nd["pos"]
            c = k.deals[d, p] - 1
            infos[p][(nid, c)] = last[p]
            for a in (0, 1):
                if a == 1 and nd["phase1"] and c + 1 < k.ru.elig:
                    continue
                nl = list(last)
                nl[p] = sid(p, (nid, c, a))
                walk(nd["kids"][a], tuple(nl))
        walk(k.root, (0, 0))
    n0, n1 = len(seq[0]), len(seq[1])
    Am = np.zeros((n0, n1))
    for (i, j), v in A.items():
        Am[i, j] = v

    def cons(p, n):
        rows, rhs = [np.eye(1, n, 0)[0]], [1.0]
        for (nid, c), par in infos[p].items():
            r = np.zeros(n)
            r[par] = -1
            for a in (0, 1):
                if (nid, c, a) in seq[p]:
                    r[seq[p][(nid, c, a)]] = 1
            rows.append(r); rhs.append(0.0)
        return np.array(rows), np.array(rhs)

    E, e = cons(0, n0)
    F, f = cons(1, n1)
    # 变量 [x (n0), q (len f)]；max f·q  s.t. Fᵀq − Aᵀx ≤ 0, E x = e, x ≥ 0
    nq = len(f)
    c = np.concatenate([np.zeros(n0), -f])
    A_ub = np.hstack([-Am.T, F.T])
    A_eq = np.hstack([E, np.zeros((len(e), nq))])
    res = linprog(c, A_ub=A_ub, b_ub=np.zeros(n1), A_eq=A_eq, b_eq=e,
                  bounds=[(0, None)] * n0 + [(None, None)] * nq, method="highs")
    x = res.x[:n0]
    # 玩家 1 的均衡：对称地解对偶问题（交换角色）
    c2 = np.concatenate([np.zeros(n1), -e])
    A_ub2 = np.hstack([Am, E.T])
    A_eq2 = np.hstack([F, np.zeros((len(f), len(e)))])
    res2 = linprog(c2, A_ub=A_ub2, b_ub=np.zeros(n0), A_eq=A_eq2, b_eq=f,
                   bounds=[(0, None)] * n1 + [(None, None)] * len(e), method="highs")
    y = res2.x[:n1]
    pol = np.full((k.K, k.C), 0.5)
    for p, z in ((0, x), (1, y)):
        for (nid, cc), par in infos[p].items():
            if z[par] > 1e-12 and (nid, cc, 1) in seq[p]:
                pol[nid, cc] = z[seq[p][(nid, cc, 1)]] / z[par]
            elif (nid, cc, 1) not in seq[p]:
                pol[nid, cc] = 0.0
    return k.project(pol), -res.fun


def run(ru, epss=tuple(2.0 ** -np.arange(0, 10)), sub=16):
    k = Kuhn(ru)
    ref, v = exact_equilibrium(k)
    br, V, Q, W = k.best_response(ref[None], np.zeros((1, 1), int))
    wr = W[0] / W[0].sum()
    gap = np.abs(Q[0, ..., 1] - Q[0, ..., 0])
    tie = float((wr * (gap < 1e-9)).sum())
    mixed = float((wr * ((ref > 1e-6) & (ref < 1 - 1e-6))).sum())
    names, bank = gen_pool(k)
    idx = np.sort(np.random.default_rng(0).choice(len(bank), min(sub, len(bank)), replace=False))
    rows = []
    for e in epss:
        b = k.project(ref[None] + e * (bank[idx] - ref[None]))
        dec, _ = shape11.decompose(matrix(k, b))
        dep = homog_dependence(k, b)[0]
        rows.append(dict(eps=float(e), **dec, **dep))
    E = np.log([r["eps"] for r in rows])
    loc = {key: np.round(np.diff(np.log([max(r[key], 1e-15) for r in rows])) / np.diff(E), 2).tolist()
           for key in ("span", "width", "G")}
    print(f"{ru.tag()}  exact expl={V[0]:.2e}  tie share={tie:.3f} mixed share={mixed:.3f}")
    for key, v in loc.items():
        print(f"   local {key} slopes: {v}")
    print("   G/span:", np.round([r["G"] / r["span"] for r in rows], 3).tolist())
    return dict(rules=ru.tag(), expl=float(V[0]), tie=tie, mixed=mixed, rows=rows, local=loc)


if __name__ == "__main__":
    out = HERE / "results" / "kuhn_lp"
    out.mkdir(parents=True, exist_ok=True)
    for name, ru in {"n2free": KRules(n=2), "n2elig4": KRules(n=2, elig=4), "n2C3": KRules(n=2, C=3)}.items():
        json.dump(run(ru), open(out / f"{name}.json", "w"))
