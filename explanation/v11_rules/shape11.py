"""v11 形状度量：在一个规则下生成“求胜”策略群体，精确计算对阵矩阵、宽度分解、最优应对依赖性。

策略群体（全部是某种意义下尽力求胜的策略，不放随机策略）：
  学习路径  从三个朴素起点（总稳推、总冒进、均匀）出发做阻尼自对弈最优应对
            π_{k+1} = (1-α)π_k + α·BR(π_k, π_k, π_k)，取若干轮的检查点（起点本身不进群体）。
  k 层推理  L_{k+1} = BR(L_k, L_k, L_k)，k = 1..K：假设对手是 k-1 层时的最优，类比有限深度搜索。
  量化响应  各学习路径终点对自身的 Q 值做 softmax(β·Q)：算得不准但仍在求胜。

度量（全部精确值，没有抽样噪声）：
  M[i,j]     焦点 i 对三家 j，四座平均的期望收益。
  分解       对称 S、梯度（一根轴）、循环 C；R²；tanh 单调连接后剩下的 C_link。
  多方交互   四家互不相同的阵容：实测 - 两两预测（Σ_j M[i,j]/3），24 种座次平均。
  剖面       按实力排序的滑动窗口内的宽度与局部跨度。
  依赖性     对一组阵容 τ 求精确最优应对 BR_τ 与价值 V*(τ)；
             G = 平均 V*(τ) - 最好的单一策略的平均价值（候选 = 群体 ∪ 各 BR_τ）；
             迁移损失 L(τ'→τ) = V*(τ) - V(BR_τ', τ)。
  可剥削度   e(π) = 对 (π,π,π) 的最优应对价值（离对称均衡多远）。
"""
from __future__ import annotations

import itertools
import json
import time
from pathlib import Path

import numpy as np
import torch

from race import Race, Rules

HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- 群体
def gen_pool(g: Race, iters=10, alpha=0.3, keep=(1, 2, 3, 4, 6, 8, 10), levels=5,
             betas=(10.0, 30.0, 100.0), log=print):
    A = g.A
    starts = {"safe": [1.0] + [0.0] * (A - 1),
              "risk": [0.0, 1.0] + [0.0] * (A - 2),
              "unif": [1.0 / A] * A}
    names, pols = [], []
    finals = {}
    paths = {}
    for sname, probs in starts.items():
        cur = g.const_policy(probs)
        path_e = []
        for k in range(1, iters + 1):
            Q, V, Act = g.focal_q(cur[None], np.zeros((1, g.n - 1), int), want_q=(k == iters))
            path_e.append(float(V[0]))          # 对 cur³ 的最优应对价值 = cur 的可剥削度
            cur = ((1 - alpha) * cur.float() + alpha * g.onehot(Act[0]).float()).to(torch.float16)
            if k in keep:
                names.append(f"{sname}_p{k}"); pols.append(cur)
        # 终点的可剥削度
        _, V, Act = g.focal_q(cur[None], np.zeros((1, g.n - 1), int), want_q=False)
        path_e.append(float(V[0]))
        paths[sname] = path_e
        finals[sname] = cur
        # k 层推理
        lv = g.const_policy(probs)
        lv_e = []
        for k in range(1, levels + 1):
            _, V, Act = g.focal_q(lv[None], np.zeros((1, g.n - 1), int), want_q=False)
            lv = g.onehot(Act[0])
            names.append(f"{sname}_L{k}"); pols.append(lv)
        log(f"    {sname}: path exploitability {np.round(path_e, 4).tolist()}")
    # 量化响应
    for sname, cur in finals.items():
        Q, V, Act = g.focal_q(cur[None], np.zeros((1, g.n - 1), int), want_q=True)
        q = Q[0].float()
        for b in betas:
            pol = torch.softmax(b * (q - q.max(-1, keepdim=True).values), -1).to(torch.float16)
            names.append(f"{sname}_qr{int(b)}"); pols.append(pol)
    return names, torch.stack(pols), paths


# ---------------------------------------------------------------- 对阵
def matrix_1v3(g, bank):
    K = len(bank)
    pairs = np.array([(i, j) for i in range(K) for j in range(K) if i != j])
    rows = np.concatenate([pairs, np.repeat(pairs[:, 1:], g.n - 2, 1)], 1)
    v = g.focal_values(bank, rows)
    M = np.zeros((K, K))
    M[pairs[:, 0], pairs[:, 1]] = v
    return M


def mixed(g, bank, sets):
    """sets: (L, n) 互不相同的策略。返回 (L, n) 每名成员在全部座次平均下的收益。"""
    n = g.n
    perms = np.array(list(itertools.permutations(range(n))))
    seats = sets[:, perms].reshape(-1, n)                  # (L*n!, n) 第 k 座坐 sets[perm[k]]
    U = g.evaluate(bank, seats).reshape(len(sets), len(perms), n)
    out = np.zeros(sets.shape)
    for pi, perm in enumerate(perms):
        out[:, perm] += U[:, pi]
    return out / len(perms)


# ---------------------------------------------------------------- 分解
def fit_link(M, s0):
    from scipy.optimize import minimize_scalar
    n = len(M)
    mask = ~np.eye(n, dtype=bool)
    A = (M - M.T) / 2

    def inner(b, s):
        s = s.copy()
        for _ in range(300):
            Dm = s[:, None] - s[None, :]
            T = np.tanh(Dm / b)
            a = np.sum(A[mask] * T[mask]) / max(1e-12, np.sum(T[mask] ** 2))
            R = (A - a * T) * mask
            dT = a / b * (1 - T ** 2) * mask
            gr = (R * dT).sum(1) - (R * dT).sum(0)
            h = (dT ** 2).sum(1) + (dT ** 2).sum(0) + 1e-12
            step = gr / h
            s = s + step
            s -= s.mean()
            if np.abs(step).max() < 1e-11:
                break
        Dm = s[:, None] - s[None, :]
        T = np.tanh(Dm / b)
        a = np.sum(A[mask] * T[mask]) / max(1e-12, np.sum(T[mask] ** 2))
        return float(np.sum((A - a * T)[mask] ** 2)), s, a

    scale = max(1e-6, np.abs(A).max())
    grid = np.exp(np.linspace(np.log(scale * 0.05), np.log(scale * 50), 25))
    vals = [inner(b, s0)[0] for b in grid]
    k = int(np.argmin(vals))
    lo, hi = np.log(grid[max(0, k - 1)]), np.log(grid[min(len(grid) - 1, k + 1)])
    r = minimize_scalar(lambda lb: inner(np.exp(lb), s0)[0], bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-7))
    b = float(np.exp(r.x))
    sse, s, a = inner(b, s0)
    return s, a, b, sse


def decompose(M):
    n = len(M)
    mask = ~np.eye(n, dtype=bool)
    m = mask.sum()
    A = (M - M.T) / 2
    Sy = (M + M.T) / 2
    s = A.sum(1) / n
    Gr = s[:, None] - s[None, :]
    C = A - Gr
    cent = M[mask] - M[mask].mean()
    sym2 = np.sum(Sy[mask] ** 2) / m
    cyc2 = np.sum(C[mask] ** 2) / m
    tot2 = np.sum(cent ** 2) / m
    out = dict(span=float(s.std()), range=float(s.max() - s.min()),
               width=float(np.sqrt(sym2 + cyc2)), sym=float(np.sqrt(sym2)), cyc=float(np.sqrt(cyc2)),
               r2=float(1 - (sym2 + cyc2) / max(tot2, 1e-18)))
    if n >= 4 and np.abs(A).max() > 1e-9:
        sl, a, b, sse = fit_link(M, s)
        out.update(cyc_link=float(np.sqrt(sse / m)), link_a=float(a), link_b=float(b))
    else:
        out.update(cyc_link=out["cyc"])
    return out, s


def profile(M, s, win=8):
    order = np.argsort(s)
    res = []
    for lo in range(0, len(s) - win + 1):
        idx = order[lo:lo + win]
        d, sl = decompose(M[np.ix_(idx, idx)])
        res.append(dict(center=float(s[idx].mean()), width=d["width"], sym=d["sym"], cyc=d["cyc"],
                        cyc_link=d.get("cyc_link"), span=d["span"]))
    return res


# ---------------------------------------------------------------- 最优应对依赖性
def dependence(g, bank, names, s, rng, n_mixed_per=20, log=print):
    K = len(bank)
    order = np.argsort(s)
    third = max(3, K // 3)
    strata = {"weak": order[:third], "mid": order[third:K - third], "top": order[K - third:]}
    tables, tstr = [], []
    for j in range(K):                                         # 同质阵容
        st = [k for k, v in strata.items() if j in v][0]
        tables.append([j] * (g.n - 1)); tstr.append(("homog", st))
    for st, idx in strata.items():                              # 混合阵容（相对顺序固定）
        for _ in range(n_mixed_per):
            tables.append(list(rng.choice(idx, g.n - 1, replace=False))); tstr.append(("mixed", st))
    tables = np.array(tables)
    _, Vstar, Act = g.focal_q(bank, tables, want_q=False)
    brbank = torch.cat([bank, g.onehot(Act)])                    # 群体 + 各 BR
    nc = len(brbank)
    rows = np.array([[c, *t] for c in range(nc) for t in tables])
    V = g.focal_values(brbank, rows).reshape(nc, len(tables))
    out = {}
    for kind in ("homog", "mixed", "all"):
        for st in ("weak", "mid", "top", "all"):
            sel = np.array([(kind in ("all", k)) and (st in ("all", t)) for k, t in tstr])
            if sel.sum() < 2:
                continue
            Vs = V[:, sel]
            vstar = Vstar[sel]
            best_c = int(np.argmax(Vs.mean(1)))
            G = float(vstar.mean() - Vs[best_c].mean())
            brs = K + np.where(sel)[0]
            Lmat = vstar[None, :] - V[np.ix_(brs, np.where(sel)[0])]           # [τ', τ]
            off = ~np.eye(len(brs), dtype=bool)
            pool_best = Vs[:K].max(0)                                          # 每桌群体里最好的
            out[f"{kind}_{st}"] = dict(
                n=int(sel.sum()), G=G, fixed=(names[best_c] if best_c < K else f"BR#{best_c - K}"),
                transfer_mean=float(Lmat[off].mean()), transfer_max=float(Lmat[off].max()),
                br_gain_over_pool=float((vstar - pool_best).mean()),
                vstar_mean=float(vstar.mean()))
    return out, Vstar, tables


def exploitability(g, bank):
    K = len(bank)
    _, V, _ = g.focal_q(bank, np.repeat(np.arange(K)[:, None], g.n - 1, 1), want_q=False)
    return V


# ---------------------------------------------------------------- 一个规则
def run(rules: Rules, n_mixed=300, seed=0, log=print, keep_matrix=True):
    t0 = time.time()
    g = Race(rules)
    rng = np.random.default_rng(seed)
    names, bank, paths = gen_pool(g, log=log)
    t1 = time.time()
    M = matrix_1v3(g, bank)
    dec, s = decompose(M)
    prof = profile(M, s)
    t2 = time.time()
    K = len(bank)
    sets = np.array([rng.choice(K, g.n, replace=False) for _ in range(n_mixed)])
    XM = mixed(g, bank, sets)
    pred = np.array([[M[i, [j for j in st if j != i]].sum() / (g.n - 1) for i in st] for st in sets])
    multi = float(np.sqrt(np.mean((XM - pred) ** 2)))
    t3 = time.time()
    dep, Vstar, tables = dependence(g, bank, names, s, rng, log=log)
    expl = exploitability(g, bank)
    t4 = time.time()
    res = dict(rules=rules.tag(), names=names, rating=s.tolist(), global_=dec, multiway=multi,
               profile=prof, dependence=dep, exploitability=expl.tolist(), paths=paths,
               timing=dict(pool=t1 - t0, matrix=t2 - t1, mixed=t3 - t2, dep=t4 - t3))
    if keep_matrix:
        res["M"] = M.tolist()
    log(f"  done in {time.time() - t0:.0f}s  span={dec['span']:.4f} width={dec['width']:.4f} "
        f"sym={dec['sym']:.4f} cyc={dec['cyc']:.4f} link={dec['cyc_link']:.4f} R2={dec['r2']:.3f} "
        f"multi={multi:.4f}  G_top={dep.get('all_top', {}).get('G', float('nan')):.4f} "
        f"G_weak={dep.get('all_weak', {}).get('G', float('nan')):.4f}")
    return res


if __name__ == "__main__":
    import sys
    r = run(Rules())
    json.dump(r, open(HERE / "results" / "base.json", "w"), indent=1)
