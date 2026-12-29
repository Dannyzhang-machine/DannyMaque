"""v10 形状试跑：求胜策略族在不同规则下的“宽度剖面”。

游戏与策略族（全部是在某种限制下尽力求胜的策略）：
  pig      四人 Pig，各自推进的竞速。策略 = 停手阈值 k ∈ {6,8,...,34} × 三种变体
           (plain: 只按阈值停；finish: 够 100 就停；chase: 阈值随落后差距上调)。
  pigD     同一策略族，规则改为：每次入账后，除自己外分数最高的一家被扣 D 分（强制，
           不是策略选择）。D 是规则参数，控制对手之间相互影响的通道宽度。
  c4       双人四子棋 5x4，共享棋盘。策略 = alpha-beta 深度 {1..6} × 三种叶子估值权重。
  race     四人独立高斯竞速（解析计算），作为“一根轴”的对照。

度量（对每个游戏/规则）：
  1v3 矩阵 M[i,j] = 焦点 i 面对三家 j 的顺位优势（双人时即 i 对 j 的收益）。
  拟合单一实力 s：M[i,j] ≈ s_i - s_j；残差去噪 RMS = 全局宽度。
  沿实力排序的滑动窗口内重新拟合，得到局部宽度剖面 w(s)。
  四人游戏另抽混合阵容，用两两预测（Σ_j M[i,j]/3）减实测，得到多方交互部分。
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- Pig
KS = tuple(range(6, 35, 2))
VARS = ("plain", "finish", "chase")
PIG_NAMES = tuple(f"k{k}_{v}" for k in KS for v in VARS)
TAPE_LEN = 4096


@lru_cache(None)
def pig_tapes(reps: int, seed: int) -> bytes:
    rng = np.random.default_rng([seed, 7])
    return rng.integers(1, 7, size=(reps, TAPE_LEN), dtype=np.uint8)


def pig_game(styles, tape, D):
    """styles: 每座 (k, var)；返回各座最终入账分。"""
    n = len(styles)
    score = [0] * n
    seat = turn = pos = 0
    while True:
        if pos >= TAPE_LEN:
            die = 1 + (pos * 2654435761) % 6  # 极少用到的确定性续流
        else:
            die = tape[pos]
        pos += 1
        if die == 1:
            turn = 0
            seat = (seat + 1) % n
            continue
        turn += die
        k, var = styles[seat]
        if var == 2:  # chase
            k = k + min(20, max(0, max(score) - score[seat]) // 3)
        can_win = score[seat] + turn >= 100
        if turn >= k or (var >= 1 and can_win):
            score[seat] += turn
            if score[seat] >= 100:
                return score
            if D:
                others = [(seat + s) % n for s in range(1, n)]
                lead = max(others, key=lambda p: (score[p], -others.index(p)))
                score[lead] = max(0, score[lead] - D)
            turn = 0
            seat = (seat + 1) % n


def ranks_adv(score):
    """顺位优势：对每家比较的符号和 / 2，并列算 0。"""
    n = len(score)
    return [sum((score[i] > score[j]) - (score[i] < score[j]) for j in range(n) if j != i) / 2
            for i in range(n)]


def style_of(idx):
    k = KS[idx // 3]
    return (k, idx % 3)


def pig_cell(args):
    """lineup: 4 个策略下标；返回每座在所有轮换下的平均顺位优势，以及逐 rep 值（用于方差）。"""
    lineup, reps, seed, D = args
    tapes = pig_tapes(reps, seed)
    n = len(lineup)
    out = np.zeros((reps, n))
    for r in range(reps):
        tape = tapes[r].tolist()
        acc = [0.0] * n
        for rot in range(n):  # 让每个策略坐遍四个座位
            seats = [lineup[(p - rot) % n] for p in range(n)]
            sc = pig_game([style_of(s) for s in seats], tape, D)
            adv = ranks_adv(sc)
            for p in range(n):
                acc[(p - rot) % n] += adv[p]
        out[r] = [a / n for a in acc]
    return lineup, out.mean(0).tolist(), (out.var(0, ddof=1) / reps).tolist()


# ---------------------------------------------------------------- Connect Four 5x4
DEPTHS = (1, 2, 3, 4, 5, 6)
WEIGHTS = ((0, 1, 6, 28, 0), (0, 1, 3, 9, 0), (0, 1, 10, 100, 0))
C4_NAMES = tuple(f"d{d}_w{w}" for d in DEPTHS for w in range(len(WEIGHTS)))
WIN = 100000


class Board:
    def __init__(self, width=5):
        self.w, self.h = width, width - 1
        stride = self.h + 1
        self.bottom = [1 << (x * stride) for x in range(width)]
        self.columns = [b * ((1 << self.h) - 1) for b in self.bottom]
        self.order = sorted(range(width), key=lambda x: abs(2 * x - width + 1))
        self.directions = (1, stride, stride - 1, stride + 1)
        self.windows = []
        for x in range(width):
            for y in range(self.h):
                for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    if 0 <= x + 3 * dx < width and 0 <= y + 3 * dy < self.h:
                        self.windows.append(sum(1 << ((x + t * dx) * stride + y + t * dy) for t in range(4)))

    def moves(self, occ):
        for col in self.order:
            bit = (occ + self.bottom[col]) & self.columns[col]
            if bit:
                yield bit

    def won(self, s):
        for d in self.directions:
            p = s & (s >> d)
            if p & (p >> (2 * d)):
                return True
        return False

    @lru_cache(400000)
    def value(self, me, other, wi):
        wt = WEIGHTS[wi]
        sc = 0
        for w in self.windows:
            a, b = me & w, other & w
            if not b:
                sc += wt[a.bit_count()]
            elif not a:
                sc -= wt[b.bit_count()]
        return sc

    @lru_cache(2000000)
    def search(self, me, other, depth, wi):
        if self.won(other):
            return -WIN - depth
        if (me | other).bit_count() == self.w * self.h:
            return 0
        if depth == 0:
            return self.value(me, other, wi)
        return max(-self.search(other, me | b, depth - 1, wi) for b in self.moves(me | other))

    @lru_cache(400000)
    def choices(self, me, other, style):
        d, wi = DEPTHS[style // len(WEIGHTS)], style % len(WEIGHTS)
        acts = tuple(self.moves(me | other))
        merits = [-self.search(other, me | b, d - 1, wi) for b in acts]
        best = max(merits)
        return tuple(b for b, m in zip(acts, merits) if m == best)


_BOARD = None


def c4_cell(args):
    i, j, reps, seed = args
    global _BOARD
    if _BOARD is None:
        _BOARD = Board(5)
    g = _BOARD
    tapes = np.random.default_rng([seed, 21]).random((reps, g.w * g.h))
    vals = np.zeros(reps)
    for r in range(reps):
        tot = 0.0
        for focal in range(2):
            st = [0, 0]
            res = 0.0
            for ply, u in enumerate(tapes[r]):
                p = ply % 2
                if ply < 2:
                    ch = tuple(g.moves(st[0] | st[1]))
                else:
                    ch = g.choices(st[p], st[1 - p], i if p == focal else j)
                st[p] |= ch[int(u * len(ch))]
                if g.won(st[p]):
                    res = 0.5 if p == focal else -0.5
                    break
            tot += res
        vals[r] = tot / 2
    return (i, j), float(vals.mean()), float(vals.var(ddof=1) / reps)


# ---------------------------------------------------------------- race（解析）
def race_matrix(n_str=15, sigma=1.0, spread=3.0):
    from math import erf
    mu = np.linspace(-spread / 2, spread / 2, n_str)
    Phi = lambda x: 0.5 * (1 + erf(x / math.sqrt(2)))
    M = np.zeros((n_str, n_str))
    for i in range(n_str):
        for j in range(n_str):
            if i != j:
                M[i, j] = 3 * (Phi((mu[i] - mu[j]) / (sigma * math.sqrt(2))) - 0.5)
    return M, np.zeros_like(M), [f"mu{m:+.2f}" for m in mu]


# ---------------------------------------------------------------- 分析
def fit_ratings(M, idx=None):
    n = len(M)
    idx = list(range(n)) if idx is None else list(idx)
    pairs = [(a, b) for a in idx for b in idx if a != b]
    X = np.zeros((len(pairs) + 1, len(idx)))
    y = np.zeros(len(pairs) + 1)
    pos = {v: k for k, v in enumerate(idx)}
    for r, (a, b) in enumerate(pairs):
        X[r, pos[a]] += 1
        X[r, pos[b]] -= 1
        y[r] = M[a, b]
    X[-1] = 1  # 居中
    s = np.linalg.lstsq(X, y, rcond=None)[0]
    return s, pairs, pos


def width(M, V, idx=None):
    s, pairs, pos = fit_ratings(M, idx)
    res = np.array([M[a, b] - (s[pos[a]] - s[pos[b]]) for a, b in pairs])
    var = np.array([V[a, b] for a, b in pairs])
    m, p = len(pairs), len(s) - 1
    raw = float(np.sqrt(np.mean(res ** 2)))
    corr = float(np.sqrt(max(0.0, np.mean(res ** 2) - np.mean(var) * (1 - p / m))))
    tot = np.array([M[a, b] for a, b in pairs])
    r2 = 1 - np.sum(res ** 2) / max(1e-12, np.sum((tot - tot.mean()) ** 2))
    return dict(raw_rms=raw, nc_rms=corr, spread=float(s.max() - s.min()), r2=float(r2)), s


def link_residual(M, V):
    """单调连接：M ≈ a·tanh((s_i-s_j)/b)，交替拟合；返回去噪 RMS。"""
    n = len(M)
    s, _, _ = fit_ratings(M)
    best = None
    for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.2, 2.0, 4.0):
        ss = s.copy()
        for _ in range(30):
            D = ss[:, None] - ss[None, :]
            T = np.tanh(D / b)
            mask = ~np.eye(n, dtype=bool)
            a = np.sum(M[mask] * T[mask]) / max(1e-12, np.sum(T[mask] ** 2))
            # 对 s 做一步高斯牛顿
            R = (M - a * T) * mask
            dT = a / b * (1 - T ** 2) * mask
            g = (R * dT).sum(1) - (R * dT).sum(0)
            h = (dT ** 2).sum(1) + (dT ** 2).sum(0) + 1e-9
            ss = ss + g / h
            ss -= ss.mean()
        D = ss[:, None] - ss[None, :]
        R = (M - a * np.tanh(D / b))[~np.eye(n, dtype=bool)]
        sse = float(np.mean(R ** 2))
        if best is None or sse < best[0]:
            best = (sse, b, a)
    v = V[~np.eye(n, dtype=bool)].mean()
    return dict(link_raw=float(np.sqrt(best[0])), link_nc=float(np.sqrt(max(0, best[0] - v))),
                link_b=best[1], link_a=best[2])


def hodge_cycle_share(M):
    A = (M - M.T) / 2
    n = len(M)
    s = A.mean(1)  # 梯度部分的最小二乘解（对完全图）
    G = s[:, None] - s[None, :]
    C = A - G
    return float(np.sum(C ** 2) / max(1e-12, np.sum(A ** 2)))


def profile(M, V, names, win=6):
    _, s = width(M, V)
    order = np.argsort(s)
    rows = []
    for st in range(0, len(order) - win + 1):
        idx = order[st:st + win]
        w, _ = width(M, V, idx)
        rows.append(dict(center=float(np.mean(s[idx])), members=[names[k] for k in idx], **w))
    return rows, s


def analyze(M, V, names):
    glob, s = width(M, V)
    prof, _ = profile(M, V, names)
    out = dict(global_=glob, link=link_residual(M, V), hodge_cycle_share=hodge_cycle_share(M),
               ratings={names[k]: float(s[k]) for k in range(len(names))}, profile=prof)
    return out


# ---------------------------------------------------------------- 运行
def run_pig(D, reps, seed, procs, n_mixed, out):
    n = len(PIG_NAMES)
    jobs = [((i, j, j, j), reps, seed, D) for i in range(n) for j in range(n) if i != j]
    M = np.zeros((n, n)); V = np.zeros((n, n))
    with Pool(procs) as pool:
        for lineup, mean, var in pool.imap_unordered(pig_cell, jobs, chunksize=8):
            M[lineup[0], lineup[1]] = mean[0]; V[lineup[0], lineup[1]] = var[0]
        rng = np.random.default_rng([seed, 99])
        mixed = [tuple(int(x) for x in rng.choice(n, 4, replace=False)) for _ in range(n_mixed)]
        mres = list(pool.imap_unordered(pig_cell, [(m, reps, seed + 1, D) for m in mixed], chunksize=4))
    res = analyze(M, V, PIG_NAMES)
    # 多方交互：混合阵容下实测 - 两两预测
    diffs, vars_ = [], []
    for lineup, mean, var in mres:
        for p, i in enumerate(lineup):
            pred = sum(M[i, j] for q, j in enumerate(lineup) if q != p) / 3
            diffs.append(mean[p] - pred)
            vars_.append(var[p] + sum(V[i, j] for q, j in enumerate(lineup) if q != p) / 9)
    diffs, vars_ = np.array(diffs), np.array(vars_)
    res["multiway"] = dict(raw_rms=float(np.sqrt(np.mean(diffs ** 2))),
                           nc_rms=float(np.sqrt(max(0, np.mean(diffs ** 2) - np.mean(vars_)))),
                           n_lineups=n_mixed)
    np.savez(out.with_suffix(".npz"), M=M, V=V)
    return res


def run_c4(reps, seed, procs, out):
    n = len(C4_NAMES)
    jobs = [(i, j, reps, seed) for i in range(n) for j in range(n) if i < j]
    M = np.zeros((n, n)); V = np.zeros((n, n))
    with Pool(procs) as pool:
        for (i, j), m, v in pool.imap_unordered(c4_cell, jobs, chunksize=2):
            M[i, j], M[j, i] = m, -m
            V[i, j] = V[j, i] = v
    np.savez(out.with_suffix(".npz"), M=M, V=V)
    return analyze(M, V, C4_NAMES)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--game", required=True, choices=["pig", "c4", "race"])
    ap.add_argument("--D", type=int, default=0)
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--mixed", type=int, default=120)
    ap.add_argument("--seed", type=int, default=20261218)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "results")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    tag = {"pig": f"pig_D{a.D}", "c4": "c4", "race": "race"}[a.game]
    path = a.out / tag
    t0 = time.time()
    if a.game == "pig":
        res = run_pig(a.D, a.reps, a.seed, a.procs, a.mixed, path)
    elif a.game == "c4":
        res = run_c4(a.reps, a.seed, a.procs, path)
    else:
        M, V, names = race_matrix()
        res = analyze(M, V, names)
    res["meta"] = dict(game=a.game, D=a.D, reps=a.reps, seed=a.seed, seconds=round(time.time() - t0, 1))
    path.with_suffix(".json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    g = res["global_"]
    print(tag, "spread", round(g["spread"], 3), "r2", round(g["r2"], 4), "nc_rms", round(g["nc_rms"], 4),
          "link_nc", round(res["link"]["link_nc"], 4), "cyc", round(res["hodge_cycle_share"], 4),
          "multi", res.get("multiway", {}).get("nc_rms"), "sec", res["meta"]["seconds"])


if __name__ == "__main__":
    main()
