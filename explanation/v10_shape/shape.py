"""v10 形状：求胜策略族在不同规则下的“宽度剖面”（全量版）。

游戏与策略族（全部是在某种限制下尽力求胜的策略）：
  pig   四人 Pig，各自推进的竞速。策略 = 停手阈值 k ∈ {6,8,...,34} × 三种变体
        (plain: 只按阈值停；finish: 够 100 就停；chase: 阈值随落后差距上调)。
        规则参数：
          D   每次入账（未获胜）后，除自己外分数最高的一家被扣 D 分（强制，不是策略选择；
              同分取行动顺序上最先的一家）。D 控制对手之间相互影响的通道宽度。
          c   扣分的代价：真的扣到分时（领先者分数 > 0），入账者自己再少 c·D 分（不低于 0）。
              c=0 时扣分免费；c=1 时对“旁家”来说，入账者和被扣者一共少了 2D，旁家白得好处。
          cap 掷骰总次数上限（= 骰子带长度 4096）。到上限即按当前分数排名，并记录触顶比例。
  c4    双人四子棋 5x4，共享棋盘。策略 = 搜索深度 {1..6} × 三种叶子估值权重。
  race  四人独立高斯竞速（解析计算），作为“一根轴（弯曲）”的对照。

数据：每个规则格保存逐 rep（同一条骰子带）的结果，所以所有度量都能对 rep 做 bootstrap。
  1v3 格  X1[r, i, j] = 焦点 i 面对三家 j，四个座位轮换的顺位优势之和 ×2（int8，值/8 为平均顺位优势）。
  混合阵容 XM[r, l, p] = 阵容 l 的第 p 名成员，同样口径；每个 rep 随机打乱座次后再做四个轮换，
          期望上等于对全部 24 种座次平均。
  1v3 与混合阵容用同一组骰子带（共同随机数），噪声因此大部分相消。

度量（见 analyze）：
  M[i,j] = E X1/8。把 M 的非对角元素分解成三个互相正交的部分：
    对称部分 S = (M+M^T)/2            i 对三个 j 与 j 对三个 i 不抵消（共享结束时刻等非独立性）
    梯度部分 G = s_i - s_j            一根轴（线性）
    循环部分 C = (M-M^T)/2 - G       反对称但不是梯度：弯曲（饱和）+ 真循环
  全局宽度 W² = |S|² + |C|²（= 线性实力拟合的残差）。
  单调连接 a·tanh((s_i-s_j)/b) 吸收弯曲；剩下的循环 C_link。连接后宽度² = |S|² + |C_link|²。
  多方交互：混合阵容实测 - 两两预测（Σ_j M[i,j]/3）。
  宽度剖面：按实力排序的 6 策略滑动窗口内重新做同样分解。
  去噪：所有平方量都是数据的线性投影的平方范数，用“不同 rep 之间的交叉积”（U 统计量）估计，
  对共同随机数造成的格间相关也无偏；bootstrap 对 rep 重抽样，同一 rep 自身的乘积不计入。
"""
from __future__ import annotations

import argparse
import json
import math
import time
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "full"

class one_thread_workers:
    """子进程启动前把 BLAS/OpenMP 线程数设为 1（子进程继承环境变量）。
    否则每个 numpy 进程按 24 线程预占约 0.8 GB 提交内存，16 个 worker 就是 13 GB。"""
    KEYS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")

    def __enter__(self):
        import os
        self.old = {k: os.environ.get(k) for k in self.KEYS}
        os.environ.update({k: "1" for k in self.KEYS})

    def __exit__(self, *exc):
        import os
        for k, v in self.old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


# ---------------------------------------------------------------- Pig
KS = tuple(range(6, 35, 2))
VARS = ("plain", "finish", "chase")
PIG_NAMES = tuple(f"k{k}_{v}" for k in KS for v in VARS)
CAP = 4096          # 掷骰次数上限 = 骰子带长度
TARGET = 100
OFFS = np.arange(1, 4)


def style_of(idx):
    return KS[idx // 3], idx % 3


@lru_cache(4)
def pig_tapes(reps: int, seed: int) -> np.ndarray:
    """(CAP, reps) uint8，转置存放让每一步的取数连续。前 1000 行与试跑相同。"""
    rng = np.random.default_rng([seed, 7])
    return np.ascontiguousarray(rng.integers(1, 7, size=(reps, CAP), dtype=np.uint8).T)


def pig_game(styles, tape, D, CD=0, cap=CAP):
    """逐步参考实现（只用于自检）。styles: 每座 (k, var)；返回 (各座分数, 是否触顶, 掷骰次数)。"""
    n = len(styles)
    score = [0] * n
    seat = turn = 0
    for pos in range(cap):
        die = int(tape[pos])
        if die == 1:
            turn = 0
            seat = (seat + 1) % n
            continue
        turn += die
        k, var = styles[seat]
        if var == 2:  # chase
            k = k + min(20, max(0, max(score) - score[seat]) // 3)
        if turn >= k or (var >= 1 and score[seat] + turn >= TARGET):
            score[seat] += turn
            if score[seat] >= TARGET:
                return score, False, pos + 1
            if D:
                others = [(seat + s) % n for s in range(1, n)]
                lead = max(others, key=lambda p: (score[p], -others.index(p)))
                ded = min(D, score[lead])
                if ded > 0:
                    score[lead] -= ded
                    if CD:
                        score[seat] = max(0, score[seat] - CD)
            turn = 0
            seat = (seat + 1) % n
    return score, True, cap


def pig_sim(K, VAR, rep, tapesT, D, CD, cap=CAP):
    """向量化：同时推进 G 局。K, VAR: (G,4)；rep: (G,) 骰子带行号。
    返回 (最终分数 (G,4), 触顶 (G,), 掷骰次数 (G,))。与 pig_game 逐局一致（见 selftest）。"""
    G = len(rep)
    out = np.zeros((G, 4), np.int32)
    capped = np.zeros(G, bool)
    length = np.zeros(G, np.int32)
    gid = np.arange(G)
    K = K.astype(np.int32)
    VAR = VAR.astype(np.int8)
    rep = rep.astype(np.int64)
    score = np.zeros((G, 4), np.int32)
    seat = np.zeros(G, np.int64)
    turn = np.zeros(G, np.int32)
    alive = np.ones(G, bool)
    n_alive = G
    for t in range(cap):
        n = len(gid)
        ar = np.arange(n)
        die = tapesT[t, rep].astype(np.int32)
        one = die == 1
        turn = np.where(one, 0, turn + die)
        own = score[ar, seat]
        k = K[ar, seat]
        v = VAR[ar, seat]
        k = k + (v == 2) * np.minimum(20, (score.max(1) - own) // 3)
        new = own + turn
        bank = alive & ~one & ((turn >= k) | ((v >= 1) & (new >= TARGET)))
        bi = np.flatnonzero(bank)
        score[bi, seat[bi]] = new[bi]
        win = bank & (new >= TARGET)
        if D:
            b = np.flatnonzero(bank & ~win)
            if len(b):
                sb = seat[b]
                oth = (sb[:, None] + OFFS) % 4
                os_ = score[b[:, None], oth]
                m = os_.argmax(1)          # 同分取行动顺序上最先的一家
                ab = np.arange(len(b))
                lv = os_[ab, m]
                ded = np.minimum(D, lv)
                score[b, oth[ab, m]] = lv - ded
                if CD:
                    h = ded > 0
                    hb, hs = b[h], sb[h]
                    score[hb, hs] = np.maximum(0, score[hb, hs] - CD)
        turn[bank] = 0
        seat = np.where(one | bank, (seat + 1) % 4, seat)
        fin = alive if t == cap - 1 else win
        if fin.any():
            fi = np.flatnonzero(fin)
            out[gid[fi]] = score[fi]
            length[gid[fi]] = t + 1
            if t == cap - 1:
                capped[gid[fi]] = ~win[fi]
            alive[fi] = False
            n_alive -= len(fi)
            if n_alive == 0:
                break
            if n_alive < 0.7 * n:
                keep = alive
                gid, rep, K, VAR = gid[keep], rep[keep], K[keep], VAR[keep]
                score, seat, turn = score[keep], seat[keep], turn[keep]
                alive = alive[keep]
    return out, capped, length


def adv2(score):
    """顺位优势 ×2：对每家比较的符号和，并列算 0。score (G,4) → (G,4) int8。"""
    s = score[:, :, None] - score[:, None, :]
    return np.sign(s).sum(2).astype(np.int8)


SID_K = np.array([style_of(i)[0] for i in range(len(PIG_NAMES))], np.int32)
SID_V = np.array([style_of(i)[1] for i in range(len(PIG_NAMES))], np.int8)


def pig_job(args):
    """lineups: (nl,4) 策略下标；mix_ids: None（1v3，成员 0 是焦点）或混合阵容的全局编号，
    据此生成每 rep 的座次排列（随机打乱后再做四个轮换）。
    返回 (job_id, 每成员逐 rep 结果 int8 (nl,R,4), 触顶局数, 掷骰总数, 局数)。"""
    job_id, lineups, mix_ids, R, seed, D, CD = args
    tapesT = pig_tapes(R, seed)
    lineups = np.asarray(lineups)
    nl = len(lineups)
    # 游戏索引 (l, rot, r)；seat p 坐的是“槽” (p-rot)%4，槽 q 上是成员 perm[q]
    l_ = np.repeat(np.arange(nl), 4 * R)
    rot = np.tile(np.repeat(np.arange(4), R), nl)
    r_ = np.tile(np.arange(R), 4 * nl)
    slot = (np.arange(4)[None, :] - rot[:, None]) % 4                    # (G,4)
    if mix_ids is None:
        member = slot
    else:
        perms = np.stack([mix_perms(seed, l, R) for l in mix_ids])
        member = perms[l_[:, None], r_[:, None], slot]                    # (G,4)
    sid = lineups[l_[:, None], member]
    score, capped, length = pig_sim(SID_K[sid], SID_V[sid], r_, tapesT, D, CD)
    a = adv2(score).astype(np.int64)
    flat = ((l_[:, None] * R + r_[:, None]) * 4 + member).ravel()
    res = np.bincount(flat, weights=a.ravel(), minlength=nl * R * 4).reshape(nl, R, 4)
    return job_id, res.astype(np.int8), int(capped.sum()), int(length.sum()), len(r_)


def mix_perms(seed, l, R):
    return np.argsort(np.random.default_rng([seed, 99, int(l)]).random((R, 4)), 1)


def run_pig(D, c, reps, seed, procs, n_mixed, chunk=8):
    n = len(PIG_NAMES)
    CD = round(c * D)
    assert abs(CD - c * D) < 1e-9, "c·D 必须是整数"
    pairs = [(i, j) for i in range(n) for j in range(n) if i != j]
    jobs = []
    for s in range(0, len(pairs), chunk):
        lu = [(i, j, j, j) for i, j in pairs[s:s + chunk]]
        jobs.append((("p", s), lu, None, reps, seed, D, CD))
    rng = np.random.default_rng([seed, 99])
    mixed = np.array([rng.choice(n, 4, replace=False) for _ in range(n_mixed)])
    for s in range(0, n_mixed, chunk):
        jobs.append((("m", s), mixed[s:s + chunk], list(range(s, min(s + chunk, n_mixed))), reps, seed, D, CD))
    X1 = np.zeros((reps, n, n), np.int8)
    XM = np.zeros((reps, n_mixed, 4), np.int8)
    ncap = nroll = ngame = 0
    t0 = time.time()
    with one_thread_workers(), Pool(procs) as pool:
        for done, ((kind, s), res, cp, ln, ng) in enumerate(pool.imap_unordered(pig_job, jobs), 1):
            ncap += cp; nroll += ln; ngame += ng
            if kind == "p":
                for q, (i, j) in enumerate(pairs[s:s + len(res)]):
                    X1[:, i, j] = res[q, :, 0]
            else:
                XM[:, s:s + len(res)] = res.transpose(1, 0, 2)
            if done % 40 == 0:
                print(f"  D={D} c={c}: {done}/{len(jobs)} jobs, {time.time() - t0:.0f}s", flush=True)
    meta = dict(game="pig", D=D, c=c, CD=CD, reps=reps, seed=seed, n_mixed=n_mixed, cap=CAP,
                capped_frac=ncap / ngame, mean_rolls=nroll / ngame, games=ngame,
                seconds=round(time.time() - t0, 1))
    return X1, XM, mixed, meta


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
    """返回 (i, j, 逐 rep 的 i 对 j 结果 ×8 int8)：每 rep 两种先后手各一局，胜 +0.5 负 -0.5。"""
    i, j, reps, seed = args
    global _BOARD
    if _BOARD is None:
        _BOARD = Board(5)
    g = _BOARD
    tapes = np.random.default_rng([seed, 21]).random((reps, g.w * g.h))
    vals = np.zeros(reps, np.int8)
    for r in range(reps):
        tot = 0
        for focal in range(2):
            st = [0, 0]
            for ply, u in enumerate(tapes[r]):
                p = ply % 2
                if ply < 2:
                    ch = tuple(g.moves(st[0] | st[1]))
                else:
                    ch = g.choices(st[p], st[1 - p], i if p == focal else j)
                st[p] |= ch[int(u * len(ch))]
                if g.won(st[p]):
                    tot += 1 if p == focal else -1
                    break
        vals[r] = 2 * tot      # 两局 ±1 之和 ×2；与 Pig 同口径，值/8 = 平均结果（±0.5）
    return i, j, vals


def run_c4(reps, seed, procs):
    n = len(C4_NAMES)
    jobs = [(i, j, reps, seed) for i in range(n) for j in range(n) if i < j]
    jobs.sort(key=lambda a: -(DEPTHS[a[0] // 3] + DEPTHS[a[1] // 3]))   # 慢的先跑
    X1 = np.zeros((reps, n, n), np.int8)
    t0 = time.time()
    with one_thread_workers(), Pool(procs) as pool:
        for done, (i, j, v) in enumerate(pool.imap_unordered(c4_cell, jobs), 1):
            X1[:, i, j], X1[:, j, i] = v, -v
            if done % 20 == 0:
                print(f"  c4: {done}/{len(jobs)} pairs, {time.time() - t0:.0f}s", flush=True)
    return X1, dict(game="c4", reps=reps, seed=seed, seconds=round(time.time() - t0, 1))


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
    return M, [f"mu{m:+.2f}" for m in mu]


# ---------------------------------------------------------------- 分析
class Est:
    """平方范数的无偏估计与 rep bootstrap。
    data: (R, m) 逐 rep 的格值（或 None 表示无噪声的解析矩阵 mean）。"""

    def __init__(self, data=None, mean=None, B=400, seed=0):
        self.X = data
        if data is None:
            self.m = np.asarray(mean, float)
            self.W = None
            return
        R = len(data)
        self.R = R
        self.m = data.mean(0)
        if B:
            self.W = np.random.default_rng(seed).multinomial(R, np.full(R, 1 / R), size=B).astype(np.float64)
            self.den = R * R - (self.W ** 2).sum(1)
        else:
            self.W = None

    def sq(self, P, cols=None):
        """返回 (点估计, bootstrap 数组或 None)，单位：每格均方。P: (k, len(cols)) 投影；None = 恒等。"""
        cols = slice(None) if cols is None else cols
        if self.X is None:
            v = self.m[cols] if P is None else P @ self.m[cols]
            return float(v @ v) / len(v), None
        Z = self.X[:, cols] if P is None else self.X[:, cols] @ P.T     # (R, k)
        k = Z.shape[1]
        tot = Z.sum(0)
        zz = np.einsum("rk,rk->r", Z, Z)
        R = self.R
        point = (tot @ tot - zz.sum()) / (R * R - R) / k
        if self.W is None:
            return float(point), None
        Q = self.W @ Z
        boots = ((Q ** 2).sum(1) - (self.W ** 2) @ zz) / self.den / k
        return float(point), boots


def rms(point, boots):
    f = lambda x: float(np.sqrt(max(0.0, x)))
    d = dict(v=f(point))
    if boots is not None:
        lo, hi = np.percentile(boots, [2.5, 97.5])
        d.update(lo=f(lo), hi=f(hi))
    return d


def ratio(pn, bn, pd, bd):
    d = dict(v=float(pn / pd) if pd > 0 else float("nan"))
    if bn is not None:
        r = bn / np.maximum(bd, 1e-12)
        lo, hi = np.percentile(r, [2.5, 97.5])
        d.update(lo=float(lo), hi=float(hi))
    return d


def cells_of(idx, n):
    """策略子集 idx 内所有有序对在全局格向量（行优先、去对角）中的位置，以及局部 (a,b)。"""
    idx = list(idx)
    loc = [(a, b) for a in range(len(idx)) for b in range(len(idx)) if a != b]
    glob = []
    for a, b in loc:
        i, j = idx[a], idx[b]
        glob.append(i * (n - 1) + (j if j < i else j - 1))
    return np.array(glob), loc


def projections(k, loc):
    """k 个策略的有序对上的投影：对称、反对称、梯度、居中。"""
    m = len(loc)
    pos = {p: r for r, p in enumerate(loc)}
    Tsym = np.zeros((m, m))
    for r, (a, b) in enumerate(loc):
        Tsym[r, r] += 0.5
        Tsym[r, pos[(b, a)]] += 0.5
    Xd = np.zeros((m, k))
    for r, (a, b) in enumerate(loc):
        Xd[r, a] += 1
        Xd[r, b] -= 1
    Gp = Xd @ np.linalg.pinv(Xd)
    Tanti = np.eye(m) - Tsym
    Cent = np.eye(m) - 1.0 / m
    return dict(sym=Tsym, cyc=Tanti - Gp, anti=Tanti, cent=Cent, Xd=Xd)


def to_matrix(vec, n):
    M = np.zeros((n, n))
    M[~np.eye(n, dtype=bool)] = vec
    return M


def fit_ratings(M):
    """线性实力：M[a,b] ≈ s_a - s_b 的最小二乘解（居中）= 反对称部分的行均值。"""
    A = (M - M.T) / 2
    return A.sum(1) / len(M)


def fit_link(M, s0):
    """A ≈ a·tanh((s_i-s_j)/b)：对 b 做一维搜索，内层交替求 a 与 s（高斯牛顿到收敛）。"""
    from scipy.optimize import minimize_scalar
    n = len(M)
    mask = ~np.eye(n, dtype=bool)
    A = (M - M.T) / 2

    def inner(b, s):
        s = s.copy()
        for _ in range(200):
            Dm = s[:, None] - s[None, :]
            T = np.tanh(Dm / b)
            a = np.sum(A[mask] * T[mask]) / max(1e-12, np.sum(T[mask] ** 2))
            R = (A - a * T) * mask
            dT = a / b * (1 - T ** 2) * mask
            g = (R * dT).sum(1) - (R * dT).sum(0)
            h = (dT ** 2).sum(1) + (dT ** 2).sum(0) + 1e-12
            step = g / h
            s = s + step
            s -= s.mean()
            if np.abs(step).max() < 1e-10:
                break
        Dm = s[:, None] - s[None, :]
        T = np.tanh(Dm / b)
        a = np.sum(A[mask] * T[mask]) / max(1e-12, np.sum(T[mask] ** 2))
        return float(np.sum((A - a * T)[mask] ** 2)), s, a

    grid = np.exp(np.linspace(np.log(0.03), np.log(30), 25))
    vals = [inner(b, s0)[0] for b in grid]
    k = int(np.argmin(vals))
    lo, hi = np.log(grid[max(0, k - 1)]), np.log(grid[min(len(grid) - 1, k + 1)])
    r = minimize_scalar(lambda lb: inner(np.exp(lb), s0)[0], bounds=(lo, hi), method="bounded",
                        options=dict(xatol=1e-6))
    b = float(np.exp(r.x))
    sse, s, a = inner(b, s0)
    return s, a, b


def link_jacobian(s, a, b, loc):
    """f_ab = a·tanh((s_a-s_b)/b) 对 (s, a, b) 的雅可比，行与 loc 对齐。"""
    m, n = len(loc), len(s)
    J = np.zeros((m, n + 2))
    for r, (i, j) in enumerate(loc):
        d = s[i] - s[j]
        T = np.tanh(d / b)
        dT = 1 - T * T
        J[r, i] += a / b * dT
        J[r, j] -= a / b * dT
        J[r, n] = T
        J[r, n + 1] = -a * d / b ** 2 * dT
    return J


def decompose(est, k, cols, loc):
    """在一组格上做 对称 / 循环 / 宽度 / R² / 循环占比。"""
    P = projections(k, loc)
    sym = est.sq(P["sym"], cols)
    cyc = est.sq(P["cyc"], cols)
    anti = est.sq(P["anti"], cols)
    cent = est.sq(P["cent"], cols)
    add = lambda x, y: (x[0] + y[0], None if x[1] is None else x[1] + y[1])
    wid = add(sym, cyc)
    r2 = (1 - wid[0] / cent[0], None if wid[1] is None else 1 - wid[1] / np.maximum(cent[1], 1e-12))
    out = dict(width=rms(*wid), sym=rms(*sym), cyc=rms(*cyc),
               cycle_share=ratio(cyc[0], cyc[1], anti[0], anti[1]),
               r2=dict(v=float(r2[0]), **({} if r2[1] is None else
                                          dict(zip(("lo", "hi"), map(float, np.percentile(r2[1], [2.5, 97.5])))))))
    return out, P


def analyze(names, X1=None, M=None, XM=None, lineups=None, win=6, B=400, seed=0):
    """X1: (R,n,n) 逐 rep（int8，值/8）；或 M: 解析矩阵。XM/lineups: 混合阵容。"""
    n = len(names)
    off = ~np.eye(n, dtype=bool)
    if X1 is not None:
        data = X1.reshape(len(X1), n * n)[:, off.ravel()].astype(np.float64) / 8
        est = Est(data, B=B, seed=seed)
    else:
        est = Est(mean=M[off])
    Mm = to_matrix(est.m, n)
    s = fit_ratings(Mm)
    allc, loc = cells_of(range(n), n)
    glob, P = decompose(est, n, allc, loc)
    # 单调连接：只作用在反对称部分，剩下 = 对称 + 连接后循环
    s_l, a_l, b_l = fit_link(Mm, s)
    J = link_jacobian(s_l, a_l, b_l, loc)
    PJ = P["anti"] - J @ np.linalg.pinv(J, rcond=1e-10)
    cl = est.sq(PJ, allc)
    sym = est.sq(P["sym"], allc)
    lw = (cl[0] + sym[0], None if cl[1] is None else cl[1] + sym[1])
    link = dict(width=rms(*lw), cyc=rms(*cl), a=float(a_l), b=float(b_l),
                slope_at_0=float(a_l / b_l), saturation=float(a_l))
    # 宽度剖面
    order = np.argsort(s)
    prof = []
    for st in range(0, n - win + 1):
        idx = sorted(order[st:st + win])
        cols, lc = cells_of(idx, n)
        d, _ = decompose(est, win, cols, lc)
        prof.append(dict(start_rank=st, center=float(np.mean(s[idx])), members=[names[q] for q in idx], **d))
    res = dict(global_=glob, link=link, spread=float(s.max() - s.min()),
               ratings={names[q]: float(s[q]) for q in range(n)}, profile=prof)
    if XM is not None:
        res["multiway"], res["multiway_profile"] = multiway(est, XM, lineups, n, s, order, win, names)
    return res


def multiway(est, XM, lineups, n, s, order, win, names):
    """混合阵容实测 - 两两预测；逐 rep 线性，用同一套无偏估计。
    两种两两预测：
      M  预测 = Σ_j M[i,j]/3（用户原定义：1v3 实测能解释的都算两两）
      A  预测 = Σ_j A[i,j]/3，A = (M-M^T)/2（两两且零和的模型；1v3 的对称部分也算作多方效应）"""
    R, L, _ = XM.shape
    pos = lambda i, j: i * (n - 1) + (j if j < i else j - 1)
    base = XM.astype(np.float64) / 8
    dM, dA = base.copy(), base
    focal = np.zeros((L, 4), int)
    for l, lu in enumerate(lineups):
        for p in range(4):
            focal[l, p] = lu[p]
            for q in range(4):
                if q != p:
                    xij, xji = est.X[:, pos(lu[p], lu[q])], est.X[:, pos(lu[q], lu[p])]
                    dM[:, l, p] -= xij / 3
                    dA[:, l, p] -= (xij - xji) / 6
    fl = focal.ravel()
    out, prof = {}, []
    windows = [set(order[st:st + win].tolist()) for st in range(0, n - win + 1)]
    wcols = [np.flatnonzero([f in idx for f in fl]) for idx in windows]
    for key, d in (("M", dM), ("A", dA)):
        D = d.reshape(R, L * 4)
        sub = Est.__new__(Est)
        sub.X, sub.m, sub.R, sub.W = D, D.mean(0), R, est.W
        sub.den = est.den if est.W is not None else None
        out[key] = dict(width=rms(*sub.sq(None)), mean_diff=float(D.mean()))
        for st, (idx, cols) in enumerate(zip(windows, wcols)):
            if key == "M":
                prof.append(dict(start_rank=st, center=float(np.mean(s[list(idx)])), n_entries=int(len(cols))))
            prof[st]["width_" + key] = rms(*sub.sq(None, cols))
        del D, sub
    return dict(width=out["M"]["width"], mean_diff=out["M"]["mean_diff"], A=out["A"], n_lineups=L), prof


# ---------------------------------------------------------------- 最优策略是否依赖阵容（G）
def g_stat(F, idxA, idxB):
    """F: (R, T, n) 逐 rep 结果。半份 A 上选每个对手组合的最优应对与“一个固定的最优策略”，半份 B 上评估。
    返回 (知道阵容的收益 G, 不同最优应对的个数, 在 A 上最优应对 ≠ 固定最优的比例)。"""
    A, Bm = F[idxA].mean(0), F[idxB].mean(0)            # (T, n)
    br = A.argmax(1)
    fix = A.mean(0).argmax()
    t = np.arange(len(br))
    return float(np.mean(Bm[t, br] - Bm[t, fix])), len(set(br.tolist())), float(np.mean(br != fix))


def g_analysis(F, splits=8, blocks=10, seed=0, B=None):
    """交叉验证的 G：多次随机对半拆分取平均。区间用对 rep 分块的刀切法（不重复抽同一 rep，
    避免同一局同时落进选择与评估两半）。同时给样本内（偏高）的上界。"""
    R = F.shape[0]
    rng = np.random.default_rng(seed)

    def cv(Fx):
        vals = []
        for _ in range(splits):
            p = rng.permutation(len(Fx))
            h = len(Fx) // 2
            a, b = p[:h], p[h:]
            vals.append((g_stat(Fx, a, b)[0] + g_stat(Fx, b, a)[0]) / 2)
        return float(np.mean(vals))

    point = cv(F)
    blk = np.array_split(rng.permutation(R), blocks)
    jk = np.array([cv(F[np.setdiff1d(np.arange(R), b)]) for b in blk])
    se = float(np.sqrt((blocks - 1) / blocks * np.sum((jk - jk.mean()) ** 2)))
    Mn = F.mean(0)
    insample = float(np.mean(Mn.max(1) - Mn[:, Mn.mean(0).argmax()]))
    br = Mn.argmax(1)
    fix = int(Mn.mean(0).argmax())
    return dict(G_cv=dict(v=point, lo=point - 1.96 * se, hi=point + 1.96 * se, se=se), G_insample=insample,
                n_distinct_br=len(set(br.tolist())), frac_br_differs=float(np.mean(br != fix)), fixed_best=fix)


def homogeneous_F(X1):
    """1v3 数据改写成 F[r, j, i] = i 面对三家 j（i=j 时按对称取 0）。"""
    F = X1.transpose(0, 2, 1).astype(np.float64) / 8
    return F


def cmd_g(a):
    out = {}
    for path in sorted((OUT / "raw").glob("*.npz")):
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        names = PIG_NAMES if meta["game"] == "pig" else C4_NAMES
        ana = json.loads((OUT / "ana" / f"{path.stem}.json").read_text(encoding="utf-8"))
        s = np.array([ana["ratings"][nm] for nm in names])
        order = np.argsort(s)
        n = len(names)
        F = homogeneous_F(z["X1"])
        r = {}
        thirds = dict(all=order, bottom=order[:n // 3], middle=order[n // 3:2 * n // 3], top=order[2 * n // 3:])
        for st, js in thirds.items():
            g = g_analysis(F[:, js, :], B=a.boot)
            g["fixed_best"] = names[g["fixed_best"]]
            r[st] = g
        res = dict(meta=meta, homogeneous=r)
        bp = OUT / "raw_br" / f"br_{path.stem}.npz"
        if bp.exists():
            zb = np.load(bp)
            Fb = zb["F"].astype(np.float64) / 8
            lab = zb["strata"]
            mb = json.loads(str(zb["meta"]))
            rb = {}
            for k, st in enumerate(mb["strata"]):
                g = g_analysis(Fb[:, lab == k, :], B=a.boot)
                g["fixed_best"] = names[g["fixed_best"]]
                rb[st] = g
            res["mixed_fields"] = rb
            res["br_meta"] = mb
        out[path.stem] = res
        print(path.stem, json.dumps({k: round(v["G_cv"]["v"], 4) for k, v in r.items()}),
              json.dumps({k: round(v["G_cv"]["v"], 4) for k, v in res.get("mixed_fields", {}).items()}), flush=True)
    (OUT / "g.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


# ---------------------------------------------------------------- 自检
def selftest(n_games=3000, seed=5):
    rng = np.random.default_rng(seed)
    R = 200
    tapesT = pig_tapes(R, 20261218)
    for D, CD in ((0, 0), (5, 0), (4, 2), (8, 8), (8, 0), (15, 0)):
        sid = rng.integers(0, len(PIG_NAMES), size=(n_games, 4))
        rep = rng.integers(0, R, size=n_games)
        cap = 600 if D == 15 else CAP      # D=15 时用小上限，专门检验触顶路径
        sc, cp, ln = pig_sim(SID_K[sid], SID_V[sid], rep, tapesT, D, CD, cap)
        bad = 0
        for g in range(n_games):
            ref, rc, rl = pig_game([style_of(int(x)) for x in sid[g]], tapesT[:, rep[g]], D, CD, cap)
            bad += (list(sc[g]) != ref) or (rc != cp[g]) or (rl != ln[g])
        print(f"selftest D={D} CD={CD}: mismatches {bad}/{n_games}, capped {cp.mean():.3f}, mean rolls {ln.mean():.0f}")
        assert bad == 0
    # 估计量：在已知真值的合成数据上检查无偏性（格间强相关噪声）
    n, R = 8, 4000
    truth = rng.normal(size=(n, n)) * 0.05 + np.subtract.outer(np.arange(n), np.arange(n)) * 0.1
    off = ~np.eye(n, dtype=bool)
    common = rng.normal(size=(R, 1)) * 0.6
    data = truth[off][None, :] + common + rng.normal(size=(R, n * (n - 1))) * 0.8
    allc, loc = cells_of(range(n), n)
    P = projections(n, loc)
    est = Est(data, B=200, seed=1)
    tv = P["sym"] @ truth[off] + P["cyc"] @ truth[off]
    pt, bs = est.sq(P["sym"] + P["cyc"])
    print(f"selftest estimator: truth width² {tv @ tv / len(tv):.5f}, U-stat {pt:.5f}, "
          f"boot 95% [{np.percentile(bs, 2.5):.5f}, {np.percentile(bs, 97.5):.5f}], "
          f"naive |Pm|² {np.sum((P['sym'] @ est.m + P['cyc'] @ est.m) ** 2) / len(tv):.5f}")


# ---------------------------------------------------------------- 运行
GRID = [(0, 0.0)] + [(D, c) for D in (2, 4, 6, 8) for c in (0.0, 0.5, 1.0)]


def tag_of(D, c):
    return f"pig_D{D}_c{c:g}"


def save_raw(path, **kw):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **kw)


def cmd_pig(a):
    for D, c in ([(a.D, a.c)] if not a.grid else GRID):
        path = OUT / "raw" / f"{tag_of(D, c)}.npz"
        if path.exists() and not a.force:
            print("skip", path.name)
            continue
        X1, XM, mixed, meta = run_pig(D, c, a.reps, a.seed, a.procs, a.mixed)
        save_raw(path, X1=X1, XM=XM, lineups=mixed, meta=json.dumps(meta))
        print(tag_of(D, c), json.dumps(meta), flush=True)


def cmd_c4(a):
    path = OUT / "raw" / "c4.npz"
    lock = OUT / "raw" / "c4.running"
    if (path.exists() or lock.exists()) and not a.force:
        print("skip c4 (exists or running)")
        return
    lock.parent.mkdir(parents=True, exist_ok=True)
    lock.write_text("running")
    try:
        X1, meta = run_c4(a.reps, a.seed, a.procs)
        save_raw(path, X1=X1, meta=json.dumps(meta))
        print("c4", json.dumps(meta))
    finally:
        lock.unlink(missing_ok=True)


def cmd_analyze(a):
    """逐格分析并缓存到 results/full/ana/；原始数据比缓存新时重算。最后合并成 analysis.json。"""
    res = {}
    M, names = race_matrix()
    res["race"] = dict(meta=dict(game="race"), **analyze(names, M=M))
    cache = OUT / "ana"
    cache.mkdir(parents=True, exist_ok=True)
    for path in sorted((OUT / "raw").glob("*.npz")):
        cp = cache / f"{path.stem}.json"
        if cp.exists() and cp.stat().st_mtime > path.stat().st_mtime and not a.force:
            res[path.stem] = json.loads(cp.read_text(encoding="utf-8"))
            continue
        z = np.load(path)
        meta = json.loads(str(z["meta"]))
        t0 = time.time()
        if meta["game"] == "pig":
            r = analyze(PIG_NAMES, X1=z["X1"], XM=z["XM"], lineups=z["lineups"], B=a.boot)
        else:
            r = analyze(C4_NAMES, X1=z["X1"], B=a.boot)
        res[path.stem] = dict(meta=meta, **r)
        cp.write_text(json.dumps(res[path.stem], ensure_ascii=False), encoding="utf-8")
        print(path.stem, f"{time.time() - t0:.0f}s", flush=True)
    (OUT / "analysis.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("pig")
    p.add_argument("--D", type=int, default=0)
    p.add_argument("--c", type=float, default=0.0)
    p.add_argument("--grid", action="store_true")
    p.add_argument("--reps", type=int, default=5000)
    p.add_argument("--mixed", type=int, default=1000)
    p.add_argument("--force", action="store_true")
    q = sp.add_parser("c4")
    q.add_argument("--reps", type=int, default=1000)
    q.add_argument("--force", action="store_true")
    for x in (p, q):
        x.add_argument("--seed", type=int, default=20261218)
        x.add_argument("--procs", type=int, default=16)
    r = sp.add_parser("analyze")
    r.add_argument("--boot", type=int, default=400)
    r.add_argument("--force", action="store_true")
    g = sp.add_parser("g")
    g.add_argument("--boot", type=int, default=200)
    sp.add_parser("selftest")
    a = ap.parse_args()
    {"pig": cmd_pig, "c4": cmd_c4, "analyze": cmd_analyze, "g": cmd_g, "selftest": lambda _: selftest()}[a.cmd](a)


if __name__ == "__main__":
    main()
