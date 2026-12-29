"""v11 抽象竞速游戏：可以精确求解的 n 人竞速，每条规则概念是一个显式旋钮。

状态：各家进度 p_i ∈ {0..N}，第 t 步（t = 0..T-1，T = n·R）轮到 s = t mod n。
动作（相对编号）：
  0 SAFE    以概率 ps 前进 1。
  1 RISK    以概率 pr 前进 r；否则自己后退 b（不低于 0），并且以概率 qd 把 g 格送给
            “除自己外进度最高的一家”（并列取行动顺序上最先的一家）。qd 对应放铳。
  2.. ATTACK 对下家 k（k = 1..n-1）：目标后退 D，自己再付 c（都不低于 0）。只在 D>0 时存在。
结束：
  end='first'    有人到达 N 立即结束（共享终点）；到第 T 步仍无人到达，按当时进度排名。
  end='horizon'  进度在 N 封顶，固定打满 T 步后按进度排名（各自推进、没有共享终点）。
收益：按名次计分 u（零均值），并列平分所占名次的计分。

策略是不依赖座位的表 π[τ-1, g, a]：τ = T - t 为剩余步数，g 是以行动者为首、按行动顺序
排列的相对进度的编号。（τ, g）完全决定后面的博弈，所以任何座位都可以用同一张表。

精确计算（GPU 逆向归纳）：
  evaluate(seats)         各座位的期望收益（seats 为每个座位用哪个策略）。
  focal_q(tables)         固定相对顺序的三家对手，焦点在各座位上的动作价值 Q，
                          由此得到最优应对（argmax）、量化响应（softmax）等。
"""
from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def rank_utility(n: int, theta: float = 0.0) -> np.ndarray:
    """名次计分族（与 v9 同一构造）：θ<0 向赢家通吃，θ>0 向只罚末位，θ=0 等距。
    缩放到与等距计分 (1, ..., -1) 相同的范数。θ 取值 [-3, 3]。"""
    lin = np.linspace(1.0, -1.0, n)
    W = np.full(n, -1.0); W[0] = n - 1.0
    F = np.full(n, 1.0); F[-1] = -(n - 1.0)
    unit = lambda v: v / np.linalg.norm(v)
    t = abs(theta) / 3.0
    other = W if theta < 0 else F
    u = (1 - t) * unit(lin) + t * unit(other)
    u = u - u.mean()
    return u / np.linalg.norm(u) * np.linalg.norm(lin)


@dataclass
class Rules:
    n: int = 4
    N: int = 8
    R: int = 24
    ps: float = 0.5
    r: int = 3
    pr: float | None = None      # None：与 SAFE 等均值（b 计入）
    b: int = 0
    qd: float = 0.0
    g: int = 0
    D: int = 0
    c: int = 0
    end: str = "first"
    theta: float = 0.0
    steal: bool = False          # True：打掉的 D 归出手者（好处私有）；False：凭空消失（好处由所有非目标分享）
    target: str = "any"          # any: 任选一家打；leader: 只能打领先的对手；forced: 每次前进强制扣领先者（Pig 式）

    def resolved_pr(self):
        if self.pr is not None:
            return self.pr
        # 等均值：pr·r - (1-pr)·b = ps  →  pr = (ps + b) / (r + b)
        return (self.ps + self.b) / (self.r + self.b)

    def tag(self):
        d = asdict(self)
        d["pr"] = round(self.resolved_pr(), 4)
        return d


class Race:
    def __init__(self, rules: Rules, dev=DEV):
        self.ru = rules
        self.dev = dev
        n, N = rules.n, rules.N
        self.n, self.N = n, N
        self.B = B = N + 1
        self.S = S = B ** n
        self.T = rules.n * rules.R
        if rules.D > 0 and rules.target == "any":
            self.A = 2 + (n - 1)
        elif rules.D > 0 and rules.target == "leader":
            self.A = 3
        else:
            self.A = 2
        self.u = rank_utility(n, rules.theta)
        P = np.stack(np.unravel_index(np.arange(S), (B,) * n, order="F"), 1)  # (S,n) p_i = digit i
        self.P = P
        self.pow = B ** np.arange(n)
        self.relidx = [((P[:, [(s + k) % n for k in range(n)]]) @ self.pow) for s in range(n)]
        self.Urank = self._rank_util(P)                                      # (S,n)
        self._build_outcomes()
        self._to_dev()

    # ---------------------------------------------------------------- 规则
    def _rank_util(self, P):
        S, n = P.shape
        u = self.u
        cum = np.concatenate([[0.0], np.cumsum(u)])
        U = np.zeros((S, n))
        for i in range(n):
            gt = (P > P[:, [i]]).sum(1)
            eq = (P == P[:, [i]]).sum(1)          # 含自己
            U[:, i] = (cum[gt + eq] - cum[gt]) / eq
        return U

    def _apply(self, P, deltas):
        """deltas: (S,n) 增量；封顶 N、不低于 0。返回新状态与终局标记。"""
        Q = np.clip(P + deltas, 0, self.N)
        if self.ru.end == "first":
            term = (Q == self.N).any(1) & ~(P == self.N).any(1)
        else:
            term = np.zeros(len(P), bool)
        return Q @ self.pow, term

    def _leader(self, P, s):
        """除 s 外进度最高的一家，并列取行动顺序上最先的一家。"""
        n = self.n
        others = [(s + k) % n for k in range(1, n)]
        key = np.stack([P[:, j] * n + (n - 1 - k) for k, j in enumerate(others)], 1)
        return np.array(others)[key.argmax(1)]

    def _adv(self, P, s, step):
        """行动者 s 前进 step；forced 模式下未到终点时扣领先者 D、自己付 c。"""
        S, n, ru = len(P), self.n, self.ru
        d = np.zeros((S, n), int); d[:, s] = step
        nx, tm = self._apply(P, d)
        if ru.D > 0 and ru.target == "forced" and step > 0:
            lead = self._leader(P, s)
            d2 = d.copy(); d2[np.arange(S), lead] -= ru.D; d2[:, s] -= ru.c
            nx2, _ = self._apply(P, d2)
            nx = np.where(tm, nx, nx2)
        return nx, tm

    def _build_outcomes(self):
        ru, n, P, S = self.ru, self.n, self.P, self.S
        pr = ru.resolved_pr()
        self.outcomes = []   # [s][a] = list of (prob, nxt(S,), term(S,))
        for s in range(n):
            acts = []
            # SAFE
            o = [(ru.ps, *self._adv(P, s, 1))]
            if ru.ps < 1:
                o.append((1 - ru.ps, *self._apply(P, np.zeros((S, n), int))))
            acts.append(o)
            # RISK
            o = [(pr, *self._adv(P, s, ru.r))]
            fail = np.zeros((S, n), int); fail[:, s] = -ru.b
            if ru.qd > 0 and ru.g > 0:
                lead = self._leader(P, s)
                deal = fail.copy(); deal[np.arange(S), lead] += ru.g
                o.append(((1 - pr) * (1 - ru.qd), *self._apply(P, fail)))
                o.append(((1 - pr) * ru.qd, *self._apply(P, deal)))
            else:
                o.append((1 - pr, *self._apply(P, fail)))
            acts.append(o)
            # ATTACK
            if ru.D > 0 and ru.target == "leader":
                lead = self._leader(P, s)
                d = np.zeros((S, n), int); d[np.arange(S), lead] = -ru.D; d[:, s] -= ru.c
                if ru.steal:   # 实际扣到多少就得多少
                    d[:, s] += np.minimum(ru.D, P[np.arange(S), lead])
                acts.append([(1.0, *self._apply(P, d))])
            if ru.D > 0 and ru.target == "any":
                for k in range(1, n):
                    tgt = (s + k) % n
                    d = np.zeros((S, n), int); d[:, tgt] = -ru.D; d[:, s] = -ru.c
                    acts.append([(1.0, *self._apply(P, d))])
            self.outcomes.append(acts)

    def _to_dev(self):
        dev, S = self.dev, self.S
        self.relidx_t = [torch.as_tensor(r, device=dev) for r in self.relidx]
        self.Urank_t = torch.as_tensor(self.Urank, dtype=torch.float32, device=dev)
        self.out_t = []
        for s in range(self.n):
            acts = []
            for o in self.outcomes[s]:
                acts.append([((float(p) if np.ndim(p) == 0 else torch.as_tensor(np.asarray(p, np.float32), device=dev)),
                              torch.as_tensor(np.where(tm, S + nx, nx), device=dev))
                             for p, nx, tm in o if np.any(np.asarray(p) > 0)])
            self.out_t.append(acts)
        # 终局之后的“状态”：S..2S-1 存放按名次结算的收益
        self.start = 0

    # ---------------------------------------------------------------- 策略
    def const_policy(self, probs):
        """在所有状态都用同一组动作概率的策略。"""
        p = torch.as_tensor(np.asarray(probs, np.float32), device=self.dev)
        return p.view(1, 1, -1).expand(self.T, self.S, self.A).to(torch.float16).contiguous()

    def onehot(self, act):
        """act: (T,S) 整数动作 → 策略表。"""
        out = torch.zeros(tuple(act.shape) + (self.A,), dtype=torch.float16, device=act.device)
        out.scatter_(-1, act.long().unsqueeze(-1), 1.0)
        return out

    # ---------------------------------------------------------------- 逆向归纳
    def _step_values(self, ext, s):
        """ext: (L,2S,n)；返回每个动作的 Q: list of (L,S,n)。"""
        Qs = []
        for o in self.out_t[s]:
            q = None
            for p, nx in o:
                v = ext[:, nx] * (p if isinstance(p, float) else p[None, :, None])
                q = v if q is None else q + v
            Qs.append(q)
        return Qs

    def _new_ext(self, L):
        ext = torch.empty((L, 2 * self.S, self.n), dtype=torch.float32, device=self.dev)
        ext[:, self.S:] = self.Urank_t
        ext[:, :self.S] = self.Urank_t   # 第 T 步：按进度结算
        return ext

    @torch.no_grad()
    def evaluate(self, bank, seats, batch=512):
        """bank: (K,T,S,A) half；seats: (L,n) 每个座位的策略编号。返回 (L,n) 期望收益。"""
        seats = torch.as_tensor(np.asarray(seats), device=self.dev, dtype=torch.long)
        out = []
        for i in range(0, len(seats), batch):
            out.append(self._evaluate(bank, seats[i:i + batch]))
        return torch.cat(out).cpu().numpy()

    def _evaluate(self, bank, seats):
        L, S, T, n = len(seats), self.S, self.T, self.n
        ext = self._new_ext(L)
        for t in range(T - 1, -1, -1):
            s = t % n
            tau = T - t
            probs = bank[seats[:, s], tau - 1][:, self.relidx_t[s]].float()
            probs = probs / probs.sum(-1, keepdim=True)   # (L,S,A)
            Qs = self._step_values(ext, s)
            V = None
            for a, q in enumerate(Qs):
                v = q * probs[:, :, a:a + 1]
                V = v if V is None else V + v
            ext[:, :S] = V
        return ext[:, self.start].clone()

    @torch.no_grad()
    def focal_q(self, bank, tables, batch=64, want_q=True):
        """tables: (L,n-1) 相对顺序的对手（下家、对家、上家…）的策略编号。
        焦点按最优应对行动。返回 (Q 表 (L,T,S,A) half 或 None, 最优应对价值 (L,) 焦点各座位平均,
        最优动作表 (L,T,S) int8)。"""
        tables = np.asarray(tables)
        Qall, Vall, Aall = [], [], []
        for i in range(0, len(tables), batch):
            Q, V, Ac = self._focal_q(bank, torch.as_tensor(tables[i:i + batch], device=self.dev,
                                                           dtype=torch.long), want_q)
            Qall.append(Q); Vall.append(V); Aall.append(Ac)
        Q = torch.cat(Qall) if want_q else None
        return Q, torch.cat(Vall).cpu().numpy(), torch.cat(Aall)

    def _focal_q(self, bank, tables, want_q):
        L, S, T, n, A = len(tables), self.S, self.T, self.n, self.A
        Qtab = torch.zeros((L, T, S, A), dtype=torch.float32, device=self.dev) if want_q else None
        Act = torch.zeros((L, T, S), dtype=torch.int8, device=self.dev)
        Vs = torch.zeros(L, device=self.dev)
        for s0 in range(n):
            ext = self._new_ext(L)
            for t in range(T - 1, -1, -1):
                s = t % n
                tau = T - t
                Qs = self._step_values(ext, s)
                if s == s0:
                    Qf = torch.stack([q[:, :, s0] for q in Qs], -1)          # (L,S,A)
                    a = Qf.argmax(-1)                                         # (L,S)
                    stackQ = torch.stack(Qs, 2)                               # (L,S,A,n)
                    V = torch.gather(stackQ, 2, a[:, :, None, None].expand(L, S, 1, n))[:, :, 0]
                    rel = self.relidx_t[s0]
                    Act[:, tau - 1, rel] = a.to(torch.int8)
                    if want_q:
                        Qtab[:, tau - 1, rel] = Qf
                else:
                    k = (s - s0) % n                       # 对手在焦点之后第 k 家
                    probs = bank[tables[:, k - 1], tau - 1][:, self.relidx_t[s]].float()
                    probs = probs / probs.sum(-1, keepdim=True)
                    V = None
                    for a_, q in enumerate(Qs):
                        v = q * probs[:, :, a_:a_ + 1]
                        V = v if V is None else V + v
                ext[:, :S] = V
            Vs += ext[:, self.start, s0]
        return Qtab, Vs / n, Act

    @torch.no_grad()
    def occupancy(self, bank, seats):
        """前向：每一步行动之前处于各状态的概率。seats: (L,n)。返回 (L,T,S) float32。
        终局之后不再计入。"""
        seats = torch.as_tensor(np.asarray(seats), device=self.dev, dtype=torch.long)
        L, S, T, n = len(seats), self.S, self.T, self.n
        occ = torch.zeros((L, T, S), device=self.dev)
        d = torch.zeros((L, 2 * S), device=self.dev)
        d[:, self.start] = 1.0
        for t in range(T):
            s = t % n
            tau = T - t
            occ[:, t] = d[:, :S]
            probs = bank[seats[:, s], tau - 1][:, self.relidx_t[s]].float()
            probs = probs / probs.sum(-1, keepdim=True)   # (L,S,A)
            nd = torch.zeros((L, 2 * S), device=self.dev)
            for a, o in enumerate(self.out_t[s]):
                w = d[:, :S] * probs[:, :, a]
                for p, nx in o:
                    nd.index_add_(1, nx, w * p)
            d = nd
        return occ

    # ---------------------------------------------------------------- 便捷
    def focal_values(self, bank, pairs, batch=512):
        """pairs: (L, n) = (焦点, 下家, 对家, 上家…) 的策略编号。返回焦点在各座位平均的收益 (L,)。"""
        pairs = np.asarray(pairs)
        L, n = len(pairs), self.n
        seats = np.zeros((L * n, n), int)
        for s in range(n):
            for k in range(n):
                seats[np.arange(L) * n + s, (s + k) % n] = pairs[:, k]
        U = self.evaluate(bank, seats, batch)
        foc = U[np.arange(L * n), np.tile(np.arange(n), L)]
        return foc.reshape(L, n).mean(1)


# ---------------------------------------------------------------- 蒙特卡洛参照
def simulate(game: Race, pols, games=20000, seed=0):
    """逐局模拟（numpy），pols: 每个座位的策略表（numpy (T,S,A) float）。返回各座位平均收益。"""
    rng = np.random.default_rng(seed)
    n, T, N = game.n, game.T, game.N
    tot = np.zeros(n)
    for _ in range(games):
        p = np.zeros(n, int)
        done = False
        for t in range(T):
            s = t % n
            tau = T - t
            f = int(p @ game.pow)
            g = int(game.relidx[s][f])
            pa = pols[s][tau - 1, g].astype(np.float64)
            a = rng.choice(game.A, p=pa / pa.sum())
            outs = game.outcomes[s][a]
            probs = np.array([o[0] if np.ndim(o[0]) == 0 else o[0][f] for o in outs])
            o = outs[rng.choice(len(outs), p=probs / probs.sum())]
            nx, tm = int(o[1][f]), bool(o[2][f])
            p = game.P[nx].copy()
            if tm:
                done = True
                break
        tot += game.Urank[int(p @ game.pow)]
    return tot / games
