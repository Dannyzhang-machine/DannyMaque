"""n 人 Kuhn 扑克（一轮下注），精确求值与信息集最优应对，检验“混合均衡 → G 一阶”。

规则：C 张不同的牌发给 n 人，各付底注 1。按位置 0..n-1 依次行动：无人下注时可 过牌/下注（下注额 B，
另付手续费 fee，烧掉）；有人下注后，其余玩家（先下家后已过牌者）依次 弃牌/跟注。未弃牌者比大小。
收益 = 筹码净得 - 全桌平均（零和化）。
信号规则：elig = e 时只有牌 ≥ e 才能下注（诚实信号）；e=1 为自由下注（可以诈唬）。
策略：pol[node, card] = 选“进攻”（下注或跟注）的概率；node 由公开历史决定，含行动者位置，所以与座位无关。
"""
from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


@dataclass
class KRules:
    n: int = 4
    C: int = 6
    B: float = 1.0
    fee: float = 0.0
    elig: int = 1

    def tag(self):
        return asdict(self)


class Kuhn:
    def __init__(self, ru: KRules):
        self.ru = ru
        n, C = ru.n, ru.C
        self.n, self.C = n, C
        self.deals = np.array(list(itertools.permutations(range(1, C + 1), n)))     # (M, n)
        self.M = len(self.deals)
        self.nodes = []        # 决策节点：dict(pos, bet_phase, kids=[...])
        self.root = self._build((), None, list(range(n)))
        self.K = len(self.nodes)
        self.bet_node = np.array([nd["phase1"] for nd in self.nodes])

    # ---------------------------------------------------------------- 博弈树
    def _build(self, hist, bettor, queue):
        n = self.n
        if not queue:
            return ("leaf", self._payoff(hist, bettor))
        pos, rest = queue[0], queue[1:]
        nid = len(self.nodes)
        nd = dict(pos=pos, phase1=bettor is None, hist=hist)
        self.nodes.append(nd)
        if bettor is None:
            k0 = self._build(hist + ((pos, 0),), None, rest)
            order = list(range(pos + 1, n)) + list(range(0, pos))
            k1 = self._build(hist + ((pos, 1),), pos, order)
        else:
            k0 = self._build(hist + ((pos, 0),), bettor, rest)
            k1 = self._build(hist + ((pos, 1),), bettor, rest)
        nd["kids"] = (k0, k1)
        return ("node", nid)

    def _payoff(self, hist, bettor):
        n, ru, D = self.n, self.ru, self.deals
        contrib = np.ones(n)
        active = np.ones(n, bool)
        if bettor is not None:
            contrib[bettor] += ru.B + ru.fee
            seen_bet = False
            for pos, a in hist:
                if pos == bettor and a == 1 and not seen_bet:
                    seen_bet = True
                    continue
                if seen_bet:
                    if a == 1:
                        contrib[pos] += ru.B
                    else:
                        active[pos] = False
        pot = n + (contrib - 1).sum() - (ru.fee if bettor is not None else 0.0)
        cards = np.where(active[None, :], D, -1)
        win = cards.argmax(1)
        pay = -np.tile(contrib, (self.M, 1))
        pay[np.arange(self.M), win] += pot
        return pay - pay.mean(1, keepdims=True)          # (M, n) 零和化

    # ---------------------------------------------------------------- 策略
    def project(self, pol):
        """下注资格：牌 < elig 时下注概率为 0。pol: (..., K, C)。"""
        pol = pol.copy()
        if self.ru.elig > 1:
            pol[..., self.bet_node, :self.ru.elig - 1] = 0.0
        return pol

    def const(self, p_bet, p_call):
        pol = np.where(self.bet_node[:, None], p_bet, p_call) * np.ones((self.K, self.C))
        return self.project(pol)

    def _p(self, bank, seats_pos, nid):
        """seats_pos: (L,) 该位置的策略编号；返回 (L, M) 进攻概率。"""
        pos = self.nodes[nid]["pos"]
        return bank[seats_pos, nid][:, self.deals[:, pos] - 1]

    # ---------------------------------------------------------------- 求值
    def evaluate(self, bank, seats):
        """seats: (L, n)。返回 (L, n) 期望收益。"""
        seats = np.asarray(seats)

        def val(node):
            if node[0] == "leaf":
                return node[1][None]                       # (1, M, n)
            nid = node[1]
            nd = self.nodes[nid]
            p = self._p(bank, seats[:, nd["pos"]], nid)[:, :, None]
            return (1 - p) * val(nd["kids"][0]) + p * val(nd["kids"][1])
        return val(self.root).mean(1)

    def focal_values(self, bank, rows):
        """rows: (L, n) = (焦点, 下家, …)。焦点各位置平均。"""
        rows = np.asarray(rows)
        L, n = len(rows), self.n
        seats = np.zeros((L * n, n), int)
        for s in range(n):
            for k in range(n):
                seats[np.arange(L) * n + s, (s + k) % n] = rows[:, k]
        U = self.evaluate(bank, seats)
        return U[np.arange(L * n), np.tile(np.arange(n), L)].reshape(L, n).mean(1)

    def best_response(self, bank, tables):
        """tables: (L, n-1) 相对顺序的对手。返回 BR 策略 (L,K,C)、价值 (L,)、
        条件动作价值 Q (L,K,C,2)、决策访问权重 W (L,K,C)。"""
        tables = np.asarray(tables)
        L, n, K, C, M = len(tables), self.n, self.K, self.C, self.M
        br = np.zeros((L, K, C))
        Q = np.zeros((L, K, C, 2))
        Wq = np.zeros((L, K, C))
        V = np.zeros(L)
        elig = self.ru.elig
        for s0 in range(n):
            seats = np.zeros((L, n), int)
            for k in range(1, n):
                seats[:, (s0 + k) % n] = tables[:, k - 1]
            card0 = self.deals[:, s0] - 1

            def val(node, reach):
                if node[0] == "leaf":
                    return np.broadcast_to(node[1][None, :, s0], (L, M))
                nid = node[1]
                nd = self.nodes[nid]
                if nd["pos"] != s0:
                    p = self._p(bank, seats[:, nd["pos"]], nid)
                    return (1 - p) * val(nd["kids"][0], reach * (1 - p)) + p * val(nd["kids"][1], reach * p)
                v0 = val(nd["kids"][0], reach)
                v1 = val(nd["kids"][1], reach)
                out = np.empty((L, M))
                for c in range(C):
                    m = card0 == c
                    w = reach[:, m]
                    tot = w.sum(1) + 1e-300
                    q0 = (w * v0[:, m]).sum(1) / tot
                    q1 = (w * v1[:, m]).sum(1) / tot
                    if nd["phase1"] and c + 1 < elig:
                        q1 = np.full(L, -np.inf)
                    a = (q1 > q0 + 1e-12).astype(float)
                    br[:, nid, c] = a
                    Q[:, nid, c, 0] = q0
                    Q[:, nid, c, 1] = q1 if not (nd["phase1"] and c + 1 < elig) else q0 - 1e9
                    out[:, m] = np.where(a[:, None] > 0, v1[:, m], v0[:, m])
                return out
            V += val(self.root, np.ones((L, M))).mean(1)
            # 焦点访问权重：在 BR 下到达各焦点信息集的概率
            def occ(node, reach):
                if node[0] == "leaf":
                    return
                nid = node[1]
                nd = self.nodes[nid]
                if nd["pos"] != s0:
                    p = self._p(bank, seats[:, nd["pos"]], nid)
                    occ(nd["kids"][0], reach * (1 - p)); occ(nd["kids"][1], reach * p)
                    return
                for c in range(C):
                    m = card0 == c
                    Wq[:, nid, c] += reach[:, m].sum(1) / M
                a = br[:, nid, :][:, card0]
                occ(nd["kids"][0], reach * (1 - a)); occ(nd["kids"][1], reach * a)
            occ(self.root, np.ones((L, M)))
        return br, V / n, Q, Wq


# ---------------------------------------------------------------- 群体与度量
def gen_pool(k: Kuhn, iters=10, alpha=0.3, keep=(1, 2, 3, 4, 6, 8, 10), levels=5, betas=(3.0, 10.0, 30.0)):
    starts = {"passive": k.const(0.0, 0.0), "aggro": k.const(1.0, 1.0), "unif": k.const(0.5, 0.5)}
    names, pols, finals = [], [], {}
    for sn, st in starts.items():
        cur = st.copy()
        for it in range(1, iters + 1):
            br, V, Q, W = k.best_response(cur[None], np.zeros((1, k.n - 1), int))
            cur = k.project((1 - alpha) * cur + alpha * br[0])
            if it in keep:
                names.append(f"{sn}_p{it}"); pols.append(cur.copy())
        finals[sn] = cur
        lv = st.copy()
        for it in range(1, levels + 1):
            br, V, Q, W = k.best_response(lv[None], np.zeros((1, k.n - 1), int))
            lv = br[0]
            names.append(f"{sn}_L{it}"); pols.append(lv.copy())
    for sn, cur in finals.items():
        br, V, Q, W = k.best_response(cur[None], np.zeros((1, k.n - 1), int))
        dq = np.clip(Q[0, :, :, 1] - Q[0, :, :, 0], -50, 50)
        for b in betas:
            names.append(f"{sn}_qr{int(b)}"); pols.append(k.project(1 / (1 + np.exp(-b * dq))))
    return names, np.stack(pols)


def fictitious(k: Kuhn, start, iters=300):
    cur = start.copy()
    ex = []
    for it in range(1, iters + 1):
        br, V, Q, W = k.best_response(cur[None], np.zeros((1, k.n - 1), int))
        ex.append(float(V[0]))
        a = 1.0 / (it + 1)
        cur = k.project((1 - a) * cur + a * br[0])
    br, V, Q, W = k.best_response(cur[None], np.zeros((1, k.n - 1), int))
    ex.append(float(V[0]))
    return cur, ex


def matrix(k, bank):
    Kp = len(bank)
    pairs = np.array([(i, j) for i in range(Kp) for j in range(Kp) if i != j])
    rows = np.concatenate([pairs, np.repeat(pairs[:, 1:], k.n - 2, 1)], 1)
    v = k.focal_values(bank, rows)
    M = np.zeros((Kp, Kp))
    M[pairs[:, 0], pairs[:, 1]] = v
    return M


def homog_dependence(k, bank):
    Kp = len(bank)
    tables = np.repeat(np.arange(Kp)[:, None], k.n - 1, 1)
    br, Vstar, Q, W = k.best_response(bank, tables)
    b2 = np.concatenate([bank, br])
    rows = np.array([[c, *t] for c in range(2 * Kp) for t in tables])
    V = k.focal_values(b2, rows).reshape(2 * Kp, Kp)
    G = float(Vstar.mean() - V.mean(1).max())
    Lm = Vstar[None, :] - V[Kp:]
    off = ~np.eye(Kp, dtype=bool)
    return dict(G=G, transfer_mean=float(Lm[off].mean()), expl_mean=float(Vstar.mean())), br, Vstar, Q, W, Lm


def micro_pairs(k, Q, br, W, Lm):
    """逐信息集账目与翻转比例。Q: (L,K,C,2)。"""
    L = len(Q)
    out = []
    gap = np.abs(Q[..., 1] - Q[..., 0])
    gap = np.where(gap > 1e8, np.nan, gap)
    for i in range(L):
        w = W[i] / W[i].sum()
        for j in range(L):
            if i == j:
                continue
            F = br[i] != br[j]
            Lmicro = float(np.nansum(w * gap[i] * F)) * W[i].sum() / k.n * k.n   # 权重已含 1/M，按位置求和
            out.append(dict(L=float(Lm[j, i]), L_micro=float(np.nansum(W[i] * gap[i] * F)) / k.n,
                            flip=float((w * F).sum())))
    return out


def run(ru: KRules, epss=(1.0, 0.5, 0.25, 0.125, 0.0625, 0.03125, 0.015625, 0.0078125), sub=16, log=print, fp_iters=5000):
    t0 = time.time()
    k = Kuhn(ru)
    names, bank = gen_pool(k)
    ref, ex = fictitious(k, bank[[i for i, nm in enumerate(names) if nm.endswith("_p10")]].mean(0), iters=fp_iters)
    rng = np.random.default_rng(0)
    idx = np.sort(rng.choice(len(bank), min(sub, len(bank)), replace=False))
    import shape11
    rows = []
    for e in epss:
        b = k.project(ref[None] + e * (bank[idx] - ref[None]))
        Mx = matrix(k, b)
        dec, s = shape11.decompose(Mx)
        dep, br, Vstar, Q, W, Lm = homog_dependence(k, b)
        mp = micro_pairs(k, Q, br, W, Lm)
        Lt = np.array([x["L"] for x in mp]); Lmi = np.array([x["L_micro"] for x in mp])
        # 混合信息集：参照下 gap 恰为 0 的访问占比
        rows.append(dict(eps=e, **dec, **dep, flip=float(np.mean([x["flip"] for x in mp])),
                         Lmicro_ratio=float(Lmi.sum() / max(Lt.sum(), 1e-15))))
        log(f"  eps={e:<8} span={dec['span']:.3e} width={dec['width']:.3e} sym={dec['sym']:.3e} cyc={dec['cyc']:.3e} "
            f"G={dep['G']:.3e} T={dep['transfer_mean']:.3e} flip={rows[-1]['flip']:.3f} Lmicro/L={rows[-1]['Lmicro_ratio']:.2f}")
    E = np.log([r["eps"] for r in rows])
    slopes = {}
    for key in ("span", "width", "sym", "cyc", "G", "transfer_mean"):
        y = np.log([max(r[key], 1e-15) for r in rows])
        slopes[key] = float(np.polyfit(E[-3:], y[-3:], 1)[0])
    # 参照均衡下混合（概率在 (0.02, 0.98)）的决策占比，按自身访问加权
    brr, Vr, Qr, Wr = k.best_response(ref[None], np.zeros((1, k.n - 1), int))
    mixed = (ref > 0.02) & (ref < 0.98)
    wr = Wr[0] / Wr[0].sum()
    mixed_share = float((wr * mixed).sum())
    gr = np.abs(Qr[0, ..., 1] - Qr[0, ..., 0])
    tie_share = float((wr * (gr < 1e-6)).sum())          # 参照均衡下恰好打平（含纯策略的弱最优）的决策占比
    log(f"  FP expl {ex[-1]:.5f} (start {ex[0]:.4f}); mixed share {mixed_share:.3f}; tie share {tie_share:.3f}; slopes "
        + " ".join(f"{a}={b:.2f}" for a, b in slopes.items()) + f"  ({time.time() - t0:.0f}s)")
    return dict(rules=ru.tag(), ref_expl=ex[-1], fp_curve=ex[::250], mixed_share=mixed_share, tie_share=tie_share,
                rows=rows, slopes=slopes)


def selftest():
    """精确值 vs 蒙特卡洛；BR 重新估值一致；BR 不差于群体。"""
    for ru in (KRules(), KRules(elig=4, fee=0.5), KRules(n=2, C=3)):
        k = Kuhn(ru)
        rng = np.random.default_rng(1)
        bank = k.project(rng.random((3, k.K, k.C)))
        seats = np.array([[0, 1, 2, 0][:k.n]])
        ex = k.evaluate(bank, seats)[0]
        # 蒙特卡洛
        tot = np.zeros(k.n)
        G = 20000
        for _ in range(G):
            d = rng.integers(k.M)
            node = k.root
            while node[0] == "node":
                nd = k.nodes[node[1]]
                p = bank[seats[0, nd["pos"]], node[1], k.deals[d, nd["pos"]] - 1]
                node = nd["kids"][int(rng.random() < p)]
            tot += node[1][d]
        mc = tot / G
        br, V, Q, W = k.best_response(bank, np.array([[1, 2, 0][:k.n - 1]]))
        b2 = np.concatenate([bank, br])
        vbr = k.focal_values(b2, np.array([[3, 1, 2, 0][:k.n]]))[0]
        others = k.focal_values(b2, np.array([[i, 1, 2, 0][:k.n] for i in range(3)]))
        print(ru.tag(), np.round(ex, 3), np.round(mc, 3), f"BR {V[0]:.4f} re-eval {vbr:.4f} others {np.round(others, 4)}",
              np.all(np.abs(ex - mc) < 0.05) and abs(vbr - V[0]) < 1e-9 and np.all(others <= V[0] + 1e-9))


if __name__ == "__main__":
    if sys.argv[1] == "selftest":
        selftest()
    else:
        out = HERE / "results" / "kuhn"
        out.mkdir(parents=True, exist_ok=True)
        cfgs = {"free": KRules(), "fee05": KRules(fee=0.5), "elig4": KRules(elig=4), "elig5": KRules(elig=5),
                "n2free": KRules(n=2, C=6), "n2elig4": KRules(n=2, C=6, elig=4), "n3free": KRules(n=3, C=6)}
        for name in (sys.argv[2:] or cfgs):
            p = out / f"{name}.json"
            if p.exists():
                continue
            print(name, flush=True)
            r = run(cfgs[name], log=lambda *a: print(*a, flush=True))
            json.dump(r, open(p, "w"))
