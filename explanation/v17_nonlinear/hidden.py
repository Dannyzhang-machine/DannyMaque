"""暗牌版。规则与 game.py 完全相同，只限制行动者能看到什么：
  open  看到所有人的进度（与 run.py 相同，用来核对）
  flag  看到自己的进度，以及每个对手是不是一步之内可能到终点（进度 ≥ N−3）。公开、不能说谎，像立直
  dark  只看到自己的进度
所有人都只凭"第几步、自己的进度、眼前能看到的"行动，不记以前的过程。策略表按看到的内容存，(…,T,I,A)，I 是信息集数。
最好的打法：前向算出走到各局面的概率，再从后往前逐步改，每一步都是给定其余部分的精确最优，成绩只升不降，直到不再变。
可能停在局部最高点，所以多个起点取最好。明牌时等于精确倒推。"""
import dataclasses, numpy as np, torch
from game import Race2

class Hidden:
    def __init__(s, ru, view, dev="cuda"):
        g = s.g = Race2(ru); s.view = view; n, B, S = g.n, g.B, g.S; P = g.P                       # P 当作相对进度（自己在前）
        if view == "open": inf = np.arange(S)
        else: inf = P[:, 0].copy(); inf = inf + B * ((P[:, 1:] >= g.N - 3) @ (2 ** np.arange(n - 1))) if view == "flag" else inf
        s.I = int(inf.max()) + 1; s.n, s.T, s.S, s.A = n, g.T, S, g.A; s.dev = g.dev; inf = torch.as_tensor(inf, device=s.dev)
        s.info = [inf[g.relidx_t[k]] for k in range(n)]                                             # 座位 k 行动时，每个局面属于哪个信息集
        s.U = torch.as_tensor(g.Urank, dtype=torch.float64, device=s.dev)

    def ext(s, U): return U.repeat(1, 2, 1).clone()                                                 # U: (L,S,n)
    def pool(s, x, k):                                                                              # (L,S,A) 按信息集相加
        return torch.zeros((len(x), s.I, x.shape[-1]), dtype=x.dtype, device=s.dev).index_add_(1, s.info[k], x)
    def forward(s, prob):
        """prob(t) → (L,S,A)。返回每步行动前各局面的概率 list[(L,S)]。"""
        d = None; out = []
        for t in range(s.T):
            p = prob(t)
            if d is None: d = torch.zeros((len(p), 2 * s.S), dtype=torch.float64, device=s.dev); d[:, s.g.start] = 1
            out.append(d[:, :s.S]); nd = torch.zeros_like(d); nd[:, s.S:] = d[:, s.S:]
            for a, o in enumerate(s.g.out_t[t % s.n]):
                w = d[:, :s.S] * p[:, :, a]
                for q, nx in o: nd.index_add_(1, nx, w * q)
            d = nd
        return out

    @torch.no_grad()
    def best(s, bank, tab, W, init, group=None, iters=60, tol=1e-10):
        """bank (K,T,I,A)；tab (L,n-1) 对手编号；W (L,n) 对四家成绩的权重（自己在前）；init (L,T,I) 起始动作。
        group：这些行共用一个打法（不知道是哪一桌），给出每行的组号，init 按组给。返回 (每行成绩, 动作表, 是否收敛)。"""
        L = len(tab); tab = torch.as_tensor(tab, device=s.dev); W = torch.as_tensor(W, dtype=torch.float64, device=s.dev); act = init.clone(); val = 0.; ok = True
        G = torch.arange(L, device=s.dev) if group is None else torch.as_tensor(group, device=s.dev)
        for s0 in range(s.n):
            w = torch.stack([W[:, (k - s0) % s.n] for k in range(s.n)], 1)[:, None, None]; prev = None
            opp = {t: bank[tab[:, (t - s0) % s.n - 1], s.T - t - 1][:, s.info[t % s.n]] for t in range(s.T) if t % s.n != s0}
            own = lambda t: torch.nn.functional.one_hot(act[G, s.T - t - 1][:, s.info[s0]], s.A).double()
            for it in range(iters):
                occ = s.forward(lambda t: opp[t] if t in opp else own(t)); e = s.ext(s.U[None].expand(L, -1, -1))
                for t in range(s.T - 1, -1, -1):
                    q = torch.stack(s.g._step_values(e, t % s.n), 2)
                    if t in opp: p = opp[t]
                    else:
                        o = occ[t] + 1e-13; x = s.pool(torch.cat([(q * w).sum(-1) * o[..., None], o[..., None]], -1), s0)
                        if group is not None: x = torch.zeros((len(act), *x.shape[1:]), dtype=x.dtype, device=s.dev).index_add_(0, G, x)
                        x, m = x[..., :-1], x[..., -1:]; a = act[:, s.T - t - 1]; cur = torch.gather(x, 2, a[..., None])
                        a = torch.where((x.max(-1, keepdim=True).values > cur + tol * m)[..., 0], x.argmax(-1), a); act[:, s.T - t - 1] = a; p = own(t)
                    e[:, :s.S] = (q * p[..., None]).sum(2)
                v = (e[:, s.g.start] * w[:, 0, 0]).sum(-1)
                if prev is not None and float((v - prev).abs().max()) < 1e-11: break
                prev = v
            else: ok = False
            val = val + v / s.n
        return val, act, ok

    @torch.no_grad()
    def equilibria(s, thetas, iters=120, method="fp"):
        """每个计分各求一套在认真赢的打法。反复以当前打法推断看不见的部分，再倒推一遍，取最不可剥削的一个。
        明牌时一遍就是精确均衡。暗牌又不记过程时均衡可能不存在，剩余的可剥削度一起返回。method="rm" 用遗憾匹配另求一套，查结论是否依赖求法。"""
        L = len(thetas); U = torch.stack([torch.as_tensor(Race2(dataclasses.replace(s.g.ru, theta=t)).Urank, dtype=torch.float64, device=s.dev) for t in thetas]); rm = method == "rm"
        x = torch.zeros((L, s.T, s.I, s.A), dtype=torch.float64, device=s.dev); x[..., 0] = 1; bestx = x.clone(); bex = torch.full((L,), 9., dtype=torch.float64, device=s.dev)
        if rm: x[:] = 1 / s.A; R = torch.zeros_like(x); avg = torch.zeros_like(x); den = torch.zeros_like(x[..., :1]); iters = 240
        for it in range(iters):
            occ = s.forward(lambda t: x[:, s.T - t - 1][:, s.info[t % s.n]]); e = s.ext(U); y = torch.empty_like(x)
            for t in range(s.T - 1, -1, -1):
                k = t % s.n; j = s.T - t - 1; q = torch.stack(s.g._step_values(e, k), 2); o = occ[t] + 1e-13; p = x[:, j]
                z = s.pool(torch.cat([q[..., k] * o[..., None], o[..., None]], -1), k); m = z[..., -1:]; z = z[..., :-1] / m
                br = torch.nn.functional.one_hot((z >= z.max(-1, keepdim=True).values - 1e-12).to(torch.int8).argmax(-1), s.A).double()
                if rm:
                    R[:, j] = (R[:, j] + z - (z * p).sum(-1, keepdim=True)).clamp(min=0); S = R[:, j].sum(-1, keepdim=True); new = torch.where(S > 0, R[:, j] / S.clamp(min=1e-300), br)
                    avg[:, j] += (it + 1) * m * p; den[:, j] += (it + 1) * m; use = p
                else: h = 1. if it < 12 else 2. / (it - 9.); use = new = (1 - h) * p + h * br
                y[:, j] = new; e[:, :s.S] = (q * use[:, s.info[k]][..., None]).sum(2)
            same = float((y - x).abs().max()) < 1e-12; x = y
            if same or it % (60 if rm else 12) == (59 if rm else 11) or it == iters - 1:
                c = avg / den if rm else x; ex = torch.stack([s._own(c[i:i + 1], U[i]) for i in range(L)]); b = ex < bex; bestx[b] = c[b]; bex[b] = ex[b]
                if same or float(bex.max()) < 1e-9: break
        return bestx, bex.cpu().numpy()

    def _own(s, x, U):
        """照自己的计分，单独改打法最多还能多得多少。"""
        keep = s.U; s.U = U; w = np.eye(s.n)[:1]; base = s.value(x, np.zeros((1, s.n), int))[0, 0]
        v = max(float(s.best(x, np.zeros((1, s.n - 1), int), w, i)[0][0]) for i in (x.argmax(-1), torch.zeros_like(x.argmax(-1)))); s.U = keep
        return torch.tensor(max(v - base, 0.), dtype=torch.float64, device=s.dev)

    @torch.no_grad()
    def value(s, bank, rows, hit=False, batch=600):
        """rows (L,n) = (自己, 下家, …)。返回四家成绩 (L,n)，自己在前，各座位平均；hit=True 时另给自己打人的比例。"""
        rows = torch.as_tensor(np.asarray(rows), device=s.dev); out = 0.; h = 0.
        for s0 in range(s.n):
            r, hh = [], []
            for R in rows.split(batch):
                pr = lambda t: bank[R[:, (t - s0) % s.n], s.T - t - 1][:, s.info[t % s.n]]; e = s.ext(s.U[None].expand(len(R), -1, -1))
                for t in range(s.T - 1, -1, -1): e[:, :s.S] = (torch.stack(s.g._step_values(e, t % s.n), 2) * pr(t)[..., None]).sum(2)
                v = e[:, s.g.start]; r.append(torch.stack([v[:, (s0 + k) % s.n] for k in range(s.n)], 1))
                if hit:
                    occ = s.forward(pr); a = sum((occ[t] * pr(t)[..., 2:].sum(-1)).sum(1) for t in range(s0, s.T, s.n)); hh.append(a / sum(occ[t].sum(1) for t in range(s0, s.T, s.n)))
            out = out + torch.cat(r) / s.n; h = h + torch.cat(hh) / s.n if hit else 0.
        return (out.cpu().numpy(), h.cpu().numpy()) if hit else out.cpu().numpy()
