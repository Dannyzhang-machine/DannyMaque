"""E 主图的数据，四人局，精确计算。每个 (规则, 得手率) 存一份 boxes/*.npz：
  body  三家对手固定（都按普通顺位计分认真打）时，自己随便打能得到的全部结果的极值点（自己、下家、对家、上家的平均名次）
  dot   不知道同桌、对全部 125 桌平均最好的一个打法，在这一桌的结果；dot_all 它在每一桌的结果
  tri   这一桌最好的打法；best_all 每一桌最好的成绩（名次）
用法: python prepare_boxes.py 第几个 共几个 [规则名...]，已有的跳过。求法在 explanation/v17_nonlinear/hidden.py"""
import dataclasses, itertools, os, sys, time
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; EX = Path(os.environ.get("EX", HERE.parents[2] / "explanation")); sys.path[:0] = [str(EX / "v17_nonlinear"), str(EX / "v15_body"), str(EX / "v11_rules")]
from game import Rules2, TH
from hidden import Hidden
from cage import directions
B = Rules2(); rep = dataclasses.replace; P = (0, .1, .2, .3, .4, .45, .5, .55, .6, .65, .7, .75, .8, .9, 1.)
KINDS = dict(passive=("open", lambda p: rep(B, qd=p, g=2)), seen=("open", lambda p: rep(B, D=1, ph=p)), hidden=("dark", lambda p: rep(B, D=1, ph=p)), flag=("flag", lambda p: rep(B, D=1, ph=p)))
rk = lambda x: 2.5 - 1.5 * x
def chunks(n, k): return [slice(z, min(z + k, n)) for z in range(0, n, k)]

@torch.no_grad()
def box(kind, p):
    view, rule = KINDS[kind]; ru = rule(p) if p else B; s = Hidden(ru, view); t0 = time.time(); say = lambda *a: print(kind, p, *a, f"{time.time() - t0:.0f}s 显存 {torch.cuda.max_memory_allocated() / 1e9:.1f}G", flush=True)
    bank, ex = s.equilibria(TH); say("对手，未均衡", ex.max().round(5)); T = np.array(list(itertools.product(range(5), repeat=3))); L = len(T); hot = lambda a: torch.nn.functional.one_hot(a, s.A).double(); one = lambda k: np.tile(np.eye(4)[0], (k, 1)); CH = 63
    i0 = bank[0].argmax(-1); g = torch.Generator(s.dev).manual_seed(0); init = [i0] if view == "open" else [i0, torch.zeros_like(i0), torch.randint(0, 2, i0.shape, generator=g, device=s.dev)]
    def each(starts):                                                      # 每一桌各自最好的打法
        v, a = None, None
        for i in starts:
            r = [s.best(bank, T[c], one(c.stop - c.start), i[None].expand(c.stop - c.start, -1, -1)) for c in chunks(L, CH)]; x, y = torch.cat([q[0] for q in r]), torch.cat([q[1] for q in r]).to(torch.int8)
            if v is None: v, a = x, y
            else: k = x > v + 1e-12; v = torch.where(k, x, v); a[k] = y[k]
        return v, a
    v, a = each(init); say("三角"); d = [s.best(bank, T, one(L), i[None], group=np.zeros(L, int)) for i in [i0, a[0].long(), a[L // 2].long(), a[-1].long()]]; sc = [float(x[0].mean()) for x in d]; j = int(np.argmax(sc)); dot = d[j][1][0]; say("圆点", "起点差", max(sc) - min(sc), "收敛", [x[2] for x in d])
    v2, a2 = each([dot]); up = v2 > v + 1e-12; v = torch.where(up, v2, v); a[up] = a2[up]; W = directions(4, int(os.environ.get("DIRS", 24))); W = W[np.arange(len(W)) % 37 % 2 == 0]; body = []
    for i in ([i0, init[-1]] if view != "open" else [i0]):
        x = []
        for c in chunks(len(W), CH): m = c.stop - c.start; y = s.best(bank, np.zeros((m, 3), int), -W[c], i[None].expand(m, -1, -1))[1]; x.append(s.value(torch.cat([bank[:1], hot(y)]), [(1 + k, 0, 0, 0) for k in range(m)], batch=CH))
        body.append(rk(np.concatenate(x)))
    body = np.stack(body); body = body[(body * W).sum(-1).argmax(0), np.arange(len(W))]; say("形状"); full = torch.cat([bank, hot(dot[None]), hot(a[:1].long())])
    D = rk(np.concatenate([s.value(full, [(5, *t) for t in T[c]], batch=CH) for c in chunks(L, CH)])); A = rk(s.value(full, [(6, 0, 0, 0)]))[0]; best = np.minimum(rk(v.cpu().numpy()), D[:, 0]); say("差", round(D[0, 0] - A[0], 4), "125 桌平均", round(float((D[:, 0] - best).mean()), 4))
    return dict(body=body, W=W, dot=D[0], tri=A, dot_all=D, best_all=best, T=T, ex=ex, start_gap=max(sc) - min(sc))

if __name__ == "__main__":
    out = HERE / os.environ.get("OUT", "boxes"); out.mkdir(exist_ok=True); names = sys.argv[3:] or list(KINDS); todo = [(k, p) for p in (.7, .5, 0, 1., .3, .6, .9, .4, .8, .2, .55, .1, .45, .65, .75) for k in names]
    if os.environ.get("RATE"): todo = [x for x in todo if x[1] == float(os.environ["RATE"])]
    for kind, p in todo[int(sys.argv[1])::int(sys.argv[2])]:
        f = out / f"{kind}_{p:g}.npz"
        if not f.exists(): r = box(kind, p); np.savez(out / f".{f.name}", **r); os.replace(out / f".{f.name}", f)
