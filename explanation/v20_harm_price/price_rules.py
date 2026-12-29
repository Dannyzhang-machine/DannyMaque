"""小核对：换别的规则，代价跳起时害人的价格是否还在相近的位置。四人局，看得见进度，其余与主图中列相同。
python price_rules.py 第几个 共几个，写 rules/*.npz（x 同 price_small，cost 为 125 桌各自的代价，单位名）。在服务器 figures_partE/ 里跑。"""
import dataclasses, itertools, os, sys, time; from pathlib import Path; import numpy as np, torch
I, N = int(sys.argv[1]), int(sys.argv[2]); sys.argv = sys.argv[:1]
import price_small as S, prepare_boxes as Q
from hidden import Hidden
rep = dataclasses.replace; B = Q.B; OUT = Path(__file__).resolve().parent / 'rules'; OUT.mkdir(exist_ok=True)
RULES = dict(base=({}, (.5, .55, .6, .65)), safe3=(dict(ps=.3), (.25, .3, .35, .4, .45, .5)), safe7=(dict(ps=.7), (.5, .6, .65, .7, .75, .8, .9)), back2=(dict(D=2), (.2, .25, .3, .35, .4, .5)), pay1=(dict(c=1), (.55, .6, .65, .7, .75, .8, .9)), leader=(dict(target='leader'), (.5, .55, .6, .65, .7, .8)))
@torch.no_grad()
def cost(ru):
    s = Hidden(ru, 'open'); bank, ex = s.equilibria(Q.TH); T = np.array(list(itertools.product(range(5), repeat=3))); L = len(T); one = lambda k: np.tile(np.eye(4)[0], (k, 1)); i0 = bank[0].argmax(-1)
    r = [s.best(bank, T[c], one(c.stop - c.start), i0[None].expand(c.stop - c.start, -1, -1)) for c in Q.chunks(L, 63)]; v = torch.cat([q[0] for q in r]).cpu().numpy(); a = torch.cat([q[1] for q in r])
    d = [s.best(bank, T, one(L), i[None].long(), group=np.zeros(L, int)) for i in (i0, a[0], a[L // 2], a[-1])]; m = [float(x[0].mean()) for x in d]; j = int(np.argmax(m)); return (v - d[j][0].cpu().numpy()) * 1.5, (max(m) - min(m)) * 1.5
for name, p in [(k, p) for k, (_, ps) in RULES.items() for p in ps][I::N][::-1 if os.environ.get('REV') else 1]:
    f = OUT / f'{name}_{p:g}.npz'
    if f.exists(): continue
    t0 = time.time(); ru = rep(B, **{**dict(D=1), **RULES[name][0], 'ph': p}); S.KINDS['x'] = ('open', lambda _, ru=ru: ru); x, ex = S.cell('x', 1.); c, gap = cost(ru); m = x.mean((0, 1))[-1]
    np.savez(OUT / f'.{f.name}', x=x, lam=S.LAM, ex=ex, cost=c, start_gap=gap); os.replace(OUT / f'.{f.name}', f); print(name, p, f'代价 {c.mean():.4f} 价格 {m[0] / m[1]:.3f} 起点差 {gap:.4f} 未均衡 {ex:.1e} {time.time() - t0:.0f}s', flush=True)
