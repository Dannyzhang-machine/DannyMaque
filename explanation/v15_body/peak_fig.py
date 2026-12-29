"""同一个打法（圆点）和每桌的最高点（三角）。对手都在认真赢，只是计分偏好不同。 python peak_fig.py calc 规则 ； python peak_fig.py"""
import sys, dataclasses; from cage_fig import *
TB = [('000', '对手和我一样'), ('111', '对手都爱冒险'), ('222', '对手都爱求稳'), ('012', '三家各不相同')]; ROW = [('race4', '互不接触'), ('race4_dealin', '失手会送分'), ('race4_target', '能选打谁')]
if len(sys.argv) > 1:
    from swap import *; r = sys.argv[2]; g = Race(R4[r]); pol = {}
    for i, th in enumerate((0., -3., 3.)): p, _, k = spe(Race(dataclasses.replace(R4[r], theta=th))); assert k is not None; pol[str(i)] = p.double()
    W = directions(4, 16); W = W[np.arange(len(W)) % 2 == 0]; W = np.vstack([W, [[-1., 0, 0, 0]]]); D = {}
    for T, _ in TB:
        D[T] = reach(g, pol, T, W); D['me' + T] = reach(g, pol, T, np.ones((1, 4)), me='0')[0]; f = D['me' + T]; assert ((f @ W.T) <= (D[T] * W).sum(1) + 1e-9).all(); print(r, T, '最高', D[T][:, 0].min().round(4), '同一打法', f[0].round(4), '差', (f[0] - D[T][:, 0].min()).round(4), flush=True)
    np.savez(H / f'results/peakfig_{r}.npz', W=W, **D); sys.exit()
F = plt.figure(figsize=(12, 9.4));
for i, (r, t) in enumerate(ROW):
    D = np.load(H / f'results/peakfig_{r}.npz'); y = .655 - i * .305; F.text(.012, y + .15, t, fontsize=12.5, rotation=90, va='center', ha='center')
    for j, (k, c) in enumerate(TB):
        a = F.add_axes([.03 + j * .2425, y, .24, .29]); stage(a, 2.35); cage(a, False); X = D[k][:, :4]; body(a, X, False); cage(a, True); a.lines  # noqa
        [l.remove() for l in a.lines if l.get_marker() == 'o']; m = X[:, 0].min(); top = X[X[:, 0] < m + 1e-3].mean(0); p, q = xyz(D['me' + k][None])[0] @ R.T, xyz(top[None])[0] @ R.T
        a.plot([p[0], q[0]], [p[1], q[1]], color=INK, lw=1, ls=(0, (2, 2)), zorder=8); a.plot(*q[:2], '^', ms=7, mfc='white', mec=INK, mew=1.1, zorder=9); a.plot(*p[:2], 'o', ms=4.6, color=INK, zorder=10)
        a.text(0, -2.6, f'差 {max(0, D["me"+k][0] - m):.2f} 名', ha='center', fontsize=10.5, color=INK)
        if i == 0: a.set_title(c, fontsize=12, pad=2)
F.text(.5, .008, '●  同一个打法        △  面对这一桌的最好打法', ha='center', fontsize=10.5); F.savefig(H / 'peak_zh.png', dpi=150, facecolor='white')
