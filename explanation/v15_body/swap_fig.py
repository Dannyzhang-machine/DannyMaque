"""换对手，形状怎么变。前三列是三组固定对手，最后一列取遍所有对手（四家任意打）的包络。"""
from cage_fig import *
COL = [('EEE', '对手都照均衡打'), ('UUU', '对手都乱打'), ('SSS', '对手都只求稳'), ('JOINT', '取遍所有对手的包络')]; ROW = [('race4', '互不接触'), ('race4_dealin', '失手会送分'), ('race4_target', '能选打谁')]
F = plt.figure(figsize=(12, 9.3)); C = ConvexHull(CAGE).volume
for i, (r, t) in enumerate(ROW):
    D = np.load(H / f'results/swap_{r}.npz'); y = .645 - i * .315; F.text(.012, y + .15, t, fontsize=12.5, rotation=90, va='center', ha='center')
    for j, (k, c) in enumerate(COL):
        a = F.add_axes([.03 + j * .2425, y, .24, .3]); stage(a, 2.35); cage(a, False); body(a, D[k][:, :4], False); cage(a, True)
        a.text(0, -2.55, f'占外框 {100 * ConvexHull(xyz(D[k])).volume / C:.2g}%' if ConvexHull(xyz(D[k])).volume / C < .995 else '占满外框', ha='center', fontsize=9.5, color=QUIET)
        if i == 0: a.set_title(c, fontsize=12, pad=2)
F.savefig(H / 'swap_zh.png', dpi=150, facecolor='white')
