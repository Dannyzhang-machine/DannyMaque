"""牌山数趋于无穷时的外推，以及按模型、按对手分开看稳不稳。用 price.npz 的重抽给 16 副那一点的区间。"""
import numpy as np; z = np.load('price.npz'); x, b = z['x'], z['boot']
for t, n in enumerate(('冒险', '普通', '求稳', '副露', '门清', '合起来')): r = b[:, t, -1, 0] / b[:, t, -1, 1]; print(n, round(x[t, -1, 0] / x[t, -1, 1], 2), np.quantile(r, [.025, .975]).round(2))
k = 1 / np.array([4, 8, 16]); P = np.array([5.16, 6.04, 6.52]); Hh = np.array([3.37, 4.05, 4.78])
for nm, e in (('1/k', k), ('1/√k', k ** .5)): a = np.polyfit(e, P, 1)[1], np.polyfit(e, Hh, 1)[1]; print('外推', nm, '付', round(a[0], 2), '害', round(a[1], 2), '价格', round(a[0] / a[1], 2))
