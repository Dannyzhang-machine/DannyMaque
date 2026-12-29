"""逐手量法（local）对精确的针对价值（real）。cls：no 不能选打谁，multi 能选，n2 两人。"""
import json, numpy as np; from pathlib import Path; from scipy.stats import spearmanr
H = Path(__file__).resolve().parent; harm = json.load(open(H.parent / 'v11_rules/results/harm.json')); R = {p.stem: json.load(open(p)) for p in (H / 'results/cross').glob('*.json')}; print('规则', len(R))
for lab, t in (('E', '基准练好了'), ('P', '基准没练到位')):
    for c in ('no', 'multi', 'n2'):
        k = [x for x in R if harm[x]['cls'] == c]
        for a, b, s in (('real', 'local', '所有桌对平均'), ('home_real', 'home_local', '只看爱冒险×爱求稳两桌')):
            r, l = (np.array([R[x][lab][z] for x in k]) for z in (a, b)); print(t, c, len(k), s, '| 真实 %.4f~%.4f 中位 %.4f' % (r.min(), r.max(), np.median(r)), '| 逐手 %.4f~%.4f 中位 %.4f' % (l.min(), l.max(), np.median(l)), '| 秩相关 %.2f 总量比 %.2f 逐手低于真实一半的规则 %d' % (spearmanr(r, l)[0], l.sum() / r.sum(), (l < r / 2).sum()))
    k = [x for x in R if harm[x]['cls'] != 'n2']; r, l = (np.array([R[x][lab][z] for x in k]) for z in ('real', 'local')); print(t, '三人以上 45 个秩相关 %.2f' % spearmanr(r, l)[0], '| 逐手<0.02 的规则中真实最大 %.4f' % r[l < .02].max(), '个数', (l < .02).sum(), '| 逐手>0.05 的规则中真实最小 %.4f' % r[l > .05].min(), (l > .05).sum()); i = np.argsort(l / r)[:3]; print('   最偏低', [(k[j], round(r[j], 4), round(l[j], 4)) for j in i])
