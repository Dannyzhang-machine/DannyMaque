"""The same split where an opponent has declared riichi or opened twice.  python swaps_threat.py   (exploratory)"""
import contextlib, io, json
with contextlib.redirect_stdout(io.StringIO()):
    from swaps import *
F = np.concatenate([a['flags'] for a in z])
D = S - R[:, [col[f's{k}'] for k in range(4)]][:, None, None, None, :]; st = seat[:, None, None, None, None]
rest = np.sort(np.stack([np.take_along_axis(D, (st + i) % 4, 4)[..., 0] for i in (1, 2, 3)], -1), -1); a_, b_ = rest[..., 0], rest[..., 1]
hora = F[..., 1] > 0
paid = hora & (own < 0) & (np.isin(a_, (0, -1000)) & (b_ >= -1000) & ~((a_ == -1000) & (b_ == -1000) & (own >= -2000)) | (a_ > 0))   # as in sources/collect.py
now, won = paid & (F[..., 4] == 0), hora & (own > 0)
part = lambda x: (np.where(x, own, 0)[:, :, 0] - np.where(x, own, 0)[:, :, 1]).mean(1)
rate = lambda x: 100. * x.mean(1)
P = dict(now=part(now), later=part(paid & ~now), win=part(won), other=part(~paid & ~won))
dr, de = c('d_risk'), c('d_ev'); ri = c('riichi') > 0; near = c('shanten') <= 1
G = {}
for nm, base in (('riichi', ri), ('two calls', ~quiet & ~ri), ('quiet', quiet)):
    G |= {nm: base, f'{nm} | M-Deep safer': base & (dr <= -20), f'{nm} | same': base & (abs(dr) < 20), f'{nm} | M-Deep riskier': base & (dr >= 20),
          f'{nm} | tenpai or 1 away': base & near, f'{nm} | 2+ away': base & ~near}
G |= {'riichi | safer, attack given up': ri & (dr <= -20) & (de < 0), 'riichi | riskier, attack gained': ri & (dr >= 20) & (de > 0), 'riichi | riskier, no attack gained': ri & (dr >= 20) & (de <= 0)}
tot = (lead * w[:, None]).sum(0)
print('group | n | % positions | % of lead | total M-Deep on, rule on | rule-on parts now later win other | claimed now % M-Deep tile, rule tile')
out = {}
for name, k in G.items():
    out[name] = r = dict(n=int(k.sum()), share=round(100 * float((w * k).sum() / w.sum()), 1), of_lead=[round(100 * float((lead[k, j] * w[k]).sum() / tot[j]), 1) for j in (0, 1)], strong=ci(lead[:, 0], k), rule=ci(lead[:, 1], k),
                          parts={p: ci(v[:, 1], k)[0] for p, v in P.items()}, claimed=[ci(rate(now[:, :, t, 1]), k)[0] for t in (0, 1)], d_risk=ci(dr, k)[0], d_ev=ci(de, k)[0])
    print(f"{name:36s} {r['n']:6d} {r['share']:5.1f} {r['of_lead']} {r['strong']} {r['rule']} {list(r['parts'].values())} {r['claimed']} risk {r['d_risk']} ev {r['d_ev']}")
json.dump(out, open(RUN / 'swaps_threat.json', 'w'), indent=1)
