"""Exploratory: given the same attack value and the same reading, what does the black box play instead?  python what.py"""
import numpy as np
from collections import Counter
from ladder import BASE, COL, OUT
from residual import data, linear, situations

d = data('probe'); fs = sorted((OUT / 'probe').glob('*.npz'))
get = lambda k: np.concatenate([np.load(p)[k] for p in fs])
hand, dora_ind, q, river = get('hand').astype(int), get('dora'), get('q'), get('river')
votes = np.load(OUT / 'consensus.npz')['votes']
n, i = len(hand), np.arange(len(hand))
y, r = d['y'], linear(d, 'reading').argmax(1)
tb, tr = BASE[d['tile'][i, y]].astype(int), BASE[d['tile'][i, r]].astype(int)
loss = np.where(tb == tr, 0, q[i, y] - q[i, r])
diff, con = tb != tr, votes == 5
g = lambda k, m=1: (d['x'][i, y, COL[k]] - d['x'][i, r, COL[k]]) * m
ev, risk, win, keep = g('ev', 1000), g('risk1', 1000), g('win', 100), g('keep')
turn, sh, rank, rnd, rii, op2, fb = [d['ctx'][:, k] for k in range(7)]
print('rule = attack value and full reading. agree %.3f; six models agree and rule differs %.3f; loss inside that %.3f' % (1 - diff.mean(), (con & diff).mean(), loss[con].sum() / loss.sum()))
threat = (rii > 0) | (op2 > 0)
# one label per differing choice, in this order
lab = np.full(n, 'other', object)
near = np.abs(risk) < 20
lab[diff & near] = 'same danger'
lab[diff & (risk <= -20)] = 'safer, slower or cheaper'
lab[diff & (risk <= -20) & (ev >= 0)] = 'safer and not cheaper'
lab[diff & (risk >= 20) & (ev > 0)] = 'more danger for value'
lab[diff & (risk >= 20) & (ev <= 0)] = 'more danger, no value gain'
print('\nwhat black does where it differs (share of differing | share of loss | shanten back, up | d risk, ev, win%)')
for t, m in (('quiet', ~threat), ('two calls', threat & (rii == 0)), ('riichi', rii > 0)):
    w0 = diff & m
    print(t, 'share of all loss %.3f' % (loss[m].sum() / loss.sum()), 'agree %.3f' % (1 - diff[m].mean()))
    for k in ('same danger', 'safer, slower or cheaper', 'safer and not cheaper', 'more danger for value', 'more danger, no value gain'):
        w = w0 & (lab == k)
        print('   %-28s %.3f | %.3f | back %.2f up %.2f | %+6.0f %+6.0f %+5.1f' % (k, w.sum() / w0.sum(), loss[w].sum() / loss[w0].sum(), (keep[w] < 0).mean(), (keep[w] > 0).mean(), risk[w].mean(), ev[w].mean(), win[w].mean()))

def flag(t, name):
    c = hand[i, t]; num = t % 9; suit = t < 27
    nb = np.zeros(n)
    for s in (-2, -1, 1, 2):
        u = t + s; ok = suit & (u >= 0) & (u // 9 == t // 9) & (u < 27); nb += np.where(ok, hand[i, np.clip(u, 0, 33)] > 0, 0)
    slot = lambda f: (d['x'][i, (BASE[d['tile']] == t[:, None]).argmax(1)][:, [COL[f + '_early'], COL[f + '_later']]].sum(1) > 0)
    return dict(yakuhai=slot('yakuhai'), guest=slot('guest'), terminal=suit & ((num == 0) | (num == 8)), edge28=suit & ((num == 1) | (num == 7)), middle=suit & (num >= 2) & (num <= 6),
                dora=slot('dora') | False, pair=c >= 2, isolated=(c == 1) & (nb == 0), joined=(c == 1) & (nb > 0))[name]
F = ('yakuhai', 'guest', 'terminal', 'edge28', 'middle', 'dora', 'pair', 'isolated', 'joined')
S = situations(d)
print('\nshare of tile types: thrown by rule (black keeps it) -> thrown by black')
for s in ('quiet 3+ away t1-6', 'quiet 2 away t1-6', 'quiet 2 away t7+', 'quiet 1 away t1-6', 'quiet 1 away t7+', 'riichi 1 away', 'riichi 2 away', 'riichi 3+ away'):
    w = S[s] & diff & con
    print('%-20s n %5d ' % (s, w.sum()), ' '.join('%s %.2f>%.2f' % (f, flag(tr, f)[w].mean(), flag(tb, f)[w].mean()) for f in F))
# flush direction: does black clear the short suit
suits = np.stack([hand[:, :9].sum(1), hand[:, 9:18].sum(1), hand[:, 18:27].sum(1)], 1)
sz = lambda t: np.where(t < 27, suits[i, np.minimum(t // 9, 2)], hand[:, 27:].sum(1))
nz = ~threat & diff & con & (tb < 27) & (tr < 27)
print('\nquiet, both number tiles: suit size of tile thrown by rule %.2f, by black %.2f; hands with a 9+ suit: ' % (sz(tr)[nz].mean(), sz(tb)[nz].mean()), end='')
big = nz & (suits.max(1) + hand[:, 27:].sum(1) >= 10); print('%.3f' % (big.sum() / nz.sum()), 'there black throws off-suit %.2f rule %.2f' % ((sz(tb)[big] < suits.max(1)[big]).mean(), (sz(tr)[big] < suits.max(1)[big]).mean()))
# discard next turn
print('\nriichi: agree with rule given black/rule fold or push')
for s in ('riichi 1 away', 'riichi 2 away', 'riichi 3+ away'):
    w = S[s]; kb, kr = d['x'][i, y, COL['keep']] > 0, d['x'][i, r, COL['keep']] > 0
    print('  %-15s both keep shanten %.2f, black only gives up %.2f, rule only gives up %.2f, both give up %.2f' % (s, (kb & kr)[w].mean(), (~kb & kr)[w].mean(), (kb & ~kr)[w].mean(), (~kb & ~kr)[w].mean()))
name = lambda t: (str(t % 9 + 1) + 'mps'[t // 9]) if t < 27 else 'ESWNPFC'[t - 27]
rng = np.random.default_rng(5)
print('\nexamples, six models agree and black sees a clear loss')
for s in ('quiet 3+ away t1-6', 'quiet 2 away t1-6', 'quiet 1 away t1-6', 'quiet 1 away t7+', 'riichi 1 away', 'riichi 2 away', 'riichi 3+ away'):
    w = np.flatnonzero(S[s] & diff & con & (loss > np.median(loss[S[s] & diff & con])))
    print(s)
    for a in rng.choice(w, 7, False):
        h = ' '.join(''.join(str(k % 9 + 1) * hand[a, k] for k in range(9 * z, 9 * z + 9)) + 'mps'[z] for z in range(3) if hand[a, 9 * z:9 * z + 9].any()) + ' ' + ''.join('ESWNPFC'[k - 27] * hand[a, k] for k in range(27, 34))
        print('   t%d sh%d ind %s | %s | rule %s black %s | ev %+5.0f risk %+5.0f win %+4.1f' % (turn[a], sh[a], name(int(dora_ind[a].argmax())), h, name(tr[a]), name(tb[a]), ev[a], risk[a], win[a]))
