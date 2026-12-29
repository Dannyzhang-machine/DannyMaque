"""A1 from the records alone: replay Tenhou logs with every hand visible.

For each discard decision (>=2 distinct tile types, actor not already in riichi)
record who is tenpai, whether that is public, which candidate tiles would
legally deal in and for how much, and how this sits against hand efficiency.
No reader models are used.
"""
import io, json, sys, tarfile, os
from collections import Counter
import numpy as np, zstandard
from mahjong.shanten import Shanten
from mahjong.hand_calculating.hand import HandCalculator
from mahjong.hand_calculating.hand_config import HandConfig, OptionalRules
from mahjong.meld import Meld
from mahjong.constants import EAST, SOUTH, WEST, NORTH

SH = Shanten(); HC = HandCalculator()
RULES = OptionalRules(has_aka_dora=True, has_open_tanyao=True)
WIND = [EAST, SOUTH, WEST, NORTH]
HON = {'E':27,'S':28,'W':29,'N':30,'P':31,'F':32,'C':33}

def t34(p):
    if p in HON: return HON[p]
    return 'mps'.index(p[1])*9 + int(p[0]) - 1
def is_red(p): return len(p) == 3

def arr(tiles):
    a = [0]*34
    for p in tiles: a[t34(p)] += 1
    return a

def shanten(a):
    try: return SH.calculate_shanten(a)
    except Exception: return 8

NEIGH = []
for t in range(34):
    if t >= 27: NEIGH.append({t})
    else:
        s, n = divmod(t, 9); NEIGH.append({s*9+k for k in range(max(0,n-2), min(9,n+3))})

def cand_tiles(a):
    out = set()
    for t in range(34):
        if a[t]: out |= NEIGH[t]
    return out

def waits_of(a13):
    base = shanten(a13)
    if base != 0: return base, []
    w = []
    for t in cand_tiles(a13):
        if a13[t] >= 4: continue
        a13[t] += 1
        if shanten(a13) == -1: w.append(t)
        a13[t] -= 1
    return 0, sorted(w)

def alloc(groups):
    """Assign unique 136 ids. groups: list of lists of mjai strings."""
    used = Counter(); out = []
    for g in groups:
        ids = []
        for p in g:
            t = t34(p)
            if is_red(p): k = 0
            else:
                k = used[t] + (1 if t in (4,13,22) else 0)
                used[t] += 1
            ids.append(4*t + k)
        out.append(ids)
    return out

def hand_value(conc, melds, win, riichi, seat_wind, round_wind, dora_markers):
    groups = [conc] + [m[1] for m in melds] + [[win], dora_markers]
    ids = alloc(groups)
    conc_ids, meld_ids, win_id, dora_ids = ids[0], ids[1:1+len(melds)], ids[1+len(melds)][0], ids[-1]
    ml = []
    for (kind, _), mi in zip(melds, meld_ids):
        mt = {'chi':Meld.CHI,'pon':Meld.PON}.get(kind, Meld.KAN)
        ml.append(Meld(meld_type=mt, tiles=mi, opened=(kind != 'ankan')))
    all_ids = conc_ids + [x for mi in meld_ids for x in mi] + [win_id]
    cfg = HandConfig(is_riichi=riichi, player_wind=seat_wind, round_wind=round_wind, options=RULES)
    try:
        r = HC.estimate_hand_value(all_ids, win_id, melds=ml or None, dora_indicators=dora_ids, config=cfg)
    except Exception:
        return -1
    if r.error: return 0
    return int(r.cost['main'] + r.cost.get('additional', 0)) if r.cost else 0

class P:
    def __init__(s, tiles):
        s.hand = list(tiles); s.melds = []; s.river = []; s.riichi = False; s.riichi_turn = -1
        s.temp_furiten = set(); s.riichi_furiten = False; s.ndisc = 0
        s.tenpai_since = -1; s.post = set(); s._key = None; s._w = (8, [])
    def a(s): return arr(s.hand)
    def state(s):
        key = tuple(sorted(s.hand)) + (len(s.melds),)
        if key != s._key:
            s._key = key; s._w = waits_of(s.a())
        return s._w

def decode(raw):
    txt = zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode()
    return [json.loads(l) for l in txt.splitlines() if l.strip()]

def suji(t, river34):
    if t >= 27: return 2
    n = t % 9
    need = [x for x in (n-3, n+3) if 0 <= x < 9]
    return int(all((t - n + x) in river34 for x in need))

def game(gi, ev):
    rows, deals = [], []
    ps = None
    for i, e in enumerate(ev):
        ty = e['type']
        if ty == 'start_kyoku':
            ps = [P(h) for h in e['tehais']]
            dora = [e['dora_marker']]; oya = e['oya']; rw = WIND['ESWN'.index(e['bakaze'])]
            kidx = (('ESWN'.index(e['bakaze']))*4 + e['kyoku'] - 1)
            visible = Counter(t34(e['dora_marker']) for _ in [0])
            vcache = {}; seen = []
            continue
        if ps is None: continue
        if ty == 'tsumo':
            if e['pai'] != '?': ps[e['actor']].hand.append(e['pai'])
        elif ty == 'dora':
            dora.append(e['dora_marker']); visible[t34(e['dora_marker'])] += 1
        elif ty in ('chi', 'pon', 'daiminkan'):
            p = ps[e['actor']]
            for c in e['consumed']: p.hand.remove(c)
            p.melds.append((ty, e['consumed'] + [e['pai']]))
            for c in e['consumed']: visible[t34(c)] += 1
        elif ty == 'ankan':
            p = ps[e['actor']]
            for c in e['consumed']: p.hand.remove(c); visible[t34(c)] += 1
            p.melds.append(('ankan', list(e['consumed'])))
        elif ty == 'kakan':
            p = ps[e['actor']]; p.hand.remove(e['pai']); visible[t34(e['pai'])] += 1
            for j, m in enumerate(p.melds):
                if m[0] == 'pon' and t34(m[1][0]) == t34(e['pai']):
                    p.melds[j] = ('kakan', m[1] + [e['pai']])
        elif ty == 'reach_accepted':
            p = ps[e['actor']]; p.riichi = True; p.riichi_turn = p.ndisc
        elif ty == 'dahai':
            a = e['actor']; me = ps[a]; tile = e['pai']; tt = t34(tile)
            declaring = i > 0 and ev[i-1]['type'] == 'reach'
            hand34 = me.a()
            cands = sorted({t for t in range(34) if hand34[t]})
            if not me.riichi and len(cands) >= 2:
                rows.append(decision(gi, kidx, a, me, ps, hand34, cands, tt, declaring, ev, i, oya, rw, dora, visible))
            # apply discard
            me.hand.remove(tile); me.river.append(tt); me.ndisc += 1; me.temp_furiten = set()
            visible[tt] += 1
            for k in range(4):
                if k != a and ps[k].riichi: ps[k].post.add(tt)
            # deal-in record
            j = i + 1
            while j < len(ev) and ev[j]['type'] in ('dora',): j += 1
            if j < len(ev) and ev[j]['type'] == 'hora' and ev[j].get('target') == a and ev[j]['actor'] != a:
                w = ev[j]['actor']
                deals.append((gi, kidx, a, w, me.ndisc, int(ps[w].riichi), len([m for m in ps[w].melds if m[0] != 'ankan']),
                              -int(ev[j]['deltas'][a]), rows[-1]['rid'] if rows and rows[-1]['actor'] == a and rows[-1]['ev'] == i else -1))
            # furiten bookkeeping for others
            for k in range(4):
                if k == a: continue
                sh, w = ps[k].state()
                if sh == 0 and tt in w:
                    ps[k].temp_furiten.add(tt)
                    if ps[k].riichi: ps[k].riichi_furiten = True
            for k in range(4):
                sh, _ = ps[k].state()
                if sh == 0 and ps[k].tenpai_since < 0: ps[k].tenpai_since = ps[k].ndisc
                if sh != 0: ps[k].tenpai_since = -1
        elif ty in ('end_kyoku', 'hora', 'ryukyoku'):
            pass
    return rows, deals

RID = [0]
VALCACHE = {}

def opp_info(o, k, oya, rw, dora, cands):
    sh, waits = o.state()
    st = 0
    nopen = len([m for m in o.melds if m[0] != 'ankan'])
    pay = {}
    furiten = False
    if sh == 0:
        st = 1 if o.riichi else (3 if nopen else 2)
        furiten = any(w in o.river for w in waits) or bool(o.temp_furiten & set(waits)) or o.riichi_furiten
        if not furiten:
            for w in waits:
                if w not in cands: continue
                key = (tuple(sorted(o.hand)), tuple((m[0], tuple(sorted(m[1]))) for m in o.melds), w, o.riichi, tuple(dora), k, oya, rw)
                if key not in VALCACHE:
                    win = [p for p in ['5mr','5pr','5sr'] if False]
                    wt = next(p for p in TILE_STR if t34(p) == w)
                    VALCACHE[key] = hand_value(o.hand, o.melds, wt, o.riichi, WIND[(k - oya) % 4], rw, dora)
                v = VALCACHE[key]
                if v > 0: pay[w] = v
    return dict(sh=sh, st=st, waits=waits, pay=pay, furiten=furiten, nopen=nopen, riichi=o.riichi,
                since=(o.ndisc - o.tenpai_since) if (sh == 0 and o.tenpai_since >= 0) else -1)

TILE_STR = [f'{n}{s}' for s in 'mps' for n in range(1,10)] + list('ESWNPFC')

def ukeire(a, remain):
    base = shanten(a); u = 0
    for t in cand_tiles(a):
        if remain[t] <= 0 or a[t] >= 4: continue
        a[t] += 1
        if shanten(a) < base: u += remain[t]
        a[t] -= 1
    return u

def decision(gi, kidx, a, me, ps, hand34, cands, tt, declaring, ev, i, oya, rw, dora, visible):
    RID[0] += 1
    opps = [opp_info(ps[(a+j)%4], (a+j)%4, oya, rw, dora, cands) for j in (1,2,3)]
    # actor view of remaining tiles
    vis = Counter(visible)
    for t in range(34): vis[t] += hand34[t]
    for j in (1,2,3):
        for m in ps[(a+j)%4].melds:
            pass  # meld tiles already counted when called
    remain = [4 - vis[t] for t in range(34)]
    after = {}
    for c in cands:
        hand34[c] -= 1; after[c] = shanten(hand34); hand34[c] += 1
    minsh = min(after.values())
    uke = {}
    for c in cands:
        if after[c] == minsh or c == tt:
            hand34[c] -= 1; uke[c] = ukeire(hand34, remain); hand34[c] += 1
    best = max(uke[c] for c in cands if after[c] == minsh)
    atk = [c for c in cands if after[c] == minsh and uke[c] == best]
    loss = {c: sum(o['pay'].get(c, 0) for o in opps) for c in cands}
    shape = {c: any(c in o['waits'] for o in opps if o['sh'] == 0) for c in cands}
    danger = {c: loss[c] > 0 for c in cands}
    safe = [c for c in cands if not danger[c]]
    safe_same = [c for c in safe if after[c] == minsh]
    # riichi-facing public classes
    rii = [ps[(a+j)%4] for j in (1,2,3) if ps[(a+j)%4].riichi]
    rii_idx = [j for j in range(3) if opps[j]['riichi']]
    cls = {}
    if rii:
        for c in cands:
            gen = all((c in r.river) or genbutsu_after(r, c, ps) for r in rii)
            if gen: cls[c] = 0
            else:
                sj = min(suji(c, set(r.river)) for r in rii)
                cls[c] = 1 if sj == 1 else (2 if sj == 2 else 3)  # 1 suji, 2 honor, 3 nonsuji
    rdanger = {c: sum(opps[j]['pay'].get(c, 0) for j in rii_idx) > 0 for c in cands}
    hdanger = {c: sum(opps[j]['pay'].get(c, 0) for j in range(3) if j not in rii_idx) > 0 for c in cands}
    dealt = False
    j = i + 1
    while j < len(ev) and ev[j]['type'] == 'dora': j += 1
    if j < len(ev) and ev[j]['type'] == 'hora' and ev[j].get('target') == a and ev[j]['actor'] != a: dealt = True
    return dict(rid=RID[0], ev=i, g=gi, k=kidx, actor=a, turn=me.ndisc + 1, dealer=int(a == oya), declaring=int(declaring),
        aopen=len([m for m in me.melds if m[0] != 'ankan']), ncand=len(cands), minsh=minsh, best_uke=best,
        opp_st=[o['st'] for o in opps], opp_sh=[o['sh'] for o in opps], opp_open=[o['nopen'] for o in opps],
        opp_nw=[len(o['waits']) for o in opps], opp_fur=[int(o['furiten']) for o in opps], opp_since=[o['since'] for o in opps],
        opp_legal=[int(bool(o['pay'])) for o in opps],
        ndanger=sum(danger.values()), nshape=sum(shape.values()),
        atk_danger=float(np.mean([danger[c] for c in atk])), atk_loss=float(np.mean([loss[c] for c in atk])),
        atk_rd=float(np.mean([rdanger[c] for c in atk])), atk_hd=float(np.mean([hdanger[c] for c in atk])),
        nsafe=len(safe), nsafe_same=len(safe_same),
        safe_same_uke=max([uke[c] for c in safe_same], default=-1),
        safe_min_sh=min([after[c] for c in safe], default=99),
        maxloss=max(loss.values()), meanloss_d=float(np.mean([loss[c] for c in cands if danger[c]])) if any(danger.values()) else 0.0,
        losses=[loss[c] for c in cands], afters=[after[c] for c in cands], cands=cands,
        act=tt, act_sh=after[tt], act_uke=uke.get(tt, -1), act_danger=int(danger[tt]), act_loss=loss[tt], act_atk=int(tt in atk),
        act_shape=int(shape[tt]), dealt=int(dealt),
        cls=[cls.get(c, -1) for c in cands], rdanger=[int(rdanger[c]) for c in cands], hdanger=[int(hdanger[c]) for c in cands])

def genbutsu_after(r, c, ps):
    return c in r.post  # passed by a riichi player after declaring: permanent furiten

def main(lo, hi, out, budget=160):
    """Append per game so a time-limited shell can resume. One file per worker."""
    import time
    tic = time.time()
    tf = tarfile.open(os.path.expanduser('~/mnt/DannyMaque/explanation/runs/a_20261221/human_eval_v1/test.tar'))
    ms = sorted([m for m in tf if m.isfile()], key=lambda m: m.name)
    done = set()
    if os.path.exists(out):
        for l in open(out):
            if l.startswith('{"game_done"'): done.add(json.loads(l)['game_done'])
    for gi in range(lo, hi):
        if gi in done: continue
        if time.time() - tic > budget: break
        RID[0] = gi * 100000
        ev = decode(tf.extractfile(ms[gi]).read())
        r, d = game(gi, ev)
        with open(out, 'a') as f:
            for x in r: f.write(json.dumps(x, separators=(',',':')) + '\n')
            for x in d: f.write(json.dumps({'dealin': x}) + '\n')
            f.write(json.dumps({'game_done': gi, 'name': ms[gi].name}) + '\n')
    print('progress', lo, hi, len(done), flush=True)

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
