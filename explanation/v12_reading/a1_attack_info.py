"""Does seeing the hidden hands change the attack side? Compare tile acceptance
counted from visible tiles with acceptance counted from the true wall
(visible tiles plus the three opponents' concealed hands removed)."""
import json, os, sys, time, tarfile
import a1_records as M

def decision(gi, kidx, a, me, ps, hand34, cands, tt, declaring, ev, i, oya, rw, dora, visible):
    vis = [visible[t] + hand34[t] for t in range(34)]
    hid = [0]*34
    for j in (1,2,3):
        for p in ps[(a+j)%4].hand: hid[M.t34(p)] += 1
    rv = [4 - vis[t] for t in range(34)]; rt = [4 - vis[t] - hid[t] for t in range(34)]
    after = {}
    for c in cands:
        hand34[c] -= 1; after[c] = M.shanten(hand34); hand34[c] += 1
    ms = min(after.values()); top = [c for c in cands if after[c] == ms]
    uv, ut = {}, {}
    for c in top:
        hand34[c] -= 1; uv[c] = M.ukeire(hand34, rv); ut[c] = M.ukeire(hand34, rt); hand34[c] += 1
    bv, bt = max(uv.values()), max(ut.values())
    av = [c for c in top if uv[c] == bv]; at = [c for c in top if ut[c] == bt]
    lost = (bt - max(ut[c] for c in av)) / bt if bt > 0 else 0.0
    opps = [M.opp_info(ps[(a+j)%4], (a+j)%4, oya, rw, dora, cands) for j in (1,2,3)]
    loss = {c: sum(o['pay'].get(c, 0) for o in opps) for c in cands}
    return dict(rid=0, actor=a, ev=i, g=gi, turn=me.ndisc+1, ms=ms, ntop=len(top), atk_change=int(not set(av) & set(at)),
                lost=lost, bv=bv, bt=bt, atk_danger=float(sum(loss[c] > 0 for c in av) / len(av)),
                safe_top=int(any(loss[c] == 0 for c in at)))

M.decision = decision

def main(lo, hi, out, budget=160):
    tic = time.time()
    tf = tarfile.open(os.path.expanduser('~/mnt/DannyMaque/explanation/runs/a_20261221/human_eval_v1/test.tar'))
    ms = sorted([m for m in tf if m.isfile()], key=lambda m: m.name)
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)['game_done'] for l in open(out) if l.startswith('{"game_done"')}
    for gi in range(lo, hi):
        if gi in done: continue
        if time.time() - tic > budget: break
        r, _ = M.game(gi, M.decode(tf.extractfile(ms[gi]).read()))
        with open(out, 'a') as f:
            for x in r: f.write(json.dumps(x, separators=(',',':')) + '\n')
            f.write(json.dumps({'game_done': gi}) + '\n')

if __name__ == '__main__':
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
