"""Fixed plan. Blocks are 25 wall IDs, each with four rotations."""
from pathlib import Path
import json
HERE=Path(__file__).resolve().parent
lines=json.loads((HERE.parent/'v5_h_overnight/lineups.json').read_text())['lineups']
A,B='it240','rl_v1'
Q,P='q_g1a','pi0'
F='Clone_Furo'
others=['it240','saint3','rl_v1','S42','Clone_Menzen','m298k','m582500','MortalC']
common=['saint3','pi0','S42',F,'Clone_Menzen','m298k','m582500','MortalC']
SEED=2026112900
KEY=0x56323131
NEW=2612140000
NEW_KEY=0x56365452

def transfer():
    for i,t in enumerate(lines):
        if len(set(t)&{A,B})!=1: continue
        repl=[({A:B,B:A}).get(n,n) for n in t]
        for k in range(0,600,25):
            yield f'mixed/L{i:02d}/{k:04d}',repl,SEED+k,KEY
    for n in common:
        for k in range(200,600,25):
            for m in (A,B):
                yield f'hom/{m}__{n}/{k:04d}',[m,n,n,n],SEED+k,KEY

def target(lo=0,hi=32):
    # Each stripe contains 200 unique target walls and 8x25 unique control walls.
    # Source and successor always see the very same wall. No wall reused across trios.
    for s in range(lo,hi):
        for j,n in enumerate(others):
            for opp,k,offset in [(F,s*200+j*25,0),(n,s*25,6400+j*800)]:
                for m in (P,Q):
                    yield f'target/{m}__{opp}/{k:04d}',[m,opp,opp,opp],NEW+offset+k,NEW_KEY

def plan():
    rows=list(transfer())+list(target())
    assert len(rows)==1736==len(set(r[0] for r in rows))
    assert len(set(r[2] for r in target()))==512
    assert len(set(tuple(sorted(set(t)-{A,B})) for t in lines if len(set(t)&{A,B})==1))==18
    return rows

if __name__=='__main__':
    import time
    from collections import Counter
    jobs=plan()
    print('block plan',Counter(r[0].split('/')[0] for r in jobs))
    parts=HERE/'parts'
    done=[p for p in parts.glob('*/*/*.npz')]
    print('games completed',len(done)*100,Counter(p.parts[-3] for p in done))
    if done:
        stamps=sorted(p.stat().st_mtime for p in done)
        for window in [180,900,3600]:
            print(window,'seconds',sum(t>time.time()-window for t in stamps)*100,'matches')
        print('age of latest',round(time.time()-max(stamps),1))
