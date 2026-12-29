"""Full four-seat common-wall C3 and D1 games, with atomic per-block outputs."""
import argparse
from functools import lru_cache
import time

import numpy as np
import torch

from settings import AI_MODEL, KEY, OUT, SEED, SPECS, TABLES, read, write
from census import write_npz
from common import BASE, KAN_SELECT_ROW, load_libriichi, stable, utilities
from dual_tournament import STAT_KEYS
from predict import load_predictor
from reader import RiskAwareReader, estimate_opponent_losses
from mjselfplay.evaluate import make_engine

BLOCK = 10
PILOT_GRID = [-24., -12., -6., -3., -1.5, -.75, 0., .75, 1.5, 3., 6., 12., 24.]


class RandomLegal:
    engine_type = "mortal"
    version = 4
    is_oracle = enable_rule_based_agari_guard = False
    enable_quick_eval = True
    name = "random"

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)

    def react_batch(self, obs, masks, invisible):
        legal = np.asarray(masks, dtype=bool)
        draws = self.rng.random(legal.shape)
        draws[~legal] = -1.
        draws[:,43] = np.where(legal[:,43],2.,-1.)
        return draws.argmax(1).tolist(), draws.tolist(), legal.tolist(), [True]*len(legal)


class Knob:
    engine_type = "mortal"
    version = 4
    is_oracle = enable_rule_based_agari_guard = False
    enable_quick_eval = True

    def __init__(self, base, predictor, delta, device):
        self.base, self.predictor, self.delta, self.device = base, predictor, delta, device
        self.name = base.name + "_knob"

    @torch.inference_mode()
    def react_batch(self, obs, masks, invisible):
        acts, qs, legal, greedy = self.base.react_batch(obs, masks, invisible)
        if self.delta == 0:
            return acts, qs, legal, greedy
        m = np.asarray(masks, dtype=bool)
        ix = [i for i,a in enumerate(acts) if a < 37 and m[i,:37].sum()>1
              and obs[i][KAN_SELECT_ROW,0] < .5]
        if ix:
            x = np.stack([obs[i] for i in ix])
            probs = self.predictor.predict_probs(torch.as_tensor(x, device=self.device))
            ron = probs["ron"].cpu().numpy().astype(np.float64)
            losses = estimate_opponent_losses(x)
            weights = ron / np.maximum(1e-30, ron.sum(axis=1,keepdims=True))
            risk = probs["any_ron"].cpu().numpy() * (losses[:,:,None] * weights).sum(1) / 1000.
            new = np.asarray(qs)[ix,:37] - self.delta * risk[:,BASE]
            actions = np.where(m[ix,:37],new,-np.inf).argmax(1)
            for k,i in enumerate(ix):
                acts[i] = int(actions[k])
                qs[i][:37] = new[k].tolist()
        return acts, qs, legal, greedy


@lru_cache(maxsize=3)
def engine(name, device):
    if name == "random":
        return RandomLegal()
    spec = SPECS[name]
    if spec.startswith("reader:"):
        return RiskAwareReader(spec.split(":",1)[1],device,name)
    return make_engine(spec, torch.device(device), name)


@lru_cache(maxsize=1)
def ai_predictor(device):
    return load_predictor(AI_MODEL,device)[0]


def cell_dir(stage, base, opponent, delta):
    suffix = "" if stage == "D1" else f"_{delta:+.8g}"
    return OUT / stage / "parts" / f"{base}__{opponent}{suffix}"


def game_arrays(raw, count, rotations):
    if len(raw) != count * len(rotations):
        raise ValueError("Incomplete common-wall block")

    def group(values, dtype):
        a = np.asarray(values, dtype=dtype)
        a = a.reshape((count, len(rotations)) + a.shape[1:])
        return np.repeat(a, 4, axis=1) if len(rotations) == 1 else a

    scores = group([r[0] for r in raw], "i4")
    # PyO3 can expose Rust [u8; 4] as a bytes object. Iterate the four seats
    # before asking NumPy to stack them, as for the list-based bindings.
    ranks = group([list(r[1]) for r in raw], "i1")
    if ranks.shape != (count, 4, 4) or not (np.sort(ranks, axis=2) == np.arange(4)).all():
        raise ValueError("Invalid per-seat ranks")
    if scores.shape != ranks.shape or not np.all(scores.sum(2) == 100000):
        raise ValueError("Invalid terminal scores")
    style = group([r[4] for r in raw], "i4")
    if style.shape != (*ranks.shape, len(STAT_KEYS)):
        raise ValueError("Invalid per-seat style statistics")
    return dict(scores=scores, ranks=ranks, saint3=utilities(scores, ranks)[1],
                hands=group([r[2] for r in raw], "i2"), draws=group([r[3] for r in raw], "i2"),
                style=style, style_keys=np.asarray(STAT_KEYS))


def play(stage, base, opponent, delta, start, count, device):
    dest = cell_dir(stage, base, opponent, delta) / f"{start:04d}.npz"
    if dest.is_file():
        return
    # Formal zero-knob and D1 use the same wall, seats, weights and format.
    if stage in ("D1","C3") and delta == 0 and start+count<=200 and base in ("it240","saint3"):
        other = "D1" if stage == "C3" else "C3"
        src = cell_dir(other,base,opponent,0.) / dest.name
        if src.is_file():
            import os
            dest.parent.mkdir(parents=True,exist_ok=True)
            try:
                os.link(src,dest)
            except FileExistsError:
                pass
            return
    champion = engine(opponent,device)
    focal = engine(base,device)
    if delta:
        focal = Knob(focal, ai_predictor(device), delta, device)
    for model in (champion,focal):
        if isinstance(model,RandomLegal):
            model.seed(stable("random",base,opponent,start))
    models = [champion] if focal is champion else [champion, focal]
    focal_idx = len(models)-1
    seed0 = SEED + (100000 if stage == "C3_pilot" else 0)
    seeds = np.arange(seed0+start, seed0+start+count, dtype=np.int64)
    single = focal is champion and base != "random"
    rotations = [0] if single else list(range(4))
    seats = [[focal_idx if s==r else 0 for s in range(4)] for _ in seeds for r in rotations]
    pairs = [(int(s),KEY) for s in seeds for _ in rotations]
    timer = time.monotonic()
    raw = load_libriichi().arena.Table(disable_progress_bar=True).play_with_stats(models,seats,pairs)
    write_npz(dest, seeds=seeds, **game_arrays(raw, count, rotations),
              elapsed=np.asarray(time.monotonic()-timer), unique_games=np.asarray(len(raw)))


def jobs(stage):
    if stage == "C3_pilot":
        cells = [("it240","S42",v) for v in PILOT_GRID]
        n = 50
    elif stage == "C3":
        grid = read(OUT/"C3_pilot"/"summary.json")["formal_deltas"]
        cells = [(a,b,float(d)) for a,b in [*(("it240",b) for b in TABLES),("saint3","S42")]
                 for d in grid]
        n = 500
    else:
        cells = [(a,b,0.) for a in SPECS for b in SPECS]
        n = 200
    return [(stage,a,b,d,start,min(BLOCK,n-start)) for a,b,d in cells for start in range(0,n,BLOCK)]


def run(stage, shard, shards, device):
    torch.set_num_threads(1)
    if not torch.cuda.is_available() and device.startswith("cuda"):
        raise RuntimeError("Expected CUDA device")
    todo = jobs(stage)
    count = 0
    import fcntl
    # A fast worker may steal unfinished blocks from a slower worker. File locks
    # are per block and are released by the OS on preemption.
    for j in [*todo[shard::shards], *todo]:
        stage,base,opp,d,start,n = j
        dest = cell_dir(stage,base,opp,d)/f"{start:04d}.npz"
        if dest.is_file():
            continue
        dest.parent.mkdir(parents=True,exist_ok=True)
        with dest.with_suffix(".lock").open("a") as lock:
            try:
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:
                continue
            if not dest.exists():
                play(stage,base,opp,d,start,n,device)
                count += 1
        if count==1 or count%10==0:
            print("arena",j,"completed blocks",count,flush=True)


def focal(a):
    return a[:,np.arange(4),np.arange(4)]


def collect(stage,base,opp,d,n):
    rank,s3=[],[]
    for start in range(0,n,BLOCK):
        with np.load(cell_dir(stage,base,opp,d)/f"{start:04d}.npz") as pack:
            expected=SEED+(100000 if stage=="C3_pilot" else 0)+start
            if not np.array_equal(pack["seeds"],np.arange(expected,expected+min(BLOCK,n-start))):
                raise ValueError("Common walls mismatch")
            rank.append(focal(pack["ranks"])+1)
            s3.append(focal(pack["saint3"]))
    return np.concatenate(rank), np.concatenate(s3)


def pilot(device):
    torch.set_num_threads(1)
    means = {v:float(collect("C3_pilot","it240","S42",v,50)[0].mean()) for v in PILOT_GRID}
    for sign in (-1,1):
        for _ in range(3):
            points=sorted([(abs(v),m-means[0.]) for v,m in means.items() if sign*v>=0])
            if any(.05<=loss<=.10 for scale,loss in points if scale):
                break
            crossed=[(a,b) for a,b in zip(points,points[1:]) if (a[1]-.075)*(b[1]-.075)<0]
            if crossed:
                (lo,l),(hi,h)=min(crossed,key=lambda ab:ab[1][0]-ab[0][0])
                extra=lo+(hi-lo)*np.clip((.075-l)/(h-l),.2,.8)
            else:
                extra=points[-1][0]*2
            value=round(sign*float(extra),5)
            if value in means:break
            for start in range(0,50,BLOCK):
                play("C3_pilot","it240","S42",value,start,BLOCK,device)
            means[value]=float(collect("C3_pilot","it240","S42",value,50)[0].mean())
    changes = {v:means[v]-means[0.] for v in means}
    def penalty(v):
        return max(.05-changes[v],0.,changes[v]-.10)
    options=[(n,p) for n in means if n<0 for p in means if p>0]
    neg,pos=min(options,key=lambda pair:(sum(penalty(v) for v in pair),
                abs(np.log(abs(pair[0])/pair[1])),sum(abs(changes[v]-.075) for v in pair)))
    grid=np.concatenate([np.linspace(neg,0.,4),np.linspace(0.,pos,4)[1:]])
    (OUT/"C3_pilot/README.md").write_text(f"# C3 scale pilot\n\n{len(means)*200} hanchan, 50 paired walls per setting. Selected endpoints {neg:g} and {pos:g}. Placement losses vs zero were {changes[neg]:.3f} and {changes[pos]:.3f}.\n",encoding="utf8")
    write(OUT/"C3_pilot"/"summary.json",dict(rank_by_delta=means,paired_rank_loss=changes,
          selected_endpoints=[neg,pos],both_endpoints_in_target=all(.05<=changes[v]<=.10 for v in (neg,pos)),
          formal_deltas=grid.tolist(),seeds=50,seat_rotations=4,pilot_games=len(means)*200))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("stage",choices=["C3_pilot","C3","D1","pick_scale"])
    parser.add_argument("--shard",type=int,default=0)
    parser.add_argument("--shards",type=int,default=1)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    if args.stage=="pick_scale":
        pilot(args.device)
    else:
        run(args.stage,args.shard,args.shards,args.device)
