"""Verify GPU continuation with the training policy using original v4 encodings.

The rules worker command follows --. This differential harness deliberately
retains one reference PlayerState per seat and is not a throughput benchmark.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import torch

TRAINING = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TRAINING/"selfplay_v2_20261119"),str(TRAINING/"selfplay/mjselfplay")]
from libriichi.state import PlayerState
from mjselfplay.branch import kyoku_lines
from mjselfplay.engines import load_policy, PolicyEngine, MortalOpponent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("fixture",type=Path)
    p.add_argument("policy",type=Path)
    p.add_argument("deals",type=Path)
    p.add_argument("snapshot",type=Path)
    p.add_argument("--roots-per-opponent",type=int,default=3)
    p.add_argument("worker",nargs=argparse.REMAINDER)
    a = p.parse_args()
    f = torch.load(a.fixture,map_location="cpu",weights_only=False)
    device = torch.device("cuda:0")
    learner = PolicyEngine(load_policy(a.policy,device),device,temperature=0)
    project = TRAINING.parent
    engines = {"self":learner}
    engines["snapshot:"+a.snapshot.stem]=PolicyEngine(load_policy(a.snapshot,device),device,temperature=0)
    for name,path in [("mortal_582500","models/baselines/mortal_community/mortal_582500.pth"),
                      ("danny_bestpoint","software/Model/checkpoint/model_bestpoint_danny.pth")]:
        engines[name] = MortalOpponent(project/path,device,name=name,temperature=0)
    rows, players, seats, rivals, forced, jobs = [],[],[],[],[],[]
    seeds=np.load(a.deals)["seeds"]
    for opponent in engines:
        seen = 0
        for i,g in enumerate(f["batch"]["game_ref"].tolist()):
            if f["specs"][g].name != opponent:
                continue
            lines = kyoku_lines(f["logs"][g][0].splitlines(),int(f["batch"]["event_idx"][i]))
            for move in f["selected"]["cand"][i][:2]:
                assert move >= 0
                states = [PlayerState(s) for s in range(4)]
                for line in lines:
                    for state in states:
                        state.update(line)
                rows.append(i); players.append(states); seats.append(f["logs"][g][1])
                rivals.append(opponent); forced.append(int(move))
                names = list(engines)
                jobs.append((lines,int(f["batch"]["seat"][i]),int(move),int(seeds[i]),
                             [0 if s in seats[-1] else names.index(opponent) for s in range(4)]))
            seen += 1
            if seen == a.roots_per_opponent:
                break
    cmd = a.worker[1:] if a.worker[0]=="--" else a.worker
    worker = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.PIPE,text=True,encoding="utf8")
    model_calls = {name:0 for name in engines}
    try:
        def send(x):
            worker.stdin.write(json.dumps(x)+"\n");worker.stdin.flush()
        send(rows)
        for step in range(512):
            msg = json.loads(worker.stdout.readline())
            if all(msg["done"]):
                if worker.wait(timeout=30): raise RuntimeError("GPU worker failed")
                from libriichi.arena import KyokuSim
                reference=KyokuSim().run(list(engines.values()),jobs)
                for i,(result,score) in enumerate(zip(reference,msg["scores"],strict=True)):
                    flags = tuple(msg[k][i] for k in ("pot","won","renchan","aborted"))
                    if result[0] or list(result[1])!=score or tuple(result[2:6])!=flags:
                        raise ValueError(f"branch {i}: Rust {result}, GPU {score} {flags}")
                print(dict(roots=rows, branches=len(rows), decisions=model_calls,matched_results=len(reference)))
                return
            actions = [84] * len(rows)
            batches = {name: [] for name in engines}
            for i,mapping in enumerate(msg["maps"]):
                if msg["done"][i]:
                    continue
                for e in msg["events"][i]:
                    for state in players[i]:
                        state.update(json.dumps(e))
                seat = msg["seats"][i]
                state = players[i][seat]
                obs, mask = state.encode_obs(4,False)
                native = np.asarray(mapping)
                if not np.array_equal(mask,native>=0):
                    raise ValueError(f"root {rows[i]} step {step}: mask mismatch {np.flatnonzero(mask!=(native>=0))}")
                if step == 0:
                    actions[i] = int(native[forced[i]])
                else:
                    name = "self" if seat in seats[i] else rivals[i]
                    batches[name].append((i, obs, mask))
            for name, batch in batches.items():
                if not batch:
                    continue
                indices, observations, masks = zip(*batch)
                engine = engines[name]
                moves = engine.react_batch(observations, masks, None)[0]
                model_calls[name] += len(indices)
                for i, move in zip(indices, moves, strict=True):
                    state = players[i][msg["seats"][i]]
                    actions[i] = msg["maps"][i][move]
                    if move == 42 and len(state.ankan_candidates()) + len(state.kakan_candidates()) > 1:
                        obs, mask = state.encode_obs(4, True)
                        actions[i] = 37 + int(engine.react_batch([obs], [mask], None)[0][0])
            if min(actions) < 0:
                raise ValueError("illegal model decision")
            send(actions)
        raise RuntimeError("round did not finish")
    finally:
        if worker.poll() is None: worker.terminate()


if __name__=="__main__":
    main()
