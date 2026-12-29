"""Export public-prefix scripts and Rust reference masks from a frozen branch batch."""
import argparse
import json
from pathlib import Path
import sys
import subprocess

import numpy as np
import torch

TRAINING = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(TRAINING/"selfplay_v2_20261119"), str(TRAINING/"selfplay/mjselfplay")]
from libriichi.state import PlayerState
from mjselfplay.branch import kyoku_lines


def tile(t):
    if t in ["5mr", "5pr", "5sr"]:
        return 34 + "mps".index(t[1])
    return 27 + "ESWNPFC".index(t) if len(t) == 1 else 9*"mps".index(t[1])+int(t[0])-1


def action(e):
    kind = e["type"]
    if kind == "dahai":
        return 71 if e["tsumogiri"] else tile(e["pai"])
    if kind == "chi":
        start = min(int(t[0]) for t in [e["pai"], *e["consumed"]])
        return 78 + 2*(int(e["pai"][0])-start) + any(t.endswith("r") for t in e["consumed"])
    if kind == "pon":
        return 75 + any(t.endswith("r") for t in e["consumed"])
    if kind in ("ankan", "kakan"):
        t = e["consumed"][0].removesuffix("r")
        return 37 + tile(t)
    return {"reach":72,"daiminkan":77}[kind]


def export(fixture, target, shuffle):
    data = torch.load(fixture, map_location="cpu", weights_only=False)
    batch = data["batch"]
    deals, masks, seats, scripts, hands, candidates = [], [], [], [], [], []
    live_remaining = []
    unknown_orders, seeds = [], []
    for row in range(len(batch["seat"])):
        game, seat, event = (int(batch[k][row]) for k in ("game_ref","seat","event_idx"))
        lines = kyoku_lines(data["logs"][game][0].splitlines(), event)
        events = list(map(json.loads, lines))
        start = events[0]
        state = PlayerState(seat)
        for line in lines:
            state.update(line)
        _, mask = state.encode_obs(4, False)
        deck = np.full(136,-1,dtype=np.int8)
        deck[84:] = [tile(t) for h in start["tehais"] for t in h]
        deck[9] = tile(start["dora_marker"])
        live, rinshan, dora = 83, 10, 7
        after_kan = False
        script = []
        for e in events[1:]:
            kind = e["type"]
            if kind == "tsumo":
                if after_kan:
                    deck[rinshan] = tile(e["pai"])
                    rinshan += 1
                    after_kan = False
                else:
                    deck[live] = tile(e["pai"])
                    live -= 1
            elif kind == "dora":
                deck[dora] = tile(e["dora_marker"])
                dora -= 2
            elif kind != "reach_accepted":
                script.append([e["actor"],action(e)])
                after_kan |= kind in ("ankan","kakan","daiminkan")
        total = np.array([4]*34+[1]*3)
        total[[4,13,22]] -= 1
        unseen = np.repeat(np.arange(37),total-np.bincount(deck[deck>=0],minlength=37))
        slots = [*range(live,13,-1), *range(rinshan,14), *range(dora,-1,-2), *range(8,-1,-2)]
        assert len(unseen) == len(slots) and np.all(deck[slots] == -1)
        unknown_orders.append((slots,unseen))
        base = (int(data["branch_config"]["seed"])*1000003 + int(data["iteration"])*7919) % (1<<61)
        seeds.append((base+(row+1)*1000003) % (1<<63))
        deals.append((deck, start["oya"], "ESWN".index(start["bakaze"])*4+start["kyoku"]-1,
                      np.array(start["scores"])//100, [start["honba"],start["kyotaku"]]))
        live_remaining.append(live)
        seats.append(seat)
        masks.append(mask)
        hands.append(list(state.tehai))
        scripts.append(script)
        candidates.append(data["selected"]["cand"][row])
    requests = "".join(f"{sd} {len(unseen)}\n" for sd,(_,unseen) in zip(seeds,unknown_orders))
    orders = subprocess.run([shuffle],input=requests,text=True,check=True,capture_output=True).stdout.splitlines()
    for (deck,*_), (slots,unseen), order in zip(deals,unknown_orders,orders,strict=True):
        deck[slots] = unseen[json.loads(order)]
    length = [len(s) for s in scripts]
    padded = np.full((len(scripts),max(length)+1,2),-1,dtype=np.int32)
    for i,script in enumerate(scripts):
        if script:
            padded[i,:len(script)] = script
    np.savez_compressed(target, **{f"d{i}":v for i,v in enumerate(zip(*deals))},
                        seats=seats, live_ix=live_remaining, masks=masks, hands=hands, script=padded, length=length,
                        candidates=candidates, seeds=seeds)


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("fixture")
    p.add_argument("target")
    p.add_argument("shuffle",help="wall_shuffle executable using the training engine's rand versions")
    a=p.parse_args()
    export(a.fixture,a.target,a.shuffle)
