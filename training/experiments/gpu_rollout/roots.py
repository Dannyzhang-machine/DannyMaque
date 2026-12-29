"""Prepare the first decision from independent four-player MJAI hands.

Only the starting hands, first draw and exposed dora enter a root. Unknown
wall positions are resampled; later events never enter a decision input.
"""
import json
import tarfile
from compression import zstd

import numpy as np


def tile(value):
    if value in ("5mr", "5pr", "5sr"):
        return 34 + "mps".index(value[1])
    if len(value) == 1:
        return 27 + "ESWNPFC".index(value)
    return 9 * "mps".index(value[1]) + int(value[0]) - 1


def recorded_deals(archive, count, seed):
    rng = np.random.default_rng(seed)
    pool = np.repeat(np.arange(34), 4)
    pool[[16, 52, 88]] = [34, 35, 36]
    totals = np.bincount(pool, minlength=37)
    decks, dealers, rounds, scores, counters = [], [], [], [], []
    with tarfile.open(archive, "r|") as records:
        for member in records:
            if not member.name.endswith(".mjai.json.zst"):
                continue
            content = zstd.decompress(records.extractfile(member).read())
            start = None
            for line in content.splitlines():
                event = json.loads(line)
                if event["type"] == "start_kyoku":
                    start = event
                elif start is not None and event["type"] == "tsumo":
                    if event["actor"] != start["oya"]:
                        raise ValueError("unexpected first draw")
                    deck = np.full(136, -1, dtype=np.int8)
                    deck[84:] = [tile(v) for hand in start["tehais"] for v in hand]
                    deck[83], deck[9] = tile(event["pai"]), tile(start["dora_marker"])
                    missing = totals - np.bincount(deck[deck >= 0], minlength=37)
                    deck[deck < 0] = rng.permutation(np.repeat(np.arange(37), missing))
                    decks.append(deck)
                    dealers.append(start["oya"])
                    rounds.append("ESWN".index(start["bakaze"]) * 4 + start["kyoku"] - 1)
                    scores.append([s // 100 for s in start["scores"]])
                    counters.append((start["honba"], start["kyotaku"]))
                    break
            if len(decks) == count:
                return tuple(map(np.asarray, (decks, dealers, rounds, scores, counters)))
    raise ValueError("archive has too few complete deals")
