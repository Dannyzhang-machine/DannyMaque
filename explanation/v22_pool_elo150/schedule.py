"""五模型池练到第 150 轮后的循环赛：14 个模型，所有四家组合全打，不抽样。

一遍是 C(14,4)=1,001 桌，每桌一副独立牌山，四席轮座。同一组合的六种相对座次轮流用，每六遍各用一次。
三遍一批，跑完任意整批都均衡。
"""
import random
from itertools import combinations, permutations

NEW = ("S3", "J3", "AVG", "J3R", "S3R")
REFS = ("it240", "saint3", "rl_v1", "danny_bestpoint")
NAMES = [f"{n}@{r}" for r in (150, 35) for n in NEW] + list(REFS)
LINEUPS = list(combinations(range(len(NAMES)), 4))
ORDERS = list(permutations((1, 2, 3)))
PER_BATCH, BATCHES = 3, 30
WALLS = PER_BATCH * len(LINEUPS)
ORIGIN, KEY, SEED = 771_000_000, 0x506F6F6C, 20261226


def batch(b, origin=ORIGIN, count=WALLS):
    rows = []
    for c in range(b * PER_BATCH, (b + 1) * PER_BATCH):
        for i, q in enumerate(LINEUPS):
            o = random.Random(SEED * 1000 + i * 1_000_003 + c // 6).sample(ORDERS, 6)[c % 6]
            rows.append([q[0], *(q[x] for x in o)])
    random.Random(SEED + b).shuffle(rows)
    seats, seeds = [], []
    for j, row in enumerate(rows[:count]):
        for k in range(4):
            seats.append(row[k:] + row[:k])
            seeds.append((origin + b * WALLS + j, KEY))
    return seats, seeds


if __name__ == "__main__":
    from collections import Counter
    walls, rel, tables = set(), Counter(), Counter()
    for b in range(BATCHES):
        s, w = batch(b)
        assert len(s) == 4 * WALLS and (s, w) == batch(b)
        here = Counter()
        for q in range(0, len(s), 4):
            assert len({x[0] for x in w[q:q + 4]}) == 1 and w[q][0] not in walls
            walls.add(w[q][0])
            assert all(len({s[q + k][i] for k in range(4)}) == 4 for i in range(4))
            z = s[q].index(min(s[q]))
            rel[tuple(s[q][z:] + s[q][:z])] += 1
            here[tuple(sorted(s[q]))] += 1
        assert len(here) == len(LINEUPS) and set(here.values()) == {PER_BATCH}
        tables += here
    assert len(rel) == 6 * len(LINEUPS) and set(rel.values()) == {PER_BATCH * BATCHES // 6}
    n = 4 * len(walls)
    print("PASS games", n, "per model", 4 * n // len(NAMES), "walls", min(walls), max(walls))
