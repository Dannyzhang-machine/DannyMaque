"""D 主循环赛赛程：39 个冻结模型，所有四家组合打满 4 遍。

每遍 C(39,4)=82,251 桌，每桌一副独立牌山，四席循环轮座。同一组合四遍用四种不同的相对座次。
每遍内部打乱后切成 39 批，所以跑完任意整遍都是完整循环赛，单独一批也接近随机抽样。
"""
import random
from collections import Counter
from itertools import combinations, permutations

LINES = ("L-3", "L-2", "L-1", "L0", "L0b", "L+1", "L+2", "L+3")
STEPS = (50, 100, 150, 200)
REFS = ("pi0", "rl_v1", "it240", "M-DQN", "M-Deep", "M-CQL", "M-Unseen")
NAMES = [f"{a}_{i:03d}" for a in LINES for i in STEPS] + list(REFS)
LINEUPS = list(combinations(range(len(NAMES)), 4))
ORDERS = list(permutations((1, 2, 3)))
CYCLES, PER_CYCLE = 4, 39
BATCHES, WALLS = CYCLES * PER_CYCLE, len(LINEUPS) // PER_CYCLE
ORIGIN, KEY, SEED = 730_000_000, 0x456C6F44, 20261222

_rng = random.Random(SEED)
_order = [_rng.sample(range(6), CYCLES) for _ in LINEUPS]
_deck = [_rng.sample(range(len(LINEUPS)), len(LINEUPS)) for _ in range(CYCLES)]


def batch(b, origin=ORIGIN, count=WALLS):
    c, part = divmod(b, PER_CYCLE)
    seats, seeds = [], []
    for j in range(part * WALLS, part * WALLS + count):
        i = _deck[c][j]
        q = LINEUPS[i]
        row = [q[0], *(q[x] for x in ORDERS[_order[i][c]])]
        for k in range(4):
            seats.append(row[k:] + row[:k])
            seeds.append((origin + c * len(LINEUPS) + j, KEY))
    return seats, seeds


if __name__ == "__main__":
    n = len(NAMES)
    assert n == len(set(NAMES)) == 39 and WALLS * PER_CYCLE == len(LINEUPS)
    walls, seen, pairs, relative = set(), Counter(), Counter(), set()
    for c in range(CYCLES):
        tables = Counter()
        for b in range(c * PER_CYCLE, (c + 1) * PER_CYCLE):
            s, w = batch(b)
            for q in range(0, len(s), 4):
                assert len({x[0] for x in w[q:q + 4]}) == 1 and w[q][0] not in walls
                assert all(sorted(x) == sorted(s[q]) for x in s[q:q + 4])
                assert all(len({s[q + k][seat] for k in range(4)}) == 4 for seat in range(4))
                walls.add(w[q][0])
                tables[tuple(sorted(s[q]))] += 1
                z = s[q].index(min(s[q]))
                relative.add(tuple(s[q][z:] + s[q][:z]))
        assert len(tables) == len(LINEUPS) and set(tables.values()) == {1}
        for t in tables:
            seen.update(t)
            pairs.update(combinations(t, 2))
    assert len(relative) == CYCLES * len(LINEUPS)
    assert len(set(seen.values())) == len(set(pairs.values())) == 1 and len(pairs) == n * (n - 1) // 2
    print("PASS models", n, "batches", BATCHES, "games/batch", 4 * WALLS, "games", 4 * len(walls), "walls", min(walls), max(walls))
    print("games per model", 4 * seen[0], "shared games per pair", 4 * pairs[0, 1])
