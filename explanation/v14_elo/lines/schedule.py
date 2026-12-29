"""线内加密赛程：L-3、L0、L+3 其余 16 个时点共 48 个新快照，接到 D 主循环赛的 39 个模型上。

每桌 1 个新快照加 3 个主循环赛模型，同一副牌山四席轮座。每批里每个新快照打 26 桌，
两次把 39 个对手随机分成 13 组，所以每批内每个新快照遇到每个对手恰好 2 桌。跑完任意整批都均衡。
"""
import random
from collections import Counter

OLD_LINES = ("L-3", "L-2", "L-1", "L0", "L0b", "L+1", "L+2", "L+3")
REFS = ("pi0", "rl_v1", "it240", "M-DQN", "M-Deep", "M-CQL", "M-Unseen")
OLD = [f"{a}_{i:03d}" for a in OLD_LINES for i in (50, 100, 150, 200)] + list(REFS)
LINES = ("L-3", "L0", "L+3")
NEW = [f"{a}_{i:03d}" for a in LINES for i in range(10, 201, 10) if i % 50]
NAMES = OLD + NEW
WALLS, BATCHES = len(NEW) * 26, 320
ORIGIN, KEY, SEED = 740_000_000, 0x456C6F4C, 20261224


def batch(b, origin=ORIGIN, count=WALLS):
    rng = random.Random(SEED * 1000 + b)
    rows = []
    for m in range(len(OLD), len(NAMES)):
        for _ in range(2):
            p = rng.sample(range(len(OLD)), len(OLD))
            rows += [[m, *p[i:i + 3]] for i in range(0, len(OLD), 3)]
    rng.shuffle(rows)
    seats, seeds = [], []
    for j, row in enumerate(rows[:count]):
        for k in range(4):
            seats.append(row[k:] + row[:k])
            seeds.append((origin + b * WALLS + j, KEY))
    return seats, seeds


if __name__ == "__main__":
    assert len(OLD) == 39 and len(NEW) == 48 and len(set(NAMES)) == 87
    walls = set()
    for b in range(BATCHES):
        s, w = batch(b)
        assert (s, w) == batch(b) and len(s) == 4 * WALLS
        meet = Counter()
        for q in range(0, len(s), 4):
            assert len({x[0] for x in w[q:q + 4]}) == 1 and w[q][0] not in walls
            walls.add(w[q][0])
            assert len(set(s[q])) == 4 and s[q][0] >= 39 and max(s[q][1:]) < 39
            assert all(len({s[q + k][i] for k in range(4)}) == 4 for i in range(4))
            meet.update((s[q][0], x) for x in s[q][1:])
        assert len(meet) == 48 * 39 and set(meet.values()) == {2}
    print("PASS batches", BATCHES, "games/batch", 4 * WALLS, "per new model/batch", 104, "walls", min(walls), max(walls))
