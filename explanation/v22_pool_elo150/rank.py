"""整理成 games.npz，给出顺位排名。用法: python rank.py <输出目录>。误差按牌山整组重抽，一倍标准误。"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import schedule as S

UMA = {"雀圣三": (135, 65, -5, -255), "雀杰三": (95, 45, -5, -135)}
OWN = {"S3": UMA["雀圣三"], "J3": UMA["雀杰三"], "AVG": (1, 1 / 3, -1 / 3, -1), "J3R": (135, 5, -45, -95), "S3R": (255, 5, -65, -135)}


def bt(W, it=60):
    n = len(W); N = W + W.T; b = np.zeros(n)
    for _ in range(it):
        P = 1 / (1 + np.exp(b[None] - b[:, None])); g = (W - N * P).sum(1); H = N * P * (1 - P); np.fill_diagonal(H, 0)
        b += np.linalg.solve(np.diag(H.sum(1)) - H + 1 / n, g); b -= b.mean()
    return b * 400 / np.log(10)


def table(seats, rank, names, rounds=None, stats=None, boot=300):
    """→ 打印排名。seats、rank 为每场四席，连续四场是同一副牌山轮座。"""
    n, W, ref = len(names), len(seats) // 4, names.index("it240")  # Elo 以 it240 为 1500
    m, r = seats.reshape(W, 16).astype(int), rank.reshape(W, 16).astype(int)
    count = np.zeros((W, n, 4), np.int8)
    np.add.at(count, (np.arange(W)[:, None], m, r), 1)
    pairs = [(4 * g + a, 4 * g + b) for g in range(4) for a, b in itertools.permutations(range(4), 2)]
    cell = np.stack([m[:, a] * n + m[:, b] for a, b in pairs], 1)
    win = np.stack([r[:, a] < r[:, b] for a, b in pairs], 1)
    rng = np.random.default_rng(1)

    def one(w):
        c = np.tensordot(w, count, (0, 0)).astype(float)
        e = bt(np.bincount(cell.ravel(), (win * w[:, None]).ravel(), n * n).reshape(n, n))
        return c / c.sum(1, keepdims=True), 1500 + e - e[ref]

    p, e = one(np.ones(W))
    B = [one(rng.poisson(1, W).astype(float)) for _ in range(boot)]
    bp, be = np.array([b[0] for b in B]), np.array([b[1] for b in B])
    k = np.arange(1, 5)
    avg, bavg = p @ k, bp @ k
    if stats is not None:
        f = seats.ravel().astype(int); h = np.repeat(rounds, 4)
        sty = [100 * np.bincount(f, stats.reshape(-1, stats.shape[-1])[:, j], n) / np.bincount(f, h, n) for j in (0, 4, 9)]
    print(f"{len(seats)} 场，每个模型 {int(count.sum((0, 2)).min())} 到 {int(count.sum((0, 2)).max())} 场")
    print("名次 模型 平均顺位 ±  一位% 二位% 三位% 四位%  Elo ±  雀圣三分/场 ±  雀杰三分/场 ±" + ("  和了% 放铳% 副露%" if stats is not None else ""))
    for q, i in enumerate(np.argsort(avg), 1):
        s = f"{q:2d} {names[i]:16s} {avg[i]:.4f} {bavg[:, i].std():.4f}  " + " ".join(f"{100 * x:.2f}" for x in p[i]) + f"  {e[i]:.1f} {be[:, i].std():.1f}"
        for u in UMA.values():
            s += f"  {p[i] @ u:+.2f} {(bp[:, i] @ u).std():.2f}"
        print(s + ("  " + " ".join(f"{x[i]:.2f}" for x in sty) if stats is not None else ""))
    z = names.index("it240"); print("\n与 it240 相比：平均顺位差（负数更好）±、雀圣三分差（正数更好）±")

    def diff(i, j, u):
        return (p[i] - p[j]) @ u, ((bp[:, i] - bp[:, j]) @ u).std()
    for i in np.argsort(avg):
        if i != z:
            print(f"   {names[i]:16s} {diff(i, z, k)[0]:+.4f} {diff(i, z, k)[1]:.4f}   {diff(i, z, np.array(UMA['雀圣三']))[0]:+.2f} {diff(i, z, np.array(UMA['雀圣三']))[1]:.2f}")
    print("\n五条线按自己的计分，每场多得 ±：第 150 轮减第 35 轮、第 150 轮减 it240、第 35 轮减 it240；最后是平均顺位第 150 轮减第 35 轮（负数更好）±")
    for n, u in OWN.items():
        a, b = names.index(n + "@150"), names.index(n + "@35"); u = np.array(u)
        print(f"   {n:4s} " + "   ".join("{:+.3f} {:.3f}".format(*diff(x, y, u)) for x, y in ((a, b), (a, z), (b, z))) + "   {:+.4f} {:.4f}".format(*diff(a, b, k)))
    return avg, e


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    R = Path(sys.argv[1]); B = {}
    assert json.loads((R / "config.json").read_bytes())["names"] == S.NAMES
    for p in sorted(R.glob("raw/*/[0-9]*.json")):
        d = json.loads(p.read_bytes()); b = (d["seeds"][0][0] - S.ORIGIN) // S.WALLS; r = d["responses"]
        s, w = S.batch(b)
        assert d["seats"] == s and [tuple(x) for x in d["seeds"]] == w and b not in B and len(r) == len(s)
        B[b] = [np.array(s, "i1"), np.array([x[0] for x in r], "i4"), np.array([x[1] for x in r], "i1"), np.array([x[2] for x in r], "i2"), np.array([x[4] for x in r], "i4")]
    seats, score, rank, rounds, stats = [np.concatenate([B[b][i] for b in sorted(B)]) for i in range(5)]
    assert (np.sort(rank, 1) == np.arange(4)).all() and (np.diff(np.take_along_axis(score, np.argsort(rank, 1), 1), axis=1) <= 0).all()
    np.savez_compressed(R / "games.npz", seats=seats, score=score, rank=rank, rounds=rounds, stats=stats)
    print("批数", len(B), "/", S.BATCHES)
    table(seats, rank, S.NAMES, rounds, stats)
