"""Index the original tar members once and count style events by player and game."""
import argparse
import io
import json
import os
import tarfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zstandard

from settings import HIST, OUT, archive, read, write

IDX = OUT / "index"
CHUNK = 400


def raw_game(stream, offset, size, decoder):
    stream.seek(offset)
    with decoder.stream_reader(io.BytesIO(stream.read(size))) as reader:
        return reader.read()


def decode(raw):
    return json.loads(b"[" + b",".join(raw.splitlines()) + b"]")


def style(events):
    # Per seat: hands, opened, riichi, riichi-faced, pushed, rank, final score.
    names = events[0].get("names", [])
    if len(names) != 4 or len(set(names)) != 4 or not all(names):
        return None
    rows = [[0] * 7 for _ in range(4)]
    scores = None
    sticks = 0
    for e in events:
        kind = e["type"]
        actor = e.get("actor")
        if kind == "start_kyoku":
            scores = list(e["scores"])
            sticks = int(e.get("kyotaku", 0))
            rivers = [set() for _ in rows]
            opened = [False] * 4
            reached = set()
            for row in rows:
                row[0] += 1
        elif kind == "dahai":
            tile = e["pai"].removesuffix("r")
            if reached and actor not in reached:
                rows[actor][3] += 1
                rows[actor][4] += any(tile not in rivers[j] for j in reached)
            rivers[actor].add(tile)
        elif kind == "reach_accepted":
            reached.add(actor)
            rows[actor][2] += 1
            scores[actor] -= 1000
            sticks += 1
            if e.get("scores") is not None:
                scores = list(e["scores"])
        elif kind in ("chi", "pon", "daiminkan") and not opened[actor]:
            opened[actor] = True
            rows[actor][1] += 1
        elif kind in ("hora", "ryukyoku"):
            if "scores" in e:
                scores = list(e["scores"])
            else:
                scores = [a+b for a, b in zip(scores, e["deltas"])]
            if kind == "hora":
                sticks = 0
        elif kind == "end_game" and "scores" in e:
            scores = list(e["scores"])
    if scores is None or events[-1]["type"] != "end_game":
        raise ValueError("Incomplete hanchan")
    order = sorted(range(4), key=lambda seat: (-scores[seat], seat))
    if sum(scores) != 100000 and sum(scores) + 1000 * sticks == 100000:
        scores[order[0]] += 1000 * sticks
    for place, seat in enumerate(order, 1):
        rows[seat][5:] = [place, scores[seat]]
    return names, rows


def write_npz(path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    tmp.replace(path)


def scan_part(job):
    year, part, records = job
    dest = IDX / f"{year}_{part:04d}.npz"
    if dest.is_file():
        return
    names = {}
    players, fields, refs, times = [], [], [], []
    decoder = zstandard.ZstdDecompressor()
    with archive(year).open("rb") as stream:
        for offset, size, timestamp in records:
            result = style(decode(raw_game(stream, offset, size, decoder)))
            if result is None:
                continue
            seats, stats = result
            players.append([names.setdefault(v, len(names)) for v in seats])
            fields.append(stats)
            refs.append((offset, size))
            times.append(timestamp)
    write_npz(dest, names=np.asarray(list(names), dtype=str), players=np.asarray(players, dtype="i4"),
              fields=np.asarray(fields, dtype="i4"), refs=np.asarray(refs, dtype="i8"),
              times=np.asarray(times, dtype=str))


def index(workers):
    for year in (2026, 2024, 2025):
        path = IDX / f"offsets_{year}.json"
        if not path.exists():
            with tarfile.open(archive(year), mode="r:") as tar:
                records = [(m.offset_data, m.size, Path(m.name).name) for m in tar if m.isfile()]
            write(path, records)
        records = read(path)
        jobs = [(year, start//CHUNK, records[start:start+CHUNK]) for start in range(0, len(records), CHUNK)
                if not (IDX / f"{year}_{start//CHUNK:04d}.npz").exists()]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(scan_part, jobs), 1):
                if i == 1 or i % 50 == 0:
                    print("indexed", year, i, "/", len(jobs), flush=True)


def cohort():
    mapping = {}
    counts = defaultdict(lambda: np.zeros((2, 8), dtype=np.int64))
    future = defaultdict(list)
    for year in (2024, 2025, 2026):
        for path in sorted(IDX.glob(f"{year}_*.npz")):
            with np.load(path) as d:
                names, players, fields = d["names"], d["players"], d["fields"]
                period = int(year == 2026)
                expanded = np.concatenate([np.ones((*players.shape, 1), dtype=np.int64), fields], axis=2)
                sums = np.zeros((len(names), 8), dtype=np.int64)
                np.add.at(sums, players.ravel(), expanded.reshape(-1, 8))
                for name, row in zip(names.tolist(), sums):
                    counts[name][period] += row
                if period:
                    for stamp, seat_ids, values in zip(d["times"], players, fields):
                        for i, v in zip(seat_ids, values):
                            future[names[i]].append((str(stamp), v[:5].tolist()))
    profile = read(HIST / "human_profile.json")
    selected = profile["selected_map"]
    eligible = {k for k,v in counts.items() if v[0,0]>=100 and v[1,0]>=30}
    if not set(selected).issubset(eligible):
        raise ValueError("The selected specialists do not match the cross-year population")
    expected = profile["test_retest_correlations"]["call_rate"]["n"]
    if len(eligible)!=expected:
        raise ValueError(("Cross-year census differs from the original profile",len(eligible),expected))
    mapping.update(selected)
    for i, name in enumerate(sorted(eligible-set(selected)), 1):
        mapping[name] = f"P{i:04d}"
    details = {mapping[k]: dict(history=v[0].tolist(), future=v[1].tolist(), paired=bool(v[1,0]>=30))
               for k,v in counts.items() if k in mapping and v[0,0]>=100}
    write(IDX / "player_ids.private.json", mapping)
    write(IDX / "players.json", details)
    write(IDX / "cohort_counts.json",dict(history_100=int(sum(v[0,0]>=100 for v in counts.values())),
                                         paired_100_30=len(eligible)))
    return counts, future, mapping, details


def recognition(counts, future, mapping, players):
    from scipy.optimize import minimize
    from scipy.special import betaln, betainc
    import matplotlib.pyplot as plt
    pairs = [(1, 0), (2, 0), (4, 3)]
    metrics = ["call", "riichi", "push"]
    all_hist = np.array([v[0,1:6] for v in counts.values() if v[0,0]])
    paired = sorted(k for k in mapping if mapping[k] in players and players[mapping[k]]["paired"])
    history = np.array([counts[k][0,1:6] for k in paired])
    fits, groups = {}, {}
    for (num, den), metric in zip(pairs, metrics):
        hits, trials = all_hist[:,num], all_hist[:,den]
        eligible = trials > 0
        h, n = hits[eligible], trials[eligible]
        def nll(log_ab):
            a, b = np.exp(log_ab)
            return -(betaln(h+a, n-h+b) - betaln(a,b)).sum()
        opt = minimize(nll, np.log([10., 25.]), method="Nelder-Mead",
                       options={"maxiter":1200, "xatol":1e-6, "fatol":1e-4})
        if not opt.success:
            raise ValueError((metric, opt.message))
        a,b = np.exp(opt.x)
        hist_rate = history[:,num] / np.maximum(1, history[:,den])
        cuts = np.quantile(hist_rate, [1/3, 2/3])
        fits[metric] = dict(alpha=float(a), beta=float(b), icc=float(1/(1+a+b)), cuts=cuts.tolist())
        groups[metric] = np.searchsorted(cuts, hist_rate)
    ns = [5,10,20,50,100,200]
    curves = []
    for n in ns:
        ids = [i for i,k in enumerate(paired) if len(future[k]) >= n]
        correct = Counter()
        for i in ids:
            games = sorted(future[paired[i]], key=lambda x:x[0])[:n]
            vals = np.sum([v for _,v in games], axis=0)
            joint = 1.
            for (num,den), m in zip(pairs, metrics):
                f = fits[m]
                a, b = f["alpha"]+vals[num], f["beta"]+vals[den]-vals[num]
                probs = np.diff([0., *betainc(a,b,f["cuts"]), 1.])
                p = probs[groups[m][i]]
                correct[m] += int(p >= 0.90)
                joint *= p
            correct["joint"] += int(joint>=0.9)
        curves.append(dict(n=n, eligible=len(ids), correct=dict(correct),
                           fraction={m:correct[m]/len(ids) if ids else None for m in metrics+["joint"]}))
    out = OUT / "C1"
    out.mkdir(parents=True,exist_ok=True)
    crossings = {m:{str(t):next((p["n"] for p in curves if (p["fraction"][m] or 0)>=t),None)
                      for t in [0.5,0.8]} for m in metrics+["joint"]}
    fit = dict(priors=fits, curves=curves, crossings=crossings, paired_players=len(paired),
               definition="Separate historical tertiles per rate. Joint = recovery of the historical three-rate tertile vector at posterior probability >=0.90 under independent beta marginals. First n in filename time order; ties sorted by complete game ID. Denominator = players with >=n future games.")
    for m in metrics+["joint"]:
        plt.plot(ns,[p["fraction"][m] for p in curves],marker="o",label=m)
    plt.xlabel("Observed 2026 hanchan"); plt.ylabel("Correctly identified fraction")
    plt.ylim(0,1); plt.legend(); plt.tight_layout(); plt.savefig(out/"recognition.png"); plt.close()
    (out/"README.md").write_text(f"# C1\n\n{len(paired)} cross-year players. The number eligible at each observation count, per-rate recognition, joint recognition and 50% / 80% crossings are in summary.json. A null crossing was not reached on the observed grid.\n",encoding="utf8")
    write(out/"summary.json",fit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=6)
    args = parser.parse_args()
    index(args.workers)
    recognition(*cohort())
