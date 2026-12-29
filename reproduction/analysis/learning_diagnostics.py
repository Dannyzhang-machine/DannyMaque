"""Recheck Section 4.2 from the local December 17 archives (NumPy, zstandard).

Run with Python from any directory. The archives are read in place. No models
are loaded and no match files or derived summaries are written.
"""
from collections import defaultdict
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import zstandard


ARCHIVES = Path(__file__).resolve().parents[2] / "server_archives" / "20261217"
POLICIES = ("pi0", "rl_v1", "rl_v2_final", "mortal_582500")
CRITICS = ("uq_vh_rl", "uq_vg_rl")


def records(archive, folder, suffix):
    with (ARCHIVES / archive).open("rb") as src, \
            zstandard.ZstdDecompressor().stream_reader(src) as stream, \
            tarfile.open(fileobj=stream, mode="r|", bufsize=2**20) as tar:
        for entry in tar:
            name = entry.name
            if entry.isfile() and name.startswith(folder) and name.endswith(suffix):
                yield name[len(folder):], tar.extractfile(entry).read()


def match_gains():
    ranks = defaultdict(dict)
    for name, raw in records("4080/records.tar.zst", "training/selfplay/runs/eval_rl_v2/parts/", ".json"):
        policy, seed = Path(name).stem.rsplit("_", 1)
        block = json.loads(raw)
        assert block["n_seeds"] == 25 and block["games"] == 100
        assert int(seed) == block["seed_start"] and int(seed) not in ranks[policy]
        ranks[policy][int(seed)] = block["avg_rank"]
    seeds = list(range(3_000_000, 3_010_000, 25))
    for a, b in [("pi0", "rl_v1"), ("v2_it250", "v2_it750")]:
        assert sorted(ranks[a]) == sorted(ranks[b]) == seeds
        x = np.array([ranks[a][s] - ranks[b][s] for s in seeds])
        margin = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
        print(f"{a} to {b}, gain {x.mean():+.6f} [{x.mean()-margin:+.6f}, {x.mean()+margin:+.6f}]")


def probe():
    columns = defaultdict(list)
    parts = []
    for name, raw in records("3090/decisions-and-results.tar.zst", "training/selfplay/runs/campaign/probe/", ".npz"):
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            if name == "rollout_positions.npz":
                positions = dict(z)
            elif name.startswith("rollout/part_"):
                assert not z["n_errors"] and np.isfinite(z["u"]).sum() == z["n_jobs"]
                parts.append((z["pos"], z["u"]))
            elif name.startswith("decisions/chunk_"):
                assert name == f"decisions/chunk_{len(columns['multi']):05d}.npz"
                columns["multi"].append(z["mask"].sum(1) >= 2)
                for key in ("game", "seat", "kyoku", "event_idx", "cand", *CRITICS):
                    columns[key].append(z[key])
                for policy in (*POLICIES, "v2_it250", "v2_it750"):
                    logits = z["lp_" + policy].astype(np.float32)
                    logits[~np.isfinite(logits)] = -np.inf
                    columns[policy].append(logits.argmax(1).astype(np.int8))
    d = {k: np.concatenate(v) for k, v in columns.items()}
    rows = positions["row"]
    for key in ("game", "seat", "kyoku", "event_idx"):
        np.testing.assert_array_equal(positions[key], d[key][rows])
    np.testing.assert_array_equal(np.sort(np.concatenate([i for i, _ in parts])), np.arange(len(rows)))
    u = np.full((*positions["cand"].shape, 16), np.nan)
    for ix, values in parts:
        u[ix] = values
    assert np.all(np.isfinite(u) == (positions["cand"] >= 0)[:, :, None])
    print(f"{len(parts)} rollout blocks, {len(rows)} positions, {np.isfinite(u).sum()} continuations")
    return d, positions, u


def comparisons():
    d, pos, u = probe()
    multi = d["multi"]
    changed = multi & (d["v2_it250"] != d["v2_it750"])
    disputed = multi & np.logical_or.reduce([d[k] != d["pi0"] for k in POLICIES[1:]])
    np.testing.assert_array_equal(disputed[pos["row"]], pos["contested"])
    print(f"Multiple moves {multi.sum()}, changed {changed.sum()} ({changed.sum()/multi.sum():.2%}), "
          f"disputed {disputed.sum()} ({disputed.sum()/multi.sum():.2%})")

    # As in mjeval.campaign, compare every other candidate to the first.
    # A position may contribute more than one pair. No winner is selected.
    cand = pos["cand"]
    j, k = np.nonzero(cand[:, 1:] >= 0)
    k += 1
    a, b = u[j, 0], u[j, k]
    delta = b - a
    y = delta.mean(1)
    clear = np.abs(y) > 2 * delta.std(1, ddof=1) / np.sqrt(delta.shape[1])
    # With independent walls the covariance term is zero. Estimate this
    # reference from the two marginal variances, without simulating new hands.
    paired = delta.var(1, ddof=1)
    independent = a.var(1, ddof=1) + b.var(1, ddof=1)
    rows = pos["row"][j]
    choices = d["cand"][rows]

    def predict(action, critic):
        match = choices == action[:, None]
        assert (match.sum(1) == 1).all()
        return d[critic][rows, match.argmax(1)]

    pred = {key: predict(cand[j, k], key) - predict(cand[j, 0], key) for key in CRITICS}
    # Descriptive means over sampled pairs, not frequencies in ordinary play.
    contested = pos["contested"][j]
    discards = (cand[j, 0] < 37) & (cand[j, k] < 37)
    for label, group in [("All incl. controls", j >= 0), ("Disputed", contested),
                         ("Disputed discards", contested & discards)]:
        keep = group & clear
        print(f"{label} | {group.sum()} pairs, {keep.sum()} above 2 SE")
        for key, x in pred.items():
            hits = (np.sign(x[keep]) == np.sign(y[keep])).sum()
            print(f"  {key} agrees on {hits}/{keep.sum()} ({hits/keep.sum():.2%})")
        vp, vi = paired[group].mean(), independent[group].mean()
        print(f"  mean variance of differences, paired {vp:.6f}, independent {vi:.6f}, reduction {1-vp/vi:.2%}")


if __name__ == "__main__":
    match_gains()
    comparisons()
