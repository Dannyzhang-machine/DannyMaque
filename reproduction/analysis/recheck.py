"""Read the original B training and decision archives. Run from the repo root.
Requires NumPy and zstandard. All output goes to stdout. No simulation.
"""
from collections import defaultdict
from pathlib import Path
import io
import json
import tarfile

import numpy as np
import zstandard

ARCHIVE = Path(__file__).resolve().parents[2] / "server_archives" / "20261217"


def records(path, match):
    with open(ARCHIVE / (path + ".tar.zst"), "rb") as raw, \
            zstandard.ZstdDecompressor().stream_reader(raw) as src, \
            tarfile.open(mode="r|", fileobj=src, bufsize=2**20) as tar:
        for member in tar:
            if member.isfile() and match(member.name):
                yield member.name, tar.extractfile(member).read()


def paired(x):
    x = np.asarray(x)
    hw = 1.96 * x.std(ddof=1) / np.sqrt(len(x))
    return np.round([x.mean(), x.mean()-hw, x.mean()+hw], 6)


def training():
    metrics = {}
    comparisons = defaultdict(dict)
    for host in ("3090", "4080"):
        for name, data in records(host + "/records", lambda s: s.startswith("training/") and "/runs/" in s
                                  and (s.endswith("/metrics.jsonl") or "/eval" in s and s.endswith(".json") and "/parts/" not in s)):
            run = name.split("/runs/")[-1]
            parts = run.split("/")
            if len(parts) == 2 and parts[1] == "metrics.jsonl":
                metrics[parts[0]] = [json.loads(x) for x in data.splitlines() if x.strip()]
            if len(parts) == 3 and parts[1].startswith("eval") and name.endswith(".json"):
                a = json.loads(data)
                if "blocks" in a and "champion" in a:
                    comparisons[run.rsplit("/", 1)[0]][Path(name).stem] = a
    for name in ("rl_gae", "rl_v2"):
        vals = [r for r in metrics[name] if "eval" in r]
        assert [v["iteration"] for v in vals] == list(range(50, 1001, 50))
        b = np.array([v["eval"]["mortal_582500"]["blocks"] for v in vals])
        print(name, len(metrics[name]), "20 checks", b.mean(1), "gain by half", paired(b[:10].mean(0) - b[10:].mean(0)))
    for run, models in comparisons.items():
        if len(models) != 2:
            continue
        ref, new = sorted(models, key=lambda k: k not in ("rl_v1", "v1"))
        a, b = models[ref], models[new]
        assert all(a[k] == b[k] for k in ("seed_start", "block", "champion", "n_seeds"))
        print(run, ref, new, a["games"], paired(np.subtract(a["blocks"], b["blocks"])))
    for key in ("rl_v3", "rl_v4", "rl_v5b_20261109", "v2_candidate_20261116",
                "v2_candidate_resume91_to20h", "resume140_nokl", "resume140_40h", "to300_E1BPYQ"):
        rows = [r["branch"] for r in metrics[key]]
        print(key, len(rows), {k: sum(r.get(k, 0) for r in rows) for k in ("positions", "jobs", "errors", "control_selected")},
              "average GAE weight", np.mean([r["pg_frac"] for r in rows]))
    early = metrics["v2_candidate_20261116"] + metrics["v2_candidate_resume91_to20h"]
    assert [r["iteration"] for r in early] == list(range(1, 141))
    obs = [s for r in early for s in r["branch"]["vs_gae"].values()]
    n, g, h, gg, hh, gh = np.sum([[s[k] for k in ("n", "g", "r", "gg", "rr", "gr")] for s in obs], axis=0)
    sg, sh = np.sqrt(gg/n-(g/n)**2), np.sqrt(hh/n-(h/n)**2)
    print("same actions", n, "sd", sg, sh, "correlation", (gh/n-g*h/n/n)/(sg*sh))


def choices():
    names = ("v2_it250", "v2_it500", "v2_it750", "rl_v2_final")
    decisions = []
    for file, data in records("3090/decisions-and-results", lambda s: "/campaign/probe/decisions/chunk_" in s):
        with np.load(io.BytesIO(data)) as z:
            valid = z["mask"].sum(1) >= 2
            decision = []
            for name in names:
                p = z["lp_"+name][valid].astype(np.float32)
                p[~np.isfinite(p)] = -np.inf
                top = np.partition(p, -2, axis=1)[:, -2:]
                decision.append((p.argmax(1), np.exp(top[:, 0]) >= .05, top[:, 0] == top[:, 1]))
            decisions.append(np.array(decision, dtype=np.int8))
    assert len(decisions) == 268
    action, uncertain, tied = np.concatenate(decisions, axis=2).transpose(1, 0, 2)
    for i in range(2):
        a, b, c = action[i:i+3]
        mask = uncertain[i].astype(bool)
        flip = a != b
        print(names[i], names[i+2], "all, uncertain, changed, changed in uncertain",
              len(a), mask.sum(), (a!=c).sum(), ((a!=c)&mask).sum())
        print("changed by midpoint, returned, stayed, other", flip.sum(), (flip&(a==c)).sum(),
              (flip&(b==c)).sum(), (flip&(b!=c)&(a!=c)).sum())
        nt = flip & ~tied.any(0)
        print("return rate excluding ties", (a[nt]==c[nt]).mean())


def candidates():
    # One frozen trajectory policy. Keep the separately sampled K=4 run separate.
    records_by_group = defaultdict(list)
    for file, data in records("4080/rollouts", lambda s: "/diagnosis/data/chunk_" in s or "/headroom/test/chunk_" in s):
        with np.load(io.BytesIO(data)) as z:
            cand = z["cand"][:, :2]
            valid = np.take_along_axis(z["mask"], cand, axis=1)
            assert valid.all() and (cand >= 0).all()
            main = "/diagnosis/data/" in file
            p = z["top_p"]
            u = z["u"][:, :2].astype(float).mean(2)
            d = u[:, 0] - u[:, 1]
            assert np.isfinite(d).all()
            group = ~z["control"].astype(bool)
            assert np.array_equal(group, p[:, 1] >= .05)
            disc = (cand < 37).all(1)
            gh = [z[key][:, 1] > z[key][:, 0] for key in ("u_qg", "u_qh")]
            for label, use in [("uncertain", group), ("control", ~group), ("uncertain discard", disc & group),
                               ("control discard", disc & ~group)]:
                records_by_group[main, label].append([use.sum(), d[use].sum(), *[-d[use & test].sum() for test in gh]])
    for (main, label), blocks in records_by_group.items():
        n = len(blocks)
        assert n == (110 if main else 2)
        x = np.asarray(blocks)
        if not x[:,0].sum():
            continue
        print("K", 2 if main else 4, label, int(x[:,0].sum()), "lead, switch using global Q, switch using public Q")
        print(x[:,1:].sum(0)/x[:,0].sum())
        if main:
            w = np.random.default_rng(412).multinomial(n, np.full(n, 1/n), size=4000)
            sums = w @ x
            print("95% by block", np.quantile(sums[:,1:]/sums[:, :1], [.025, .975], axis=0))


if __name__ == "__main__":
    training()
    choices()
    candidates()
