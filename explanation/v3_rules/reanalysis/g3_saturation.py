"""G3 (spec docs/design/G_story_completion_spec.md): does (linear - probit)
interaction share grow with (rating spread / single-game SD)^2? No new games:
reads E2 (mahjong nonrandom9, k merges) and E4 (race sigma=0.1/1/10, connect4)
summaries.

x (primary) = k * (rating_spread / sigma_single)^2 at k=1, i.e. the squared
spread-to-noise ratio of a k-game sum under additive scores (means grow k,
SD grows sqrt k). x_emp (E4 only, secondary) uses the k-merged rank matrix
itself: its fitted rating spread over its own single-group SD, with the SD
recovered from the reported noise share (total = var(cell means)/(1-noise)).
y = linear interaction share - probit interaction share at the same k.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "explanation/v3_rules"))
from common import kappa  # noqa: E402

E4 = ROOT / "paper/data_summaries/20261204_rules_games/E4_cross_game/summary.json"
E2 = ROOT / "paper/data_summaries/20261204_rules_games/E2_luck/summary.json"
OUT = ROOT / "paper/data_summaries/20261206_G_story/G3"


def fit(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, icept = np.polyfit(x, y, 1)
    r2 = 1 - np.sum((y - (slope*x + icept))**2) / np.sum((y - y.mean())**2)
    s0 = float(x @ y / (x @ x))  # through origin
    r2_0 = 1 - np.sum((y - s0*x)**2) / np.sum((y - y.mean())**2)
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    rho = float(np.corrcoef(rx, ry)[0, 1])
    return dict(n=len(x), slope=float(slope), intercept=float(icept), r2=float(r2),
                slope_origin=s0, r2_origin=float(r2_0), spearman=rho)


def main():
    e4, e2 = json.loads(E4.read_text("utf-8")), json.loads(E2.read_text("utf-8"))
    pts = []
    for g in ("race0.1", "race1", "race10", "connect4"):
        row = e4["games"][g]
        r1 = row["rank"]["rating_spread/sigma_single"]
        for k, d in row["dial"].items():
            m = np.asarray(d["rank_matrix"])
            off = ~np.eye(len(m), dtype=bool)
            s = kappa.summarize(m, m[None], np.arange(len(m)))
            sd = np.sqrt(m[off].var() / (1 - d["noise_share"])) if d["noise_share"] < 1 else None
            pts.append(dict(game=g, k=int(k), x=int(k)*r1**2, x_emp=(s["rating_spread"]/sd)**2 if sd else None,
                            linear=d["linear"], probit=d["probit"], y=d["linear"]-d["probit"]))
    # Mahjong single-game SD from the D1 raw ranks, exactly as analyze_e4.mahjong_rows does.
    sys.path.insert(0, str(ROOT / "explanation/v3_rules/cross_game"))
    from protocol import dispersion
    idx = e2["subsets"]["nonrandom9"]
    lin1 = e2["results"]["1"]["linear"]
    with np.load(ROOT / "explanation/v3_rules/data/D1_all.npz", allow_pickle=False) as blocks:
        assert blocks["names"].tolist() == e2["names"]
        focal = 1.5 - blocks["ranks"].diagonal(axis1=-2, axis2=-1)
    np.testing.assert_allclose(focal.mean(axis=(-2, -1)), lin1["matrix"], atol=1e-12)
    sigma, _ = dispersion(np.asarray(lin1["matrix"])[np.ix_(idx, idx)], (focal[np.ix_(idx, idx)]**2).mean(axis=(-2, -1)))
    mj = lin1["subsets"]["nonrandom9"]["rating_spread"] / sigma
    print(f"mahjong nonrandom9: rating spread {lin1['subsets']['nonrandom9']['rating_spread']:.4f}, sigma_single {sigma:.4f}, ratio {mj:.4f}")
    for k in e2["ks"]:
        lin = e2["results"][str(k)]["linear"]["subsets"]["nonrandom9"]["interaction_share"]
        pro = e2["results"][str(k)]["probit"]["subsets"]["nonrandom9"]["interaction_share"]
        pts.append(dict(game="mahjong_nonrandom9", k=k, x=k*mj**2, x_emp=None, linear=lin, probit=pro, y=lin-pro))
    x = [p["x"] for p in pts]; y = [p["y"] for p in pts]
    games = sorted({p["game"] for p in pts})
    res = dict(definition=__doc__, sources=[str(E4.relative_to(ROOT)), str(E2.relative_to(ROOT))],
               points=pts, pooled=fit(x, y),
               pooled_log1p_x=fit(np.log1p(x), y),
               per_game={g: fit([p["x"] for p in pts if p["game"] == g], [p["y"] for p in pts if p["game"] == g]) for g in games})
    e4pts = [p for p in pts if p["x_emp"] is not None]
    res["pooled_x_emp_e4"] = fit([p["x_emp"] for p in e4pts], [p["y"] for p in e4pts])
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for p in pts:
        print(f"{p['game']:20s} k={p['k']:3d} x={p['x']:9.3f} x_emp={p['x_emp'] if p['x_emp'] is None else round(p['x_emp'],3)} lin={p['linear']:.4f} probit={p['probit']:.4f} y={p['y']:+.4f}")
    for key in ("pooled", "pooled_log1p_x", "pooled_x_emp_e4"):
        print(key, {a: round(b, 4) for a, b in res[key].items()})
    for g, f in res["per_game"].items():
        print(g, {a: round(b, 4) for a, b in f.items()})


if __name__ == "__main__":
    main()
