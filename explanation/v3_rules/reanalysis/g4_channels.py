"""Quick channel quantities for the rule-derived interaction bound (no new games).

Bound shape (to be proven separately): interaction <= c1*delta_signal + c2*p_swap + c3*(Delta/sigma)^2.
Here we only measure the three data-dependent quantities on existing data.

1. delta_signal: how much the meaning of a public signal depends on the sender's strategy.
   Mahjong (D1 focal-seat counters, nonrandom9): P(tenpai | riichi) = 1 for every strategy by rule;
   proxy for remaining hand-quality leakage = spread across strategies of P(win | riichi),
   P(deal-in | riichi), P(win | call), and mean win points. Kuhn4 (E4 pool, exact):
   P(card >= 3 | bet) per style that ever bets, for the original and the honest rule.
2. p_swap: probability that a third party's typical targeted transfer (mean deal-in payment in D1)
   would flip the final order of a given pair of players; D1 strong-pool cells, all ordered pairs.
3. (Delta/sigma)^2 at k=1 and the saturation term (linear - probit) from G3.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "paper/data_summaries/20261206_G_story/G4_channels"
sys.path.insert(0, str(ROOT / "explanation/v3_rules/cross_game"))


def mahjong():
    d = np.load(ROOT / "explanation/v3_rules/data/D1_all.npz")
    names, keys, style = d["names"].tolist(), d["style_keys"].tolist(), d["style"]
    idx = [i for i, n in enumerate(names) if n != "random"]
    k = {n: keys.index(n) for n in keys}
    rows = {}
    for i in idx:
        # focal seat counters over all opponents (nonrandom only), walls, rotations
        f = np.stack([style[i, idx, :, r, r] for r in range(4)]).sum(axis=(0, 1, 2)).astype(float)
        rows[names[i]] = dict(
            p_win_given_riichi=f[k["riichi_horas"]] / f[k["riichis"]],
            p_dealin_given_riichi=f[k["riichi_houjuus"]] / f[k["riichis"]],
            p_win_given_call=f[k["fuuro_horas"]] / f[k["fuuros"]],
            p_dealin_given_call=f[k["fuuro_houjuus"]] / f[k["fuuros"]],
            mean_win_points=f[k["hora_points"]] / f[k["horas"]],
        )
    spread = {m: dict(min=min(r[m] for r in rows.values()), max=max(r[m] for r in rows.values()))
              for m in next(iter(rows.values()))}
    for m in spread:
        spread[m]["range"] = spread[m]["max"] - spread[m]["min"]
    # p_swap over strong cells: focal + 3 opponents of policy j (pairs inside the table)
    scores = d["scores"][np.ix_(idx, idx)].astype(float)  # (9,9,200,4,4)
    s = d["style"][np.ix_(idx, idx)]
    transfer = s[..., k["houjuu_points"]].sum() / s[..., k["houjuus"]].sum()
    diff = np.abs(scores[..., :, None] - scores[..., None, :])  # (...,rot,4,4)
    iu = np.triu_indices(4, 1)
    pairs = diff[..., iu[0], iu[1]]
    p_swap = float((pairs < transfer).mean())
    p_swap_half = float((pairs < transfer / 2).mean())
    return dict(per_strategy=rows, spread=spread, tenpai_given_riichi="1 for every strategy (rule)",
                mean_dealin_transfer=float(transfer), p_swap=p_swap, p_swap_half_transfer=p_swap_half)


def kuhn():
    from kuhn import NAMES4, probabilities
    n = 4
    out = {}
    for rule in ("original", "honest"):
        res = {}
        for st, name in enumerate(NAMES4):
            bet, _ = probabilities(n, st, 0)
            bet = np.array(bet, float)
            if rule == "honest":
                bet[:n - 1] = 0.
            if bet.sum() == 0:
                continue
            res[name] = float(bet[n - 1:].sum() / bet.sum())  # P(card in {3,4} | bet), cards uniform
        vals = list(res.values())
        out[rule] = dict(p_strong_given_bet=res, range=max(vals) - min(vals))
    return out


def main():
    g3 = json.loads((ROOT / "paper/data_summaries/20261206_G_story/G3/summary.json").read_text("utf-8"))
    mj1 = next(p for p in g3["points"] if p["game"] == "mahjong_nonrandom9" and p["k"] == 1)
    res = dict(doc=__doc__, mahjong=mahjong(), kuhn4=kuhn(),
               curvature=dict(x_k1=mj1["x"], linear_minus_probit_k1=mj1["y"],
                              slope_unsaturated=g3["per_game"]["mahjong_nonrandom9"]["slope"]))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(res, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    m = res["mahjong"]
    for name, r in m["per_strategy"].items():
        print(f"{name:13s} " + " ".join(f"{a}={b:.3f}" if b < 100 else f"{a}={b:.0f}" for a, b in r.items()))
    print("spread", {a: round(b["range"], 4) for a, b in m["spread"].items()})
    print("transfer", round(m["mean_dealin_transfer"]), "p_swap", round(m["p_swap"], 4), "half", round(m["p_swap_half_transfer"], 4))
    print("kuhn", json.dumps(res["kuhn4"], indent=1))
    print("curvature", res["curvature"])


if __name__ == "__main__":
    main()
