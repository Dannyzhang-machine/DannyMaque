"""Paired 4-seat rank/utility effects, ecosystem statistics, and Exp 1 efficiency sacrifice."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import BASE, TILES, events, interval, opp_riichi_from_obs, save, utilities
from data import observations
from tables import discard_values, games


def run(args):
    rank_diffs = defaultdict(lambda: defaultdict(list))
    util_diffs = defaultdict(lambda: defaultdict(list))
    saint_diffs = defaultdict(lambda: defaultdict(list))
    # [kyokus, wins, dealins, riichis, calls, win_pts, dealin_loss, net_pts]
    styles = defaultdict(lambda: np.zeros(8, dtype=np.float64))
    sacrifices = defaultdict(list)
    paired_ranks = {}
    paired_utils = {}
    paired_saint = {}

    for g in games(args.games):
        rotation = g["rotation"]
        seat = (-rotation) % 4
        order = [0, args.reader_role, *[i for i in (1, 2, 3) if i != args.reader_role]]
        roles = [(seat + i) % 4 for i in order]
        ranks = np.asarray(g["ranks"], dtype=np.float64)[roles] + 1.0
        ru, su = utilities(g["scores"], g["ranks"])
        ru = ru[roles]
        su = su[roles]

        k = (g["seed"], rotation)
        paired_ranks.setdefault(k, {})[g["arm"]] = ranks
        paired_utils.setdefault(k, {})[g["arm"]] = ru
        paired_saint.setdefault(k, {})[g["arm"]] = su

        log = events(args.games / g["log"])
        n_kyoku = sum(e["type"] == "start_kyoku" for e in log)
        horas = [e for e in log if e["type"] == "hora"]
        for role, s in enumerate(roles):
            wins = [e for e in horas if e["actor"] == s]
            dealins = [e for e in horas if e["target"] == s and e["actor"] != s]
            riichis = sum(e["type"] == "reach_accepted" and e["actor"] == s for e in log)
            # Count kyokus where seat s made at least one open call (chi/pon/daiminkan).
            open_kyokus = 0
            opened = False
            for e in log:
                if e["type"] == "start_kyoku":
                    opened = False
                elif not opened and e["type"] in ("chi", "pon", "daiminkan") and e["actor"] == s:
                    opened = True
                    open_kyokus += 1
            win_pts = sum(e["deltas"][s] for e in wins)
            dealin_loss = sum(-e["deltas"][s] for e in dealins)
            styles[(g["arm"], role)] += [
                n_kyoku, len(wins), len(dealins), riichis, open_kyokus,
                win_pts, dealin_loss, g["scores"][s] - 25000,
            ]

        if args.discards:
            for idx, _, states, actor, obs, mask in observations(log, seat_filter=seat):
                if actor != seat:
                    continue
                a = TILES.index(log[idx]["pai"])
                if not mask[a]:
                    raise ValueError(f"Recorded discard {log[idx]['pai']} illegal at event {idx}")
                valid = np.flatnonzero(mask[:37])
                if np.unique(BASE[valid]).size < 2:
                    continue
                ev, win, outs = discard_values(obs)
                best = int(max(valid, key=lambda t: (ev[t], win[t], outs[t], t < 34, -t)))
                turn = int(states[seat].at_turn)
                shanten = int(states[seat].shanten)
                any_riichi = int(opp_riichi_from_obs(obs).any())
                tb = "early(0-5)" if turn < 6 else "mid(6-11)" if turn < 12 else "late(12+)"
                sb = "shanten<=1" if shanten <= 1 else "shanten>=2"
                group = f"{g['arm']}/{tb}/{sb}/opp_riichi={any_riichi}"
                deviated = int(BASE[a] != BASE[best])
                sacrifices[(group, g["seed"])].append([
                    float(ev[best] - ev[a]),
                    float(win[best] - win[a]),
                    float(outs[best] - outs[a]),
                    float(deviated),
                ])

    for (seed, _), arms in paired_ranks.items():
        if args.baseline not in arms:
            continue
        base_r = arms[args.baseline]
        base_u = paired_utils[(seed, _)][args.baseline]
        base_s = paired_saint[(seed, _)][args.baseline]
        for name in arms:
            rank_diffs[name][seed].append(base_r - arms[name])  # positive = rank improves (lower rank number)
            util_diffs[name][seed].append(paired_utils[(seed, _)][name] - base_u)
            saint_diffs[name][seed].append(paired_saint[(seed, _)][name] - base_s)

    strat = defaultdict(list)
    for (group, seed), vals in sacrifices.items():
        strat[group].append(np.mean(vals, axis=0))

    style_out = {}
    for (arm, role), (n, w, di, ri, op, wp, dl, net) in sorted(styles.items()):
        style_out[f"{arm}/role{role}"] = dict(
            kyokus=int(n),
            win_rate=float(w / n) if n else 0.0,
            deal_in_rate=float(di / n) if n else 0.0,
            riichi_rate=float(ri / n) if n else 0.0,
            call_rate=float(op / n) if n else 0.0,
            points_per_win=float(wp / w) if w else None,
            loss_per_deal_in=float(dl / di) if di else None,
            net_points_per_kyoku=float(net / n) if n else 0.0,
        )

    out = dict(
        baseline=args.baseline,
        role_order=["changed", "reader_or_target", "background1", "background2"],
        rank_improvement_positive_better={
            k: interval([np.mean(x, axis=0) for x in v.values()]) for k, v in sorted(rank_diffs.items())
        },
        utility_diff_zero_sum={
            k: interval([np.mean(x, axis=0) for x in v.values()]) for k, v in sorted(util_diffs.items())
        },
        saint3_pt_diff={
            k: interval([np.mean(x, axis=0) for x in v.values()]) for k, v in sorted(saint_diffs.items())
        },
        styles=style_out,
        efficiency_sacrifice_columns=["delta_sp_ev", "delta_sp_win", "delta_outs", "deviation_rate"],
        efficiency_sacrifice={k: interval(v) for k, v in sorted(strat.items())},
    )
    save(args.out, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("games", type=Path)
    p.add_argument("baseline")
    p.add_argument("out", type=Path)
    p.add_argument("--reader-role", type=int, choices=[1, 2, 3], default=1)
    p.add_argument("--discards", action="store_true")
    run(p.parse_args())
