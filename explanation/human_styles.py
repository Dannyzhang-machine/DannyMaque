"""Audit Tenhou Houou human players across years (2024-2025 history vs 2026 future).

Computes:
1. Per-player style metrics (call_rate, riichi_rate, win_rate, deal_in_rate, push_vs_riichi_rate).
2. Cross-year test-retest Pearson & Spearman correlations proving personal styles persist over time.
3. Selection of 6 high-volume individual players (H01..H06: 2 tight-menzen, 2 balanced, 2 aggressive-furo)
   with rich 2024-2025 history AND 2026 future games for the Real Human Cross-Player Transfer Matrix.
4. Two style cohorts (Cohort_Menzen, Cohort_Furo) for fine-tuning executable Human-Style Clones from pi0.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from common import BASE, TILES, iter_tar_games, save


def _scan_tars(tar_paths: list[Path], limit_per_tar: int = 0):
    # Per player: [games, kyokus, wins, dealins, riichis, calls, riichi_face_turns, non_genbutsu_pushes]
    stats = defaultdict(lambda: np.zeros(8, dtype=np.int64))
    total_games = 0

    for tar_path in tar_paths:
        for _, _, log in iter_tar_games(tar_path, limit=limit_per_tar):
            if not log or log[0].get("type") != "start_game":
                continue
            names = log[0].get("names", [])
            if len(names) != 4 or len(set(names)) != 4 or any(not x for x in names):
                continue
            total_games += 1
            for nm in names:
                stats[nm][0] += 1

            opened = [False] * 4
            riichi_acc = [False] * 4
            kawa_sets = [set() for _ in range(4)]

            for e in log:
                t = e["type"]
                if t == "start_kyoku":
                    opened = [False] * 4
                    riichi_acc = [False] * 4
                    kawa_sets = [set() for _ in range(4)]
                    for nm in names:
                        stats[nm][1] += 1
                elif t == "dahai":
                    actor = e["actor"]
                    bt = int(BASE[TILES.index(e["pai"])])
                    # Check if facing any OTHER player's accepted riichi (while actor is not in riichi).
                    if not riichi_acc[actor]:
                        opp_riichis = [j for j in range(4) if j != actor and riichi_acc[j]]
                        if opp_riichis:
                            stats[names[actor]][6] += 1
                            # Non-genbutsu to at least one riichi player = pushing against riichi.
                            if any(bt not in kawa_sets[j] for j in opp_riichis):
                                stats[names[actor]][7] += 1
                    kawa_sets[actor].add(bt)
                elif t == "reach_accepted":
                    actor = e["actor"]
                    riichi_acc[actor] = True
                    stats[names[actor]][4] += 1
                elif t in ("chi", "pon", "daiminkan"):
                    actor = e["actor"]
                    if not opened[actor]:
                        opened[actor] = True
                        stats[names[actor]][5] += 1
                elif t == "hora":
                    stats[names[e["actor"]]][2] += 1
                    if e["target"] != e["actor"]:
                        stats[names[e["target"]]][3] += 1
    return total_games, stats


def _rates(v: np.ndarray) -> dict:
    g, k, w, di, ri, ca, rf, push = [int(x) for x in v]
    return dict(
        games=g,
        kyokus=k,
        win_rate=float(w / max(k, 1)),
        deal_in_rate=float(di / max(k, 1)),
        riichi_rate=float(ri / max(k, 1)),
        call_rate=float(ca / max(k, 1)),
        push_vs_riichi_rate=float(push / max(rf, 1)) if rf else None,
        riichi_face_turns=rf,
    )


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    return ranks


def _corr(x: list[float], y: list[float]) -> dict:
    a, b = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return dict(n=len(a), pearson=None, spearman=None)
    p = float(np.corrcoef(a, b)[0, 1])
    s = float(np.corrcoef(_rankdata(a), _rankdata(b))[0, 1])
    return dict(n=len(a), pearson=p, spearman=s)


def run(args):
    n_hist, hist_stats = _scan_tars(args.history_tars, limit_per_tar=args.limit_per_tar)
    n_fut, fut_stats = _scan_tars(args.future_tars, limit_per_tar=args.limit_per_tar)

    # Cross-year test-retest correlations across active players present in both periods.
    overlap = [
        nm for nm in hist_stats
        if hist_stats[nm][0] >= args.min_hist_games and fut_stats[nm][0] >= args.min_future_games
    ]
    retest = {}
    for metric in ("call_rate", "riichi_rate", "win_rate", "deal_in_rate", "push_vs_riichi_rate"):
        xs, ys = [], []
        for nm in overlap:
            rh, rf = _rates(hist_stats[nm])[metric], _rates(fut_stats[nm])[metric]
            if rh is not None and rf is not None:
                xs.append(rh)
                ys.append(rf)
        retest[metric] = _corr(xs, ys)

    # Select 6 high-volume individual players spanning tight-menzen, balanced, and aggressive-furo.
    eligible = [
        (nm, _rates(hist_stats[nm]), _rates(fut_stats[nm]))
        for nm in hist_stats
        if hist_stats[nm][0] >= args.sel_hist_games and fut_stats[nm][0] >= args.sel_future_games
    ]
    if len(eligible) < 6:
        # Relax threshold gracefully if scanning a small subset.
        eligible = sorted(
            [(nm, _rates(hist_stats[nm]), _rates(fut_stats[nm])) for nm in overlap],
            key=lambda x: min(x[1]["games"], x[2]["games"]),
            reverse=True,
        )[: max(6, len(overlap))]

    eligible.sort(key=lambda x: x[1]["call_rate"])
    if len(eligible) >= 6:
        mid = len(eligible) // 2
        picks = [eligible[0], eligible[1], eligible[mid - 1], eligible[mid], eligible[-2], eligible[-1]]
    else:
        picks = eligible

    selected_map = {}
    selected_summary = {}
    style_tags = ["menzen_1", "menzen_2", "balanced_1", "balanced_2", "furo_1", "furo_2"]
    for idx, (nm, rh, rf) in enumerate(picks):
        aid = f"H{idx + 1:02d}"
        selected_map[nm] = aid
        selected_summary[aid] = dict(
            style_group=style_tags[idx] if idx < len(style_tags) else f"group_{idx}",
            history=rh,
            future=rf,
        )

    # Style cohorts from 2024-2025 history for executable Human-Style BC clones.
    cohort_pool = [
        (nm, _rates(hist_stats[nm]))
        for nm in hist_stats
        if hist_stats[nm][0] >= args.cohort_min_games
    ]
    cohort_pool.sort(key=lambda x: x[1]["call_rate"])
    k_coh = max(1, int(round(len(cohort_pool) * args.cohort_frac)))
    menzen_cohort = [nm for nm, _ in cohort_pool[:k_coh]]
    furo_cohort = [nm for nm, _ in cohort_pool[-k_coh:]]

    cohort_summary = dict(
        menzen=dict(
            n_players=len(menzen_cohort),
            mean_call_rate=float(np.mean([r["call_rate"] for _, r in cohort_pool[:k_coh]])) if cohort_pool else None,
            mean_riichi_rate=float(np.mean([r["riichi_rate"] for _, r in cohort_pool[:k_coh]])) if cohort_pool else None,
            mean_dealin_rate=float(np.mean([r["deal_in_rate"] for _, r in cohort_pool[:k_coh]])) if cohort_pool else None,
        ),
        furo=dict(
            n_players=len(furo_cohort),
            mean_call_rate=float(np.mean([r["call_rate"] for _, r in cohort_pool[-k_coh:]])) if cohort_pool else None,
            mean_riichi_rate=float(np.mean([r["riichi_rate"] for _, r in cohort_pool[-k_coh:]])) if cohort_pool else None,
            mean_dealin_rate=float(np.mean([r["deal_in_rate"] for _, r in cohort_pool[-k_coh:]])) if cohort_pool else None,
        ),
    )

    # Public anonymized report (safe to cite directly in the paper).
    save(args.out.with_suffix(".public.json"), dict(
        history_games=n_hist,
        future_games=n_fut,
        history_unique_players=len(hist_stats),
        future_unique_players=len(fut_stats),
        retest_overlap_players=len(overlap),
        test_retest_correlations=retest,
        selected_players=selected_summary,
        cohorts=cohort_summary,
    ))

    # Full internal profile (contains account-name -> anonymized-ID mapping for data.py & clone_styles.py).
    save(args.out, dict(
        history_games=n_hist,
        future_games=n_fut,
        test_retest_correlations=retest,
        selected_map=selected_map,
        selected_players=selected_summary,
        cohort_players=dict(menzen=menzen_cohort, furo=furo_cohort),
        cohorts=cohort_summary,
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path, help="Output profile JSON path")
    p.add_argument("--history-tars", nargs="+", type=Path, required=True)
    p.add_argument("--future-tars", nargs="+", type=Path, required=True)
    p.add_argument("--min-hist-games", type=int, default=100)
    p.add_argument("--min-future-games", type=int, default=30)
    p.add_argument("--sel-hist-games", type=int, default=300)
    p.add_argument("--sel-future-games", type=int, default=60)
    p.add_argument("--cohort-min-games", type=int, default=80)
    p.add_argument("--cohort-frac", type=float, default=0.10)
    p.add_argument("--limit-per-tar", type=int, default=0)
    run(p.parse_args())
