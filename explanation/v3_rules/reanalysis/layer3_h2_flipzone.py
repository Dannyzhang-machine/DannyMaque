"""Layer-3 H2 Flip-Zone Conditional Targeting Audit (alpha_cond).

Measures the EXACT conditional targeting rate required by our Sufficiency Theorem
(`GeneralClass.flipZoneTransferBound`), without any independence assumption:
  alpha_cond = P(action flips when swapping leading & trailing opponents' scores | in flip zone),
where the flip zone is defined by a close score gap between focal player and at least one
opponent:
  - flip_zone_5510: min_{j != i} |s_i - s_j| <= 5510 (one typical deal-in transfer)
  - flip_zone_8000: min_{j != i} |s_i - s_j| <= 8000 (one mangan transfer)
  - oorasu_flip:    South 3 or South 4 AND min_{j != i} |s_i - s_j| <= 5510
Also records policy TV distance in each flip-zone stratum for the pi0 family.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
EXPL = V3.parent
ROOT = EXPL.parent
V4 = EXPL / "v4_final"
for p in (str(HERE), str(V4), str(EXPL / "v2"), str(EXPL), str(ROOT / "training/selfplay")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import load_libriichi  # noqa: E402
from mjselfplay.evaluate import make_engine  # noqa: E402
from layout import NAMES, PI0_FAMILY, SPECS  # noqa: E402
from h2_strict_channels import eval_engine_batched, iter_game_logs, logp_to_probs  # noqa: E402


def collect_swap_states_with_gaps(games_dir: Path, max_games: int, max_swap: int, seed: int):
    libriichi = load_libriichi()
    rng = np.random.default_rng(seed)

    swap_orig_obs, swap_alt_obs, swap_mask, swap_meta = [], [], [], []
    n_games = 0
    for log in iter_game_logs(games_dir, max_games):
        n_games += 1
        kyokus, cur = [], []
        for ev in log:
            if ev.get("type") == "start_kyoku":
                if cur:
                    kyokus.append(cur)
                cur = [ev]
            elif cur:
                cur.append(ev)
        if cur:
            kyokus.append(cur)

        for k_events in kyokus:
            start = k_events[0]
            scores = list(start["scores"])
            bakaze = start["bakaze"]
            kyoku_num = int(start["kyoku"])
            is_south = (bakaze == "S")
            is_late_match = is_south or kyoku_num >= 3

            seat = int(rng.integers(0, 4))
            others = [s for s in range(4) if s != seat]
            hi = max(others, key=lambda s: (scores[s], -s))
            lo = min(others, key=lambda s: (scores[s], s))
            opp_gap = scores[hi] - scores[lo]
            if not (is_late_match and opp_gap >= 4000 and len(swap_orig_obs) < max_swap):
                continue

            min_own_gap = min(abs(scores[seat] - scores[s]) for s in others)
            min_hilo_own_gap = min(abs(scores[seat] - scores[hi]), abs(scores[seat] - scores[lo]))

            st = libriichi.state.PlayerState(seat)
            st_swap = libriichi.state.PlayerState(seat)
            start_swap = dict(start)
            sc_sw = list(scores)
            sc_sw[hi], sc_sw[lo] = sc_sw[lo], sc_sw[hi]
            start_swap["scores"] = sc_sw

            opp_riichi = False
            for idx, ev in enumerate(k_events):
                ev_type = ev.get("type")
                if ev_type == "reach_accepted" and ev.get("actor") != seat:
                    opp_riichi = True
                line_orig = json.dumps(ev)
                st.update(line_orig)
                st_swap.update(json.dumps(start_swap) if idx == 0 else line_orig)

                if ev_type in ("tsumo", "chi", "pon") and ev.get("actor") == seat:
                    obs, mask = st.encode_obs(4, False)
                    mask = np.asarray(mask, dtype=bool)
                    if mask.sum() < 2:
                        continue
                    if len(swap_orig_obs) < max_swap and rng.random() < 0.25:
                        obs_sw, mask_sw = st_swap.encode_obs(4, False)
                        mask_sw = np.asarray(mask_sw, dtype=bool)
                        assert np.array_equal(mask, mask_sw), "Score swap changed legal mask!"
                        swap_orig_obs.append(np.asarray(obs, dtype=np.float32))
                        swap_alt_obs.append(np.asarray(obs_sw, dtype=np.float32))
                        swap_mask.append(mask)
                        swap_meta.append(dict(
                            is_south=is_south,
                            kyoku=kyoku_num,
                            is_late_south=(is_south and kyoku_num >= 3),
                            opp_gap=int(opp_gap),
                            min_own_gap=int(min_own_gap),
                            min_hilo_own_gap=int(min_hilo_own_gap),
                            opp_riichi=opp_riichi,
                        ))
                if len(swap_orig_obs) >= max_swap:
                    break
            if len(swap_orig_obs) >= max_swap:
                break
        if len(swap_orig_obs) >= max_swap:
            break

    print(f"[H2-flipzone] games={n_games} swap_states={len(swap_orig_obs)}", flush=True)
    return (
        np.asarray(swap_orig_obs, dtype=np.float32),
        np.asarray(swap_alt_obs, dtype=np.float32),
        np.asarray(swap_mask, dtype=bool),
        swap_meta,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games-dir", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-games", type=int, default=1200)
    p.add_argument("--max-swap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20261207)
    args = p.parse_args()

    t0 = time.monotonic()
    s_o, s_a, s_m, meta = collect_swap_states_with_gaps(
        args.games_dir, args.max_games, args.max_swap, args.seed
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    strata = {
        "all": np.ones(len(meta), dtype=bool),
        "flip_zone_5510": np.array([m["min_own_gap"] <= 5510 for m in meta], dtype=bool),
        "flip_zone_hilo_5510": np.array([m["min_hilo_own_gap"] <= 5510 for m in meta], dtype=bool),
        "flip_zone_8000": np.array([m["min_own_gap"] <= 8000 for m in meta], dtype=bool),
        "late_south_flip_5510": np.array([m["is_late_south"] and m["min_own_gap"] <= 5510 for m in meta], dtype=bool),
        "threat_flip_5510": np.array([m["opp_riichi"] and m["min_own_gap"] <= 5510 for m in meta], dtype=bool),
    }
    stratum_counts = {k: int(v.sum()) for k, v in strata.items()}
    print("[H2-flipzone] stratum counts:", stratum_counts, flush=True)

    results = {}
    for name in NAMES:
        eng = make_engine(SPECS[name], dev, name)
        is_pi0 = (name in PI0_FAMILY)
        a0, q0 = eval_engine_batched(eng, s_o, s_m)
        a1, q1 = eval_engine_batched(eng, s_a, s_m)
        flipped = (a0 != a1)
        tv = None
        if is_pi0:
            p0 = logp_to_probs(q0, s_m)
            p1 = logp_to_probs(q1, s_m)
            tv = 0.5 * np.abs(p0 - p1).sum(axis=1)
        entry = dict(family="pi0" if is_pi0 else "mortal", strata={})
        for sk, mask in strata.items():
            if not mask.any():
                entry["strata"][sk] = dict(n=0, flip=None, tv=None)
            else:
                entry["strata"][sk] = dict(
                    n=int(mask.sum()),
                    flip=float(flipped[mask].mean()),
                    tv=float(tv[mask].mean()) if tv is not None else None,
                )
        results[name] = entry
        del eng
        torch.cuda.empty_cache()
        print(f"[H2-flipzone] {name}: all={entry['strata']['all']['flip']:.4f} "
              f"flip5510={entry['strata']['flip_zone_5510']['flip']:.4f} "
              f"late_south_flip={entry['strata']['late_south_flip_5510']['flip']:.4f}", flush=True)

    summary = dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        games_dir=str(args.games_dir),
        stratum_counts=stratum_counts,
        results=results,
    )
    (args.out / "h2_flipzone_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    lines = [
        "# Layer-3 H2 Flip-Zone Conditional Targeting Audit ($\\alpha_{\\mathrm{cond}}$)",
        "",
        f"Measured on {len(meta)} late-match positions by swapping two opponents’ scores. Positions came from `{args.games_dir}` ({summary['elapsed_sec']}s).",
        f"Stratum sizes: " + ", ".join(f"`{k}`={v}" for k, v in stratum_counts.items()) + ".",
        "",
        "| Policy | Family | All flip | Flip-zone ($\\le 5510$) | Hi/Lo flip-zone ($\\le 5510$) | Late South flip-zone | Opp-riichi flip-zone | Flip-zone TV ($\\pi_0$) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for name in NAMES:
        d = results[name]["strata"]
        tv_s = f"{d['flip_zone_5510']['tv']:.4f}" if d["flip_zone_5510"]["tv"] is not None else "—"
        lines.append(
            f"| `{name}` | {results[name]['family']} | {d['all']['flip']:.4f} | "
            f"**{d['flip_zone_5510']['flip']:.4f}** | {d['flip_zone_hilo_5510']['flip']:.4f} | "
            f"{d['late_south_flip_5510']['flip']:.4f} | {d['threat_flip_5510']['flip']:.4f} | {tv_s} |"
        )
    (args.out / "h2_flipzone_README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[H2-flipzone] done.", flush=True)


if __name__ == "__main__":
    main()
