"""Exp 3: Full-menu decision game, critical-band verification, and paired comparisons under two scoring rules.

Subcommands:
- calibrate: Tune RiskAwareReader risk_scale on valid games for symmetric rank and Saint-3.
- sample:    Sample held-out test roots (with exact IPW weights), run ALL predictors (sp, L0,
             L0_bag, L1, L2_match, L2_mismatch) + optional frozen RL policies (rank_policy,
             saint3_policy) over ALL legal discards & ALL 3 opponents, evaluate paired K-wall
             full-hanchan continuations via KyokuSim, and record Lean critical-band status.
- summarize: Aggregate flip rates, conditional & unconditional (IPW) gains under both settlements,
             critical-band empirical validation, and 2x2 cross-settlement policy table.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from common import BASE, events, interval, opp_riichi_from_obs, read, save, split, stable, utilities
from continuations import completed
from data import all_opponent_labels, observations
from predict import load_predictor
from reader import choose_action_from_probs, estimate_opponent_losses
from tables import discard_values, engines, games, offense


def _select_roots(log: list[dict], seat: int, seed: int, arm: str, rotation: int, max_per_game: int,
                  late_boost: float = 3.0):
    """Stratified root selection within one hanchan, returning list of (idx, inclusion_prob)."""
    cands = []
    weights = []
    for idx, prefix, states, actor, obs, mask in observations(log, seat_filter=seat):
        if actor != seat or np.unique(BASE[np.flatnonzero(mask[:37])]).size < 2:
            continue
        if not prefix or prefix[-1]["type"] not in ("tsumo", "chi", "pon"):
            continue
        turn = int(states[seat].at_turn)
        threat = bool(opp_riichi_from_obs(obs).any())
        w = late_boost if (turn >= 10 or threat) else 1.0
        cands.append(idx)
        weights.append(w)
    if not cands:
        return []
    probs = np.asarray(weights, dtype=np.float64)
    probs = probs / probs.sum()
    k = min(max_per_game, len(cands))
    rng = np.random.default_rng(stable(seed, arm, rotation, "roots"))
    chosen_pos = rng.choice(len(cands), size=k, replace=False, p=probs)
    # Exact inclusion approximation for small k << len(cands): min(1, k * p_i).
    return [(cands[i], float(min(1.0, k * probs[i]))) for i in chosen_pos]


def _round_robin_games(folder: Path, subset: str) -> list[dict]:
    """Interleave games across ALL seeds in `subset` so `--max-roots` covers every independent seed block."""
    by_seed: dict[int, list[dict]] = defaultdict(list)
    for g in games(folder):
        if subset == "all" or split(str(g["seed"])) == subset:
            by_seed[int(g["seed"])].append(g)
    ordered_seeds = sorted(by_seed)
    for s in ordered_seeds:
        rng = np.random.default_rng(stable(s, subset, "game_perm"))
        perm = rng.permutation(len(by_seed[s]))
        by_seed[s] = [by_seed[s][i] for i in perm]
    interleaved = []
    max_len = max((len(v) for v in by_seed.values()), default=0)
    for pos in range(max_len):
        for s in ordered_seeds:
            if pos < len(by_seed[s]):
                interleaved.append(by_seed[s][pos])
    return interleaved


@torch.inference_mode()
def calibrate(args):
    """Grid-search risk_scale on valid games using paired K-wall continuations for rank & saint3."""
    folder = args.games
    cfg = read(folder / "manifest.json")["config"]
    bots = engines(cfg["engines"], args.device)
    model, _ = load_predictor(args.model, args.device)
    grid = [float(x) for x in args.grid]
    per_scale = {s: defaultdict(list) for s in grid}

    n_roots = 0
    for g in _round_robin_games(folder, "valid"):
        seed, arm, rot = g["seed"], g["arm"], g["rotation"]
        seat = (-rot) % 4
        log = events(folder / g["log"])
        roots = _select_roots(log, seat, seed, arm, rot, max_per_game=args.per_game)
        if not roots:
            continue
        target_idxs = {idx for idx, _ in roots}
        for idx, prefix, states, actor, obs, mask in observations(log, seat_filter=seat, index_filter=target_idxs):
            if idx not in target_idxs:
                continue
            obs_t = torch.as_tensor(obs[None], device=args.device, dtype=torch.float32)
            ron_p = model.predict_probs(obs_t)["ron"][0].cpu().numpy()
            acts = {}
            for sc in grid:
                a, _ = choose_action_from_probs(obs, mask, ron_p, risk_scale=sc, base_loss=args.base_loss)
                acts[sc] = a
            if len(set(acts.values())) < 2:
                continue
            wall_ids = [stable(seed, arm, rot, idx, w) for w in range(args.walls)]
            lineup = [bots[n] for n in g["seats"]]
            ends = completed(prefix, seat, set(acts.values()), lineup, wall_ids)
            for sc, a in acts.items():
                ru = np.mean([utilities(e["scores"], e["ranks"])[0][seat] for e in ends[a]])
                su = np.mean([utilities(e["scores"], e["ranks"])[1][seat] for e in ends[a]])
                per_scale[sc][seed].append([ru, su])
            n_roots += 1
            if args.max_roots and n_roots >= args.max_roots:
                break
        if args.max_roots and n_roots >= args.max_roots:
            break

    if not n_roots:
        raise ValueError("No contested valid roots found for calibration")

    table = {}
    for sc, by_seed in per_scale.items():
        vals = [np.mean(v, axis=0) for v in by_seed.values()]
        table[str(sc)] = interval(vals)

    best_rank = max(grid, key=lambda sc: table[str(sc)]["mean"][0])
    best_saint = max(grid, key=lambda sc: table[str(sc)]["mean"][1])
    args.out.mkdir(parents=True, exist_ok=True)
    rel_model = str(args.model.resolve())
    call_spec = str(args.call_policy).strip()
    rank_cfg = dict(
        model=rel_model, risk_scale=best_rank, base_loss=args.base_loss,
        rank_multipliers=[1.0, 1.0, 1.0, 1.0], rule="rank",
    )
    saint_cfg = dict(
        model=rel_model, risk_scale=best_saint, base_loss=args.base_loss,
        rank_multipliers=[1.0, 1.0, 1.0, 1.25], rule="saint3",
    )
    if call_spec:
        rank_cfg["call_policy"] = call_spec
        saint_cfg["call_policy"] = call_spec
    save(args.out / "reader_rank.json", rank_cfg)
    save(args.out / "reader_saint3.json", saint_cfg)
    save(args.out / "calibration_summary.json", dict(
        n_contested_roots=n_roots,
        grid=grid,
        best_rank_scale=best_rank,
        best_saint3_scale=best_saint,
        columns=["rank_utility", "saint3_pt"],
        results=table,
    ))


@torch.inference_mode()
def sample(args):
    """Run paired full-hanchan rollouts on K shared walls across all predictors & optional RL policies."""
    folder = args.games
    cfg = read(folder / "manifest.json")["config"]
    bots = engines(cfg["engines"], args.device)
    extra_policies = engines(read(args.policies), args.device) if args.policies else {}

    predictors = {}
    for p in sorted(args.models.glob("*.pt")):
        m, _ = load_predictor(p, args.device)
        predictors[p.stem] = m
    if "L1" not in predictors:
        raise ValueError("models directory must contain L1.pt")

    args.out.mkdir(parents=True, exist_ok=True)
    count = 0
    stop_when = getattr(args, "stop_when", None)
    for g in _round_robin_games(folder, args.split):
        if stop_when and stop_when.exists():
            break
        seed, arm, rot = g["seed"], g["arm"], g["rotation"]
        seat = (-rot) % 4
        out_path = args.out / f"{seed}_{arm}_{rot}.json"
        if out_path.exists():
            count += len(read(out_path))
            if args.max_roots and count >= args.max_roots:
                break
            continue
        log = events(folder / g["log"])
        roots = _select_roots(log, seat, seed, arm, rot, max_per_game=args.per_game)
        if not roots:
            save(out_path, [])
            continue
        incl_map = dict(roots)
        records = []
        for idx, prefix, states, actor, obs, mask in observations(log, seat_filter=seat, index_filter=set(incl_map)):
            if idx not in incl_map:
                continue
            obs_t = torch.as_tensor(obs[None], device=args.device, dtype=torch.float32)
            ron_by_model = {k: m.predict_probs(obs_t)["ron"][0].cpu().numpy() for k, m in predictors.items()}

            # Determine matched & mismatched specialist predictions per seat if L2_* models exist.
            opp_names = [g["seats"][(seat + r + 1) % 4] for r in range(3)]
            l2_models = {k[3:]: k for k in predictors if k.startswith("L2_")}
            if l2_models:
                # Matched composite: for each opponent seat j, use L2_<opp_j> if trained, else L1.
                ron_match = ron_by_model["L1"].copy()
                ron_mismatch = ron_by_model["L1"].copy()
                has_match = False
                has_mismatch = False
                for j, oname in enumerate(opp_names):
                    if oname in l2_models:
                        ron_match[j] = ron_by_model[l2_models[oname]][j]
                        has_match = True
                    others = [mname for tgt, mname in l2_models.items() if tgt != oname]
                    if others:
                        pick = others[stable(seed, idx, j) % len(others)]
                        ron_mismatch[j] = ron_by_model[pick][j]
                        has_mismatch = True
                if has_match:
                    ron_by_model["L2_match"] = ron_match
                if has_mismatch:
                    ron_by_model["L2_mismatch"] = ron_mismatch

            choices = {"sp": int(offense(obs, mask))}
            for mname, rp in ron_by_model.items():
                a_r, _ = choose_action_from_probs(
                    obs, mask, rp, risk_scale=args.risk_scale, base_loss=args.base_loss,
                )
                choices[mname] = int(a_r)
                if args.saint_risk_scale is not None and mname == "L1":
                    a_s, _ = choose_action_from_probs(
                        obs, mask, rp, risk_scale=args.saint_risk_scale,
                        rank_multipliers=(1.0, 1.0, 1.0, 1.25), base_loss=args.base_loss,
                    )
                    choices["L1_saint3"] = int(a_s)

            for pname, bot in extra_policies.items():
                a_p = int(bot.react_batch([obs], [mask], None)[0][0])
                choices[pname] = a_p

            # Lean critical-band diagnostics on (a_push vs a_fold).
            ev, win, outs = discard_values(obs)
            legal = np.flatnonzero(mask[:37])
            a_push = int(max(legal, key=lambda a: (ev[a], win[a], outs[a], a < 34, -a)))
            alts = [a for a in legal if BASE[a] != BASE[a_push]]
            l1_joint = 1.0 - np.prod(1.0 - ron_by_model["L1"], axis=0)
            a_fold = int(min(alts, key=lambda a: (l1_joint[BASE[a]], -ev[a], a)))
            losses = estimate_opponent_losses(obs[None], base_loss=args.base_loss)[0]
            delta_eff = float(ev[a_push] - ev[a_fold])
            # Compare expected risk difference R(push) - R(fold) across all available predictors.
            risk_diffs = []
            for mname in ("L0", "L0_bag", "L1", "L2_match", "L2_mismatch"):
                if mname not in ron_by_model:
                    continue
                rp = ron_by_model[mname]
                r_push = float(args.risk_scale * (rp[:, BASE[a_push]] * losses).sum())
                r_fold = float(args.risk_scale * (rp[:, BASE[a_fold]] * losses).sum())
                risk_diffs.append(r_push - r_fold)
            r_min, r_max = (min(risk_diffs), max(risk_diffs)) if risk_diffs else (0.0, 0.0)
            if delta_eff >= r_max:
                band = "below"   # push dominates across all predictors
            elif delta_eff <= r_min:
                band = "above"   # fold dominates across all predictors
            else:
                band = "inside"  # strict critical band (DecisionGame.lean)

            choices["push"] = a_push
            choices["fold"] = a_fold

            _, _, true_ron, true_any_ron, _ = all_opponent_labels(prefix, states, seat, mask)
            wall_ids = [stable(seed, arm, rot, idx, w) for w in range(args.walls)]
            lineup = [bots[n] for n in g["seats"]]
            ends = completed(prefix, seat, set(choices.values()), lineup, wall_ids)

            turn = int(states[seat].at_turn)
            shanten = int(states[seat].shanten)
            any_riichi = int(opp_riichi_from_obs(obs).any())
            rank_now = int(np.argmax(obs[15:19, 0]))
            records.append(dict(
                seed=seed,
                arm=arm,
                rotation=rot,
                seat=seat,
                opponents=opp_names,
                index=idx,
                inclusion=incl_map[idx],
                turn=turn,
                shanten=shanten,
                any_riichi=any_riichi,
                rank_now=rank_now,
                band=band,
                delta_eff=delta_eff,
                risk_diff_range=[r_min, r_max],
                push_true_any_ron=bool(true_any_ron[BASE[a_push]]),
                fold_true_any_ron=bool(true_any_ron[BASE[a_fold]]),
                sp_ev={k: (float(ev[a]) if a < 37 else None) for k, a in choices.items()},
                choices=choices,
                outcomes={str(a): ends[a] for a in set(choices.values())},
            ))
            count += 1
        save(out_path, records)
        if args.max_roots and count >= args.max_roots:
            break


def _iter_records(folder: Path):
    for p in sorted(folder.glob("*.json")):
        if p.name.endswith("_summary.json"):
            continue
        yield from read(p)


def summarize(args):
    """Aggregate paired decision comparisons, critical-band diagnostics, and cross-settlement table."""
    # Group by comparison key -> seed -> list of (weight, vec)
    comp_blocks = defaultdict(lambda: defaultdict(list))
    band_blocks = defaultdict(lambda: defaultdict(list))
    band_counts = defaultdict(int)

    pairs_to_check = [
        ("L1", "sp"),
        ("L1", "L0"),
        ("L1", "L0_bag"),
        ("L0_bag", "L0"),
        ("L2_match", "L1"),
        ("L2_mismatch", "L1"),
        ("L2_match", "L2_mismatch"),
        ("L1_saint3", "L1"),
        ("saint3_policy", "rank_policy"),
    ]
    if args.compare:
        pairs_to_check.append((args.compare[0], args.compare[1]))

    for r in _iter_records(args.out):
        seat = r["seat"]
        w = 1.0 / max(float(r["inclusion"]), 1e-6)
        c = r["choices"]
        band = r["band"]
        band_counts[band] += 1

        def mean_u(action: int, rule_idx: int) -> np.ndarray:
            ends = r["outcomes"][str(action)]
            return np.mean([utilities(e["scores"], e["ranks"])[rule_idx] for e in ends], axis=0)

        # Critical band verification: did any predictor actually flip between push and fold?
        pred_acts = [c[m] for m in ("L0", "L0_bag", "L1", "L2_match", "L2_mismatch") if m in c]
        any_flip = float(len(set(pred_acts)) > 1) if len(pred_acts) >= 2 else 0.0
        gap_rank = float((mean_u(c["push"], 0) - mean_u(c["fold"], 0))[seat])
        l1_chose_push = int(c["L1"] == c["push"])
        band_blocks[band][r["seed"]].append([any_flip, float(c["L1"] != c["sp"]), gap_rank, float(l1_chose_push)])

        for left, right in pairs_to_check:
            if left not in c or right not in c:
                continue
            al, ar = c[left], c[right]
            flipped = float(al != ar)
            du_rank = float((mean_u(al, 0) - mean_u(ar, 0))[seat])
            du_saint = float((mean_u(al, 1) - mean_u(ar, 1))[seat])
            ev_l, ev_r = r["sp_ev"].get(left), r["sp_ev"].get(right)
            de_ev = float((ev_l - ev_r) if (ev_l is not None and ev_r is not None) else 0.0)
            vec = [flipped, du_rank, du_saint, de_ev]
            for tag in ("overall", f"band={band}", f"turn12={int(r['turn'] >= 12)}", f"rank={r['rank_now'] + 1}"):
                comp_blocks[f"{tag}/{left}_minus_{right}"][r["seed"]].append((w, vec))

    def agg_weighted(seed_dict):
        unweighted, ipw, cond_flipped = [], [], []
        for rows in seed_dict.values():
            ws = np.array([x[0] for x in rows], dtype=np.float64)
            vs = np.array([x[1] for x in rows], dtype=np.float64)
            unweighted.append(vs.mean(axis=0))
            ipw.append((ws[:, None] * vs).sum(axis=0) / ws.sum())
            fl = vs[:, 0] > 0.5
            if fl.any():
                cond_flipped.append(vs[fl].mean(axis=0))
        return dict(
            unweighted=interval(unweighted),
            ipw=interval(ipw),
            conditional_on_flip=interval(cond_flipped) if cond_flipped else None,
        )

    out = dict(
        band_counts=dict(band_counts),
        band_columns=["predictor_disagreement_rate", "L1_deviates_from_sp", "push_minus_fold_rank_u", "L1_chose_push"],
        critical_band_check={b: interval([np.mean(v, axis=0) for v in seeds.values()]) for b, seeds in sorted(band_blocks.items())},
        comparison_columns=["flip_rate", "delta_rank_utility", "delta_saint3_pt", "delta_sp_ev"],
        comparisons={k: agg_weighted(v) for k, v in sorted(comp_blocks.items())},
    )
    save(args.result, out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="action", required=True)

    pc = sub.add_parser("calibrate")
    pc.add_argument("games", type=Path)
    pc.add_argument("model", type=Path)
    pc.add_argument("out", type=Path)
    pc.add_argument("--grid", nargs="+", type=float, default=[0.5, 0.8, 1.0, 1.3, 1.7, 2.2])
    pc.add_argument("--base-loss", type=float, default=5200.0)
    pc.add_argument("--per-game", type=int, default=2)
    pc.add_argument("--walls", type=int, default=4)
    pc.add_argument("--max-roots", type=int, default=200)
    pc.add_argument("--call-policy", default="", help="Optional call delegate spec written into calibrated reader JSONs")
    pc.add_argument("--device", default="cpu")

    ps = sub.add_parser("sample")
    ps.add_argument("out", type=Path)
    ps.add_argument("--games", type=Path, required=True)
    ps.add_argument("--models", type=Path, required=True)
    ps.add_argument("--policies", type=Path)
    ps.add_argument("--split", default="test", choices=["valid", "test", "all"])
    ps.add_argument("--risk-scale", type=float, default=1.0)
    ps.add_argument("--saint-risk-scale", type=float, default=1.4)
    ps.add_argument("--base-loss", type=float, default=5200.0)
    ps.add_argument("--per-game", type=int, default=2)
    ps.add_argument("--walls", type=int, default=8)
    ps.add_argument("--max-roots", type=int, default=0)
    ps.add_argument("--stop-when", type=Path, help="Release the device between games when this file appears")
    ps.add_argument("--device", default="cpu")

    pm = sub.add_parser("summarize")
    pm.add_argument("out", type=Path)
    pm.add_argument("--result", type=Path, required=True)
    pm.add_argument("--compare", nargs=2, metavar=("LEFT", "RIGHT"))

    args = p.parse_args()
    {"calibrate": calibrate, "sample": sample, "summarize": summarize}[args.action](args)
