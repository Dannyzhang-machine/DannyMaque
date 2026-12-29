"""Sample paired full-hanchan perturbations and estimate out-of-sample rank gains."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
EXPLANATION = HERE.parents[1]
TRAINING = EXPLANATION.parent / "training"
sys.path.insert(0, str(EXPLANATION))
if not (TRAINING / "selfplay_v2_20261119").is_dir():
    sys.path.insert(0, str(TRAINING / "selfplay"))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class Root:
    record: dict
    prefix: list
    walls: list
    lineup: list  # absolute seat -> engine slot


def completed_many(roots, engines):
    """Return one completed()-shaped dictionary per root, preserving wall order."""
    from common import load_libriichi, stable
    from continuations import WINDS, new_deal, next_boundary

    sim = load_libriichi().arena.KyokuSim()
    finals, pending = [], []
    for i, root in enumerate(roots):
        start = root.prefix[0]
        kyoku = 4 * WINDS.index(start["bakaze"]) + start["kyoku"] - 1
        boundary = np.array([kyoku, start["honba"], start["kyotaku"],
                             *(p // 100 for p in start["scores"])])
        lines = [json.dumps(e) for e in root.prefix]
        actions = root.record["candidates"]
        finals.append({a: [None] * len(root.walls) for a in actions})
        for a in sorted(actions):
            for j in range(len(root.walls)):
                pending.append((i, a, j, boundary, lines, root.record["seat"], a))
    while pending:
        jobs = [(lines, seat, act, stable(roots[i].walls[j], int(b[0]), int(b[1]), "wall"),
                 roots[i].lineup) for i, _, j, b, lines, seat, act in pending]
        results = sim.run(engines, jobs)
        if len(results) != len(pending):
            raise RuntimeError("Missing KyokuSim results")
        following = []
        for (i, a, j, boundary, *_), result in zip(pending, results):
            if result[0]:
                r = roots[i].record
                raise RuntimeError(f"seed={r['seed']} rotation={r['rotation']} index={r['index']} "
                                   f"action={a} wall={j}: {result[0]}")
            nxt, final = next_boundary(boundary, result)
            if final is None:
                lines = new_deal(nxt, roots[i].walls[j])
                following.append((i, a, j, nxt, lines, int(nxt[0]) % 4, -1))
            else:
                ranks = np.argsort(np.argsort(-final, kind="stable"))
                finals[i][a][j] = dict(scores=final.tolist(), ranks=ranks.tolist())
        pending = following
    return finals


def decision_points(log, seat, indices=None):
    """Replay the focus state. Include draws ending in reach, kan or agari."""
    from common import load_libriichi

    state = load_libriichi().state.PlayerState(seat)
    prefix = []
    for index, event in enumerate(log):
        if event["type"] == "start_kyoku":
            prefix = []
        if prefix and (indices is None or index in indices):
            prev = prefix[-1]
            if prev["type"] in ("tsumo", "chi", "pon") and prev["actor"] == seat:
                obs, mask = state.encode_obs(4, False)
                mask = np.asarray(mask, dtype=bool)
                if mask.shape != (46,):
                    raise ValueError(f"Unexpected action mask shape {mask.shape}")
                if mask.sum() >= 2:
                    yield index, prefix, state, np.asarray(obs, dtype=np.float32), mask
        state.update(json.dumps(event))
        prefix.append(event)


def critical_band(obs, mask, predictors, device):
    from common import BASE
    from reader import estimate_opponent_losses
    from tables import discard_values
    import torch

    legal = np.flatnonzero(mask[:37])
    if not predictors or np.unique(BASE[legal]).size < 2:
        return None, None, None
    ev, win, outs = discard_values(obs)
    push = max(legal, key=lambda a: (ev[a], win[a], outs[a], a < 34, -a))
    x = torch.as_tensor(obs[None], device=device)
    ron = {k: model.predict_probs(x)["ron"][0].cpu().numpy() for k, model in predictors.items()}
    joint = 1.0 - np.prod(1.0 - ron["L1"], axis=0)
    fold = min((a for a in legal if BASE[a] != BASE[push]),
               key=lambda a: (joint[BASE[a]], -ev[a], a))
    losses = estimate_opponent_losses(obs[None], base_loss=5200.0)[0]
    risks = [float((p[:, BASE[push]] * losses).sum()) - float((p[:, BASE[fold]] * losses).sum())
             for p in ron.values()]
    low, high = min(risks), max(risks)
    delta = float(ev[push] - ev[fold])
    band = "below" if delta >= high else "above" if delta <= low else "inside"
    return band, delta, [low, high]


def game_roots(g, args, bots, roles, predictors, limit):
    from common import events, opp_riichi_from_obs, stable

    seed, arm, rot = g["seed"], g["arm"], g["rotation"]
    seats = g["seats"]
    lineup = [(p + rot) % 4 for p in range(4)]
    if [roles[i] for i in lineup] != seats:
        raise ValueError(f"Unexpected seat order: {g}")
    if args.table == "A_self":
        seat = (-rot) % 4
        lineup = list(range(4))
    else:
        seat = seats.index("it240")
    log = events(args.games / g["log"])
    candidates = [idx for idx, *_ in decision_points(log, seat)]
    k = min(len(candidates), limit)
    if not k:
        return []
    rng = np.random.default_rng(stable(seed, arm, rot, "e7roots"))
    chosen = set(rng.choice(candidates, size=k, replace=False).tolist())
    roots = []
    for idx, prefix, state, obs, mask in decision_points(log, seat, chosen):
        # Greedy PolicyEngine returns exactly log_softmax(masked _logits) from the
        # actual inference path, including its AMP / CUDA Graph batch geometry.
        actions, logprobs, _, _ = bots["it240"].react_batch([obs], [mask], None)
        lp = np.asarray(logprobs[0], dtype=np.float64)
        legal = np.flatnonzero(mask)
        order = legal[np.argsort(-lp[legal], kind="stable")]
        a_star = int(actions[0])
        if not np.isfinite(lp[legal]).all() or int(order[0]) != a_star:
            raise ValueError(f"Policy output disagrees with legal greedy ranking at {seed}/{idx}")
        selected = order[:1 + args.top]
        band, delta, risk = critical_band(obs, mask, predictors, args.device)
        scores = list(prefix[0]["scores"])
        for e in prefix:
            if e["type"] == "reach_accepted":
                scores[e["actor"]] -= 1000
        record = dict(seed=seed, arm=arm, rotation=rot, seat=seat, index=idx,
                      inclusion=k / len(candidates), turn=int(state.at_turn), shanten=int(state.shanten),
                      any_riichi=bool(opp_riichi_from_obs(obs).any()), rank_now=int(obs[15:19, 0].argmax()),
                      scores_now=scores, a_star=a_star, candidates=selected.tolist(),
                      probs=np.exp(lp[selected]).tolist(), band=band, delta_eff=delta, risk_diff_range=risk)
        walls = [stable(seed, arm, rot, idx, w, "e7") for w in range(args.walls)]
        roots.append(Root(record, prefix.copy(), walls, lineup))
    return roots


def flush(games, engines, args):
    from common import save
    from continuations import completed

    roots = [r for _, group in games for r in group]
    for offset in range(0, len(roots), args.roots_per_batch):
        batch = roots[offset:offset + args.roots_per_batch]
        for root, result in zip(batch, completed_many(batch, engines), strict=True):
            r = root.record
            if args.check:
                ref = completed(root.prefix, r["seat"], r["candidates"],
                                [engines[p] for p in root.lineup], root.walls)
                if ref != result:
                    for a in r["candidates"]:
                        for j, (x, y) in enumerate(zip(ref[a], result[a], strict=True)):
                            if x != y:
                                raise AssertionError(f"{r['seed']}/{r['rotation']}/{r['index']} "
                                                     f"action={a} wall={j}: reference {x}, batched {y}")
            for field in ("ranks", "scores"):
                r[field] = [[end[field][r["seat"]] for end in result[a]] for a in r["candidates"]]
    for path, group in games:
        save(path, [r.record for r in group])
        print(f"{path.name}  roots={len(group)}", flush=True)
    if args.check and roots:
        runs = sum(len(r.walls) * len(r.record["candidates"]) for r in roots)
        print(f"Matched completed(): {len(roots)} roots, {runs} four-seat outcomes", flush=True)


def worker_limit(n_games, args):
    # Share the table-wide cap evenly, respecting each shard's game capacity.
    capacities = [len(range(i, n_games, args.workers)) * args.per_game for i in range(args.workers)]
    if args.max_roots is None:
        return capacities[args.worker_id]
    total = min(args.max_roots, sum(capacities))
    shares = [min(c, total // args.workers) for c in capacities]
    remaining = total - sum(shares)
    while remaining:
        for i, capacity in enumerate(capacities):
            if shares[i] < capacity:
                shares[i] += 1
                remaining -= 1
                if not remaining:
                    break
    return shares[args.worker_id]


def interleaved_games(folder):
    """All games, interleaved across seeds (as decisions._round_robin_games with subset="all").

    Kept local: the server's decisions.py predates the "all" subset.
    """
    from collections import defaultdict
    from common import stable
    from tables import games

    by_seed = defaultdict(list)
    for g in games(folder):
        by_seed[int(g["seed"])].append(g)
    for s, group in by_seed.items():
        perm = np.random.default_rng(stable(s, "all", "game_perm")).permutation(len(group))
        by_seed[s] = [group[i] for i in perm]
    seeds = sorted(by_seed)
    longest = max((len(v) for v in by_seed.values()), default=0)
    return [by_seed[s][pos] for pos in range(longest) for s in seeds if pos < len(by_seed[s])]


def sample(args):
    import torch
    from predict import load_predictor
    from tables import engines

    if args.device.startswith("cuda:"):
        torch.cuda.set_device(torch.device(args.device))
    cfg = read_json(args.games / "manifest.json")["config"]
    expected = read_json(HERE / "configs" / f"{args.table}.json")["tables"]
    if cfg["tables"] != expected:
        raise ValueError(f"{args.table} requires lineup {expected}, got {cfg['tables']}")
    roles = next(iter(expected.values()))
    ordered = interleaved_games(args.games)
    limit = worker_limit(len(ordered), args)
    args.out.mkdir(parents=True, exist_ok=True)
    pending, count, buffered = [], 0, 0
    bots = None
    readers = {}
    with torch.inference_mode():
        for g in ordered[args.worker_id::args.workers]:
            if count >= limit:
                break
            path = args.out / f"{g['seed']}_{g['arm']}_{g['rotation']}.json"
            if path.exists():
                count += len(read_json(path))
                continue
            if bots is None:
                bots = engines(cfg["engines"], args.device)
                slots = [bots[role] for role in roles]
                levels = ("L0", "L0_bag", "L1")
                if args.models and all((args.models / f"{k}.pt").is_file() for k in levels):
                    readers = {k: load_predictor(args.models / f"{k}.pt", args.device)[0] for k in levels}
            group = game_roots(g, args, bots, roles, readers, min(args.per_game, limit - count))
            pending.append((path, group))
            count += len(group)
            buffered += len(group)
            if buffered >= args.roots_per_batch or not group:
                flush(pending, slots, args)
                pending, buffered = [], 0
        if pending:
            flush(pending, slots, args)
    print(f"worker {args.worker_id}/{args.workers}  roots={count}  cap={limit}", flush=True)


def root_files(folder):
    return sorted(folder.glob("[0-9]*_*_[0-3].json"))


def status(args):
    now = time.time()
    files = root_files(args.out)
    n = recent = 0
    for path in files:
        records = read_json(path)
        n += len(records)
        if now - 600 <= path.stat().st_mtime <= now:
            recent += sum(sum(map(len, r["ranks"])) for r in records)
    return dict(games=len(files), roots=n, expected_roots=args.expect,
                continuations_last_10min=recent, continuations_per_min=recent / 10)


def root_statistics(record):
    from scipy.stats import t

    ranks = np.asarray(record["ranks"])
    if (ranks.ndim != 2 or min(ranks.shape) < 2 or ranks.dtype.kind not in "iu"
            or ranks.min() < 0 or ranks.max() > 3):
        raise ValueError("Expected integer ranks 0..3, at least two actions and two walls")
    if len(record["candidates"]) != len(ranks) or record["candidates"][0] != record["a_star"]:
        raise ValueError("First outcome row must be a_star, followed by alternatives")
    rho = 1.5 - ranks
    d = rho - rho[0]
    n = ranks.shape[1]
    left, right = d[:, :n // 2].mean(axis=1), d[:, n // 2:].mean(axis=1)
    # First maximum wins ties, including the zero-gain option in slot zero.
    gain = (right[left.argmax()] + left[right.argmax()]) / 2
    means = d[1:].mean(axis=1)
    se = d[1:].std(axis=1, ddof=1) / np.sqrt(n)
    variable = se > 0
    p = np.where(means > 0, 0., 1.)  # exact constant differences
    p[variable] = t.sf(means[variable] / se[variable], n - 1)
    width = t.ppf(0.975, n - 1) * se
    flat = ((means - width >= -0.05) & (means + width <= 0.05)).sum()
    return float(gain), max(0., float(means.max())), means, min(1., float(p.min() * len(p))), int(flat)


def bh_reject(pvalues):
    ordered = np.sort(pvalues)
    passing = ordered <= 0.1 * np.arange(1, len(ordered) + 1) / len(ordered)
    return pvalues <= ordered[passing][-1] if passing.any() else np.zeros(len(ordered), dtype=bool)


def block_estimates(values, seeds, boot, rng):
    """Reweight seed sums AND root counts in each replicate (unequal cluster sizes)."""
    _, index = np.unique(seeds, return_inverse=True)
    blocks = int(index.max()) + 1
    sums = np.zeros((blocks, values.shape[1]))
    counts = np.zeros_like(sums)
    np.add.at(sums, index, np.nan_to_num(values))
    np.add.at(counts, index, np.isfinite(values))
    # Some seeds may contain no 5th choice. Empty replicate denominators stay missing.
    def ratio(num, den):
        return np.divide(num, den, out=np.full(num.shape, np.nan), where=den > 0)

    point = ratio(sums.sum(axis=0), counts.sum(axis=0))
    draws = np.empty((boot, values.shape[1]))
    for first in range(0, boot, 256):
        size = min(boot - first, 256)
        weights = rng.multinomial(blocks, np.full(blocks, 1 / blocks), size=size)
        draws[first:first + size] = ratio(weights @ sums, weights @ counts)
    return point, draws


def estimate(mean, draws):
    valid = draws[np.isfinite(draws)]
    if not len(valid):
        return dict(mean=None if not np.isfinite(mean) else float(mean), ci95=None, upper95=None)
    low, upper, high = np.quantile(valid, [.025, .95, .975])
    return dict(mean=float(mean), ci95=[float(low), float(high)], upper95=float(upper))


def fraction(count, total):
    return dict(count=int(count), total=int(total), fraction=float(count / total) if total else None)


def analyze(folder, boot, rng):
    files = root_files(folder)
    records = [r for path in files for r in read_json(path)]
    if not records:
        raise ValueError(f"No completed roots in {folder}")
    arms = {r["arm"] for r in records}
    if len(arms) != 1:
        raise ValueError(f"Expected one table in {folder}, found arms {arms}")
    arm = arms.pop()
    label = {"self": "A_self", "s42": "B_s42"}.get(arm, arm)
    stats = [root_statistics(r) for r in records]
    gains, maxima, diffs, pvalues, flat = zip(*stats)
    seeds = [r["seed"] for r in records]
    values = np.full((len(records), 5), np.nan)  # G, followed by 2nd..5th choices
    values[:, 0] = gains
    for i, alts in enumerate(diffs):
        values[i, 1:1 + min(4, len(alts))] = alts[:4]
    point, draws = block_estimates(values, seeds, boot, rng)
    significant = bh_reject(np.array(pvalues))

    def group(mask):
        subset = significant[np.asarray(mask, dtype=bool)]
        return fraction(subset.sum(), len(subset))

    groups = {}
    if any(r.get("band") is not None for r in records):
        for band in ("below", "inside", "above", None):
            groups["band_" + (band or "null")] = group([r.get("band") == band for r in records])
    for flag in (False, True):
        groups[f"any_riichi_{int(flag)}"] = group([bool(r["any_riichi"]) == flag for r in records])
        groups["turn_ge10" if flag else "turn_lt10"] = group([(r["turn"] >= 10) == flag for r in records])
    curve = [dict(choice=j + 1, roots=int(np.isfinite(values[:, j]).sum()),
                  **estimate(point[j], draws[:, j])) for j in range(1, 5)]
    result = dict(games=len(files), roots=len(records), seeds=len(set(seeds)),
                  walls_per_root=dict(Counter(len(r["ranks"][0]) for r in records)),
                  gain=estimate(point[0], draws[:, 0]), in_sample_max=float(np.mean(maxima)),
                  significant=fraction(significant.sum(), len(records)), groups=groups,
                  deviation_curve=curve, flat=fraction(sum(flat), sum(map(len, diffs))))
    return label, result, draws[:, 0], np.asarray(gains)


def render_report(out, tables, difference, histograms):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def fmt(x):
        return "—" if x is None else f"{x:.4f}"

    def interval(e):
        return "—" if e["ci95"] is None else "[" + ", ".join(map(fmt, e["ci95"])) + "]"

    groups_cn = {"band_below": "临界带下方", "band_inside": "临界带内", "band_above": "临界带上方",
                 "band_null": "临界带未定义", "any_riichi_0": "无对手立直", "any_riichi_1": "有对手立直",
                 "turn_ge10": "巡目 ≥ 10", "turn_lt10": "巡目 < 10"}
    lines = ["# E7 局部扰动检验", "", "| 牌桌 | 根数 | 种子数 | 交叉拟合 G | 95% 区间 | 单侧 95% 上界 | 样本内最大值 |",
             "|---|---:|---:|---:|---|---:|---:|"]
    for name, r in tables.items():
        g = r["gain"]
        lines.append(f"| {name} | {r['roots']} | {r['seeds']} | {fmt(g['mean'])} | {interval(g)} | "
                     f"{fmt(g['upper95'])} | {fmt(r['in_sample_max'])} |")
    if difference:
        lines += ["", f"{difference['contrast']} 的 G 差为 {fmt(difference['mean'])}，"
                      f"95% 区间为 {interval(difference)}。"]
    lines += ["", "| 牌桌 | 分组 | 显著更好的根数 | 根数 | 比例 |", "|---|---|---:|---:|---:|"]
    for name, r in tables.items():
        for key, g in {"all": r["significant"], **r["groups"]}.items():
            lines.append(f"| {name} | {groups_cn.get(key, '全部')} | {g['count']} | {g['total']} | {fmt(g['fraction'])} |")
    lines += ["", "| 牌桌 | 概率排序 | 根数 | 平均顺位收益差 | 95% 区间 |", "|---|---:|---:|---:|---|"]
    for name, r in tables.items():
        for e in r["deviation_curve"]:
            lines.append(f"| {name} | {e['choice']} | {e['roots']} | {fmt(e['mean'])} | {interval(e)} |")
    lines += ["", "| 牌桌 | 配对区间完全落入 ±0.05 的替代动作数 | 替代动作总数 | 比例 |", "|---|---:|---:|---:|"]
    for name, r in tables.items():
        f = r["flat"]
        lines.append(f"| {name} | {f['count']} | {f['total']} | {fmt(f['fraction'])} |")
    (out / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    fig, (hist, curve) = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    bins = np.histogram_bin_edges(np.concatenate(histograms), bins=25)
    for (name, r), gains in zip(tables.items(), histograms):
        hist.hist(gains, bins=bins, alpha=.5, label=name)
        entries = [e for e in r["deviation_curve"] if e["mean"] is not None]
        x = [e["choice"] for e in entries]
        line, = curve.plot(x, [e["mean"] for e in entries], "o-", label=name)
        for e in entries:
            if e["ci95"] is not None:
                curve.vlines(e["choice"], *e["ci95"], color=line.get_color())
    hist.set(xlabel="Cross-fitted gain G (rank units)", ylabel="Roots")
    curve.axhline(0, linewidth=.8, color="gray")
    curve.set(xlabel="Policy probability rank", ylabel="Paired rank gain vs. first choice", xticks=[2, 3, 4, 5])
    hist.legend()
    curve.legend()
    fig.savefig(out / "e7.png", dpi=160)
    plt.close(fig)


def summarize(args):
    tables, draws, histograms = {}, [], []
    streams = np.random.SeedSequence(args.seed).spawn(len(args.roots))
    for folder, stream in zip(args.roots, streams):
        name, result, reps, gains = analyze(folder, args.boot, np.random.default_rng(stream))
        if name in tables:
            raise ValueError(f"Duplicate table {name}")
        tables[name] = result
        draws.append(reps)
        histograms.append(gains)
    difference = None
    if len(tables) == 2:
        a, b = tables
        difference = dict(contrast=f"{a} − {b}", **estimate(
            tables[a]["gain"]["mean"] - tables[b]["gain"]["mean"], draws[0] - draws[1]))
    args.out.mkdir(parents=True, exist_ok=True)
    summary = dict(bootstrap_replicates=args.boot, bootstrap_seed=args.seed, tables=tables, difference=difference)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False, ensure_ascii=False)
                                           + "\n", encoding="utf-8")
    render_report(args.out, tables, difference, histograms)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    s = commands.add_parser("sample")
    s.add_argument("--table", choices=("A_self", "B_s42"), required=True)
    s.add_argument("--games", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    s.add_argument("--device", default="cuda:0")
    s.add_argument("--worker-id", type=int, default=0)
    s.add_argument("--workers", type=int, default=1)
    s.add_argument("--walls", type=int, default=64)
    s.add_argument("--per-game", type=int, default=2)
    s.add_argument("--top", type=int, default=4)
    s.add_argument("--max-roots", type=int, help="table-wide root budget across all workers")
    s.add_argument("--roots-per-batch", type=int, default=8)
    s.add_argument("--models", type=Path)
    s.add_argument("--check", action="store_true", help="compare every new root to completed()")
    st = commands.add_parser("status")
    st.add_argument("--out", type=Path, required=True)
    st.add_argument("--expect", type=int, help="expected number of roots")
    summary = commands.add_parser("summarize")
    summary.add_argument("--roots", nargs="+", type=Path, required=True)
    summary.add_argument("--out", type=Path, required=True)
    summary.add_argument("--boot", type=int, default=10000)
    summary.add_argument("--seed", type=int, default=2026120501)
    args = p.parse_args()
    if args.command == "sample":
        if not (0 <= args.worker_id < args.workers and args.walls >= 2 and
                min(args.per_game, args.top, args.roots_per_batch) > 0 and
                (args.max_roots is None or args.max_roots >= 0)):
            p.error("invalid sampling limits, wall count or worker id")
        sample(args)
    elif args.command == "status":
        print(json.dumps(status(args), ensure_ascii=False))
    else:
        if len(args.roots) > 2 or args.boot < 1 or args.seed < 0:
            p.error("summarize needs one or two root directories, positive --boot and nonnegative --seed")
        summarize(args)


if __name__ == "__main__":
    main()
