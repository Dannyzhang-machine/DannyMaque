"""Dual-settlement multi-model championship & duplicate 1v3 holdout benchmark.

Supports:
1. `run` / `summarize`: Balanced N-model all-4-combinations x 24-seat-permutations tournament
   sharded across GPUs/workers, scored simultaneously under BOTH:
   - Symmetric placement utility u_sym = (3, 1, -1, -3) / 3 (and average rank), and
   - Mahjong Soul Saint-3 ladder points u_saint3 = (+135, +65, -5, -255) - ((25000 - S) // 1000).
   Can also re-summarize any existing `tournament.py` output directory (`parts/*.json`)!
2. `one_vs_three`: High-seed duplicate 1v3 evaluation of multiple challengers against a single
   held-out champion (e.g., zero-contact external Mortal v4 `mortal_298k`), scored under BOTH
   symmetric rank/utility and Saint-3 ladder points with paired seed-cluster 95% CIs and p-values.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import NormalDist

import numpy as np

_EVAL_COMMON = str(Path(__file__).resolve().parents[1] / "utils/eval_common")
if _EVAL_COMMON not in sys.path:
    sys.path.insert(0, _EVAL_COMMON)
from common import RL, ROOT, interval, load_libriichi, read, save, utilities  # noqa: E402, F401

KEY_TOUR = 0x746F7572
KEY_1V3 = 0x686F6C64

STAT_KEYS = (
    "horas", "tsumos", "rons", "hora_points",
    "houjuus", "houjuu_points", "riichis", "riichi_horas", "riichi_houjuus",
    "fuuros", "fuuro_horas", "fuuro_houjuus", "dama_horas", "ryuukyoku_plus",
)


def schedule(n: int):
    return [list(itertools.permutations(c)) for c in itertools.combinations(range(n), 4)]


def _resolve_spec(spec: str) -> tuple[str, Path]:
    kind, raw = spec.split(":", 1)
    p = Path(raw)
    return kind, (p if p.is_absolute() else (ROOT / p)).resolve()


def _format_style_metrics(kyokus: int, ryuukyokus: int, st: list[int]) -> dict:
    k = max(kyokus, 1)
    ry = max(ryuukyokus, 1)
    c = dict(zip(STAT_KEYS, (int(x) for x in st)))
    c["kyokus"] = int(kyokus)
    c["ryuukyokus"] = int(ryuukyokus)
    return dict(
        kyokus=int(kyokus),
        ryuukyokus=int(ryuukyokus),
        hora_rate=c["horas"] / k,
        tsumo_rate=c["tsumos"] / k,
        ron_rate=c["rons"] / k,
        houjuu_rate=c["houjuus"] / k,
        riichi_rate=c["riichis"] / k,
        fuuro_rate=c["fuuros"] / k,
        avg_hora_points=(c["hora_points"] / c["horas"]) if c["horas"] else 0.0,
        avg_houjuu_points=(c["houjuu_points"] / c["houjuus"]) if c["houjuus"] else 0.0,
        riichi_hora_rate=(c["riichi_horas"] / c["riichis"]) if c["riichis"] else 0.0,
        riichi_houjuu_rate=(c["riichi_houjuus"] / c["riichis"]) if c["riichis"] else 0.0,
        fuuro_hora_rate=(c["fuuro_horas"] / c["fuuros"]) if c["fuuros"] else 0.0,
        fuuro_houjuu_rate=(c["fuuro_houjuus"] / c["fuuros"]) if c["fuuros"] else 0.0,
        dama_hora_rate=c["dama_horas"] / k,
        ryuukyoku_plus_rate=c["ryuukyoku_plus"] / ry,
        counts=c,
    )


def _groups(out, seeds, ntables, shard, shards, blocks, fast):
    """Keep part numbers stable. Only greedy, fixed-shape workers batch across seeds."""
    if not 0 <= shard < shards or blocks < 1:
        raise ValueError("Invalid tournament shard or batch size")
    pending = []
    for task in range(shard, seeds * ntables, shards):
        seed_i, table_i = divmod(task, ntables)
        path = out / "parts" / f"{task:06d}.json"
        if path.exists():
            continue
        if pending and (len(pending) == blocks or (not fast and pending[0][0] != seed_i)):
            yield pending
            pending = []
        pending.append((seed_i, table_i, path))
    if pending:
        yield pending


def worker(out: Path, shard: int, shards: int, blocks: int | None = None):
    cfg = read(out / "manifest.json")
    fast = cfg.get("version", 1) == 2
    if fast:
        os.environ.update(MJ_GRAPH_FIXED_BATCH="64", MJ_OVERLAP_GRAPH_INPUT="1", MJ_FAST_EVAL="1")
        os.environ.setdefault("MJ_HAND_ANALYSIS_CACHE", "8192")
    if blocks is None:
        blocks = cfg.get("blocks", 15 if fast else 4)
    import torch
    from mjselfplay.evaluate import make_engine

    torch.set_num_threads(1)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    engines = None
    tables = schedule(len(cfg["models"]))
    key = int(cfg.get("key", KEY_TOUR))

    for group in _groups(out, cfg["seeds"], len(tables), shard, shards, blocks, fast):
        if engines is None:
            engines = [make_engine(v["spec"], device, n) for n, v in cfg["models"].items()]
            for engine in engines:
                if fast and (engine.temperature or engine.epsilon):
                    raise ValueError("Fast tournament requires greedy engines")
                engine.branch_actions_only = (
                    fast and callable(getattr(engine, "react_actions", None))
                    and not getattr(engine, "enable_rule_based_agari_guard", False)
                    and not getattr(engine, "fp32_guard_margin", 0)
                )
            table_runner = load_libriichi().arena.Table(disable_progress_bar=True)
        if not fast:
            for engine in engines:
                engine.seed(cfg["seed_start"] + group[0][0])
        seats = [row for _, t, _ in group for row in tables[t]]
        pairs = [(cfg["seed_start"] + s, key) for s, t, path in group for _ in tables[t]]
        stats = hasattr(type(table_runner), "play_with_stats")
        play = table_runner.play_with_stats if stats else table_runner.play
        raw = play(engines, seats, pairs)
        if len(raw) != len(seats) or any(sorted(r[1]) != [0, 1, 2, 3] for r in raw):
            raise RuntimeError("Invalid table results")
        for i, (seed_i, table_i, path) in enumerate(group):
            rows = raw[24 * i : 24 * (i + 1)]
            payload = dict(seed_index=seed_i, table_index=table_i, seats=tables[table_i],
                           games=[(list(r[0]), list(r[1])) for r in rows])
            if stats:
                payload["stats"] = [(int(k), int(d), [list(map(int, x)) for x in st])
                                    for _, _, k, d, st in rows]
            save(path, payload)


def summarize_dir(out: Path, result_path: Path | None = None) -> dict:
    cfg = read(out / "manifest.json")
    names = list(cfg["models"])
    n, seeds = len(names), int(cfg["seeds"])
    tables = schedule(n)
    games_per_seed_per_model = len(tables) * 24 * 4 // n

    rank_sums = np.zeros((seeds, n), dtype=np.float64)
    sym_sums = np.zeros((seeds, n), dtype=np.float64)
    saint_sums = np.zeros((seeds, n), dtype=np.float64)
    score_sums = np.zeros((seeds, n), dtype=np.float64)
    counts = np.zeros((seeds, n), dtype=np.int64)
    ranks = np.zeros((n, 4), dtype=np.int64)
    pair_wins = np.zeros((n, n), dtype=np.int64)
    pair_games = np.zeros((n, n), dtype=np.int64)
    model_kyokus = np.zeros(n, dtype=np.int64)
    model_ryuukyokus = np.zeros(n, dtype=np.int64)
    model_stats = np.zeros((n, len(STAT_KEYS)), dtype=np.int64)
    has_stats = True

    for s in range(seeds):
        for t, expected in enumerate(tables):
            d = read(out / "parts" / f"{s * len(tables) + t:06d}.json")
            assert d["seed_index"] == s and d["table_index"] == t
            assert d["seats"] == [list(x) for x in expected] and len(d["games"]) == 24
            g_stats = d.get("stats")
            if g_stats is None or len(g_stats) != 24:
                has_stats = False
            for gi, (seats, (scores, rr)) in enumerate(zip(d["seats"], d["games"])):
                ru, su = utilities(scores, rr)
                for seat, model in enumerate(seats):
                    rank_sums[s, model] += rr[seat] + 1
                    sym_sums[s, model] += ru[seat]
                    saint_sums[s, model] += su[seat]
                    score_sums[s, model] += scores[seat]
                    counts[s, model] += 1
                    ranks[model, rr[seat]] += 1
                    if has_stats:
                        ky, ry, st_rows = g_stats[gi]
                        model_kyokus[model] += ky
                        model_ryuukyokus[model] += ry
                        model_stats[model] += st_rows[seat]
                    for other_seat, other in enumerate(seats):
                        if model != other:
                            pair_games[model, other] += 1
                            pair_wins[model, other] += rr[seat] < rr[other_seat]

    assert np.all(counts == games_per_seed_per_model), (counts, games_per_seed_per_model)
    rank_means = rank_sums / counts
    sym_means = sym_sums / counts
    saint_means = saint_sums / counts
    score_means = score_sums / counts

    rng = np.random.default_rng(20261125)
    boot_idx = rng.integers(0, seeds, (4000, seeds))
    rank_ci = np.quantile(rank_means[boot_idx].mean(axis=1), [0.025, 0.975], axis=0)
    sym_ci = np.quantile(sym_means[boot_idx].mean(axis=1), [0.025, 0.975], axis=0)
    saint_ci = np.quantile(saint_means[boot_idx].mean(axis=1), [0.025, 0.975], axis=0)

    rows = []
    for i in np.argsort(rank_means.mean(axis=0)):
        row = dict(
            name=names[i],
            avg_rank=float(rank_means[:, i].mean()),
            rank_ci95=rank_ci[:, i].tolist(),
            avg_sym_u=float(sym_means[:, i].mean()),
            sym_u_ci95=sym_ci[:, i].tolist(),
            avg_saint3_pt=float(saint_means[:, i].mean()),
            saint3_pt_ci95=saint_ci[:, i].tolist(),
            avg_score=float(score_means[:, i].mean()),
            games=int(counts[:, i].sum()),
            rank_rate=(ranks[i] / ranks[i].sum()).tolist(),
        )
        if has_stats:
            row["style"] = _format_style_metrics(int(model_kyokus[i]), int(model_ryuukyokus[i]), model_stats[i].tolist())
        rows.append(row)

    nd = NormalDist()
    n_pairs = n * (n - 1) // 2
    z_pair = nd.inv_cdf(0.975)
    z_bonf = nd.inv_cdf(1.0 - 0.05 / (2 * max(1, n_pairs)))
    pairs = []
    for i, j in itertools.combinations(range(n), 2):
        d_rank = rank_means[:, i] - rank_means[:, j]
        d_sym = sym_means[:, i] - sym_means[:, j]
        d_saint = saint_means[:, i] - saint_means[:, j]

        def _stat(arr):
            m = float(arr.mean())
            se = float(arr.std(ddof=1) / np.sqrt(seeds))
            pv = float(2.0 * (1.0 - nd.cdf(abs(m) / se))) if se > 0 else (0.0 if m != 0 else 1.0)
            return dict(
                diff=m,
                se=se,
                p_value=pv,
                pairwise_ci95=[m - z_pair * se, m + z_pair * se],
                simultaneous_ci95=[m - z_bonf * se, m + z_bonf * se],
            )

        pairs.append(dict(
            a=names[i],
            b=names[j],
            rank=_stat(d_rank),
            sym_u=_stat(d_sym),
            saint3_pt=_stat(d_saint),
        ))

    res = dict(
        complete=True,
        seeds=seeds,
        total_games=int(seeds * len(tables) * 24),
        games_per_model=int(seeds * games_per_seed_per_model),
        names=names,
        models=cfg["models"],
        ranking_by_rank=rows,
        ranking_by_saint3=[r["name"] for r in sorted(rows, key=lambda r: -r["avg_saint3_pt"])],
        pair_differences=pairs,
        head_to_head_wins=pair_wins.tolist(),
        head_to_head_games=pair_games.tolist(),
    )
    save(result_path or (out / "dual_results.json"), res)
    return res


def run_tournament(args):
    if args.blocks is not None and args.blocks < 1:
        raise ValueError("--blocks must be positive")
    if args.shard is not None:
        worker(args.out, args.shard, args.shards, blocks=args.blocks)
        return
    raw_models = read(args.models)
    if len(raw_models) < 4:
        raise ValueError("At least 4 models required for a 4-player tournament")
    models_manifest = {}
    for name, spec in raw_models.items():
        kind, p = _resolve_spec(spec)
        models_manifest[name] = dict(
            spec=f"{kind}:{p}",
            sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
        )
    cfg = dict(version=1, seeds=args.seeds, seed_start=args.seed_start, key=KEY_TOUR, models=models_manifest)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parts").mkdir(exist_ok=True)
    mpath = args.out / "manifest.json"
    # Never mix an existing v1 tournament with the new batching/inference contract.
    previous = read(mpath) if mpath.exists() else None
    if not args.reference and (previous is None or previous.get("version") == 2):
        blocks = args.blocks or (previous or {}).get("blocks", 15)
        cfg.update(version=2, evaluation="greedy-fixed64", blocks=blocks)
    if previous is not None and previous != cfg:
        raise ValueError("Manifest mismatch in existing output directory")
    save(mpath, cfg)

    devices = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if d.strip()]
    per_gpu = args.workers_per_gpu or (1 if cfg["version"] == 2 else 2)
    total_shards = len(devices) * max(1, per_gpu)
    jobs = []
    try:
        for s in range(total_shards):
            dev = devices[s % len(devices)]
            log = (args.out / f"worker{s}.log").open("a", encoding="utf-8")
            p = subprocess.Popen(
                [
                    sys.executable, str(Path(__file__).resolve()), "run",
                    "--models", str(args.models),
                    "--out", str(args.out),
                    "--shard", str(s),
                    "--shards", str(total_shards),
                    "--blocks", str(args.blocks if args.blocks is not None else cfg.get("blocks", 4)),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": dev},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            jobs.append((p, log))
        while any(p.poll() is None for p, _ in jobs):
            if any(p.poll() not in (None, 0) for p, _ in jobs):
                raise RuntimeError("Dual tournament worker failed; completed parts preserved")
            time.sleep(2)
        if any(p.returncode != 0 for p, _ in jobs):
            raise RuntimeError("Dual tournament worker failed")
    finally:
        for p, log in jobs:
            if p.poll() is None:
                p.terminate()
            p.wait()
            log.close()
    summarize_dir(args.out)


def worker_1v3(out: Path, shard: int, shards: int, batch_seeds: int = 8):
    import torch
    from mjselfplay.evaluate import make_engine

    torch.set_num_threads(1)
    cfg = read(out / "manifest_1v3.json")
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    all_engines = None
    names = list(cfg["challengers"])
    seeds = int(cfg["seeds"])
    key = int(cfg["key"])

    pending = [
        si for si in range(seeds)
        if si % shards == shard and not (out / "parts_1v3" / f"{si:06d}.json").exists()
    ]
    for start in range(0, len(pending), batch_seeds):
        chunk = pending[start : start + batch_seeds]
        if all_engines is None:
            champ = make_engine(cfg["champion"]["spec"], device, cfg["champion"]["name"])
            chals = [make_engine(cfg["challengers"][n]["spec"], device, n) for n in names]
            all_engines = [champ, *chals]
        for e in all_engines:
            e.seed(cfg["seed_start"] + chunk[0])
            e.branch_actions_only = False

        # Batch ALL seeds in `chunk` x ALL challengers x ALL 4 seat rotations into ONE high-throughput GPU call!
        seats_batch = []
        seed_pairs = []
        for si in chunk:
            seed = cfg["seed_start"] + si
            for ci in range(1, len(names) + 1):
                seats_batch.extend([
                    [ci, 0, 0, 0],
                    [0, ci, 0, 0],
                    [0, 0, ci, 0],
                    [0, 0, 0, ci],
                ])
                seed_pairs.extend([(seed, key)] * 4)

        table_runner = load_libriichi().arena.Table(disable_progress_bar=True)
        if hasattr(type(table_runner), "play_with_stats"):
            raw = table_runner.play_with_stats(all_engines, seats_batch, seed_pairs)
            all_games = [(list(sc), list(rk)) for sc, rk, _, _, _ in raw]
            all_stats = [
                (int(ky), int(ry), [int(x) for x in st[rot]])
                for idx_g, (_, _, ky, ry, st) in enumerate(raw)
                for rot in (idx_g % 4,)
            ]
        else:
            raw = table_runner.play(all_engines, seats_batch, seed_pairs)
            all_games = [(list(sc), list(rk)) for sc, rk in raw]
            all_stats = None

        pos = 0
        for si in chunk:
            seed = cfg["seed_start"] + si
            by_chal = {}
            for n in names:
                g_slice = all_games[pos : pos + 4]
                s_slice = all_stats[pos : pos + 4] if all_stats is not None else None
                by_chal[n] = dict(games=g_slice, stats=s_slice)
                pos += 4
            save(out / "parts_1v3" / f"{si:06d}.json", dict(seed_index=si, seed=seed, results=by_chal))


def run_1v3(args):
    if args.shard is not None:
        worker_1v3(args.out, args.shard, args.shards, batch_seeds=args.blocks)
        return
    raw = read(args.config)
    ck, cp = _resolve_spec(raw["champion"])
    champ_info = dict(
        name=raw.get("champion_name", "champion"),
        spec=f"{ck}:{cp}",
        sha256=hashlib.sha256(cp.read_bytes()).hexdigest(),
    )
    chals = {}
    for name, spec in raw["challengers"].items():
        k, p = _resolve_spec(spec)
        chals[name] = dict(spec=f"{k}:{p}", sha256=hashlib.sha256(p.read_bytes()).hexdigest())
    cfg = dict(version=1, seeds=args.seeds, seed_start=args.seed_start, key=KEY_1V3, champion=champ_info, challengers=chals)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "parts_1v3").mkdir(exist_ok=True)
    mpath = args.out / "manifest_1v3.json"
    if mpath.exists() and read(mpath) != cfg:
        raise ValueError("1v3 manifest mismatch in existing output directory")
    save(mpath, cfg)

    devices = [d.strip() for d in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if d.strip()]
    total_shards = len(devices) * max(1, args.workers_per_gpu)
    jobs = []
    try:
        for s in range(total_shards):
            dev = devices[s % len(devices)]
            log = (args.out / f"worker_1v3_{s}.log").open("a", encoding="utf-8")
            p = subprocess.Popen(
                [
                    sys.executable, str(Path(__file__).resolve()), "one_vs_three",
                    "--config", str(args.config),
                    "--out", str(args.out),
                    "--shard", str(s),
                    "--shards", str(total_shards),
                    "--blocks", str(args.blocks),
                ],
                env={**os.environ, "CUDA_VISIBLE_DEVICES": dev},
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            jobs.append((p, log))
        while any(p.poll() is None for p, _ in jobs):
            if any(p.poll() not in (None, 0) for p, _ in jobs):
                raise RuntimeError("1v3 worker failed")
            time.sleep(2)
        if any(p.returncode != 0 for p, _ in jobs):
            raise RuntimeError("1v3 worker failed")
    finally:
        for p, log in jobs:
            if p.poll() is None:
                p.terminate()
            p.wait()
            log.close()

    # Summarize paired duplicate 1v3 results across all challengers
    seeds = int(cfg["seeds"])
    names = list(chals)
    per_seed_rank = {n: np.zeros(seeds, dtype=np.float64) for n in names}
    per_seed_sym = {n: np.zeros(seeds, dtype=np.float64) for n in names}
    per_seed_saint = {n: np.zeros(seeds, dtype=np.float64) for n in names}
    rank_hist = {n: np.zeros(4, dtype=np.int64) for n in names}
    ky_tot = {n: 0 for n in names}
    ry_tot = {n: 0 for n in names}
    st_tot = {n: np.zeros(len(STAT_KEYS), dtype=np.int64) for n in names}
    has_stats = True

    for si in range(seeds):
        d = read(args.out / "parts_1v3" / f"{si:06d}.json")
        for n in names:
            entry = d["results"][n]
            rks, syms, sts = [], [], []
            for rot, (scores, rr) in enumerate(entry["games"]):
                ru, su = utilities(scores, rr)
                rks.append(rr[rot] + 1)
                syms.append(ru[rot])
                sts.append(su[rot])
                rank_hist[n][rr[rot]] += 1
            per_seed_rank[n][si] = np.mean(rks)
            per_seed_sym[n][si] = np.mean(syms)
            per_seed_saint[n][si] = np.mean(sts)
            if entry.get("stats") is None:
                has_stats = False
            else:
                for ky, ry, row_st in entry["stats"]:
                    ky_tot[n] += ky
                    ry_tot[n] += ry
                    st_tot[n] += row_st

    nd = NormalDist()
    summary_rows = {}
    for n in names:
        rk_arr = per_seed_rank[n]
        sy_arr = per_seed_sym[n]
        st_arr = per_seed_saint[n]
        rk_m = float(rk_arr.mean())
        rk_se = float(rk_arr.std(ddof=1) / np.sqrt(seeds))
        pv_vs_25 = float(2.0 * (1.0 - nd.cdf(abs(rk_m - 2.5) / rk_se))) if rk_se > 0 else 1.0
        row = dict(
            games=seeds * 4,
            avg_rank=rk_m,
            rank_se=rk_se,
            rank_ci95=[rk_m - 1.959964 * rk_se, rk_m + 1.959964 * rk_se],
            p_value_vs_2_5=pv_vs_25,
            sym_u=interval(sy_arr.tolist()),
            saint3_pt=interval(st_arr.tolist()),
            rank_rate=(rank_hist[n] / rank_hist[n].sum()).tolist(),
        )
        if has_stats:
            row["style"] = _format_style_metrics(ky_tot[n], ry_tot[n], st_tot[n].tolist())
        summary_rows[n] = row

    paired = {}
    for a, b in itertools.combinations(names, 2):
        dr = per_seed_rank[a] - per_seed_rank[b]
        ds = per_seed_saint[a] - per_seed_saint[b]
        paired[f"{a}_minus_{b}"] = dict(
            rank_diff=interval(dr.tolist()),
            saint3_pt_diff=interval(ds.tolist()),
        )

    save(args.out / "holdout_1v3_results.json", dict(
        seeds=seeds,
        games_per_challenger=seeds * 4,
        champion=champ_info,
        challengers=chals,
        results=summary_rows,
        paired_differences=paired,
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("run")
    pr.add_argument("--models", type=Path, required=True)
    pr.add_argument("--out", type=Path, required=True)
    pr.add_argument("--seeds", type=int, default=1500)
    pr.add_argument("--seed-start", type=int, default=995000000)
    pr.add_argument("--workers-per-gpu", type=int, help="Workers per GPU (fast 1, reference 2)")
    pr.add_argument("--blocks", type=int, help="24-game groups per batch (fast 15, reference 4)")
    pr.add_argument("--reference", action="store_true", help="Use the original full-output v1 worker")
    pr.add_argument("--shard", type=int)
    pr.add_argument("--shards", type=int, default=1)

    ps = sub.add_parser("summarize")
    ps.add_argument("out", type=Path)
    ps.add_argument("--result", type=Path)

    po = sub.add_parser("one_vs_three")
    po.add_argument("--config", type=Path, required=True)
    po.add_argument("--out", type=Path, required=True)
    po.add_argument("--seeds", type=int, default=1000)
    po.add_argument("--seed-start", type=int, default=998000000)
    po.add_argument("--workers-per-gpu", type=int, default=2)
    po.add_argument("--blocks", type=int, default=8)
    po.add_argument("--shard", type=int)
    po.add_argument("--shards", type=int, default=1)

    args = p.parse_args()
    if args.cmd == "run":
        run_tournament(args)
    elif args.cmd == "summarize":
        summarize_dir(args.out, args.result)
    elif args.cmd == "one_vs_three":
        run_1v3(args)
