"""H2: Strict G4 channel quantities on real held-out decision states (GPU forward probe).

1. Strict signal divergence (delta_signal):
   On identical real game states (same concealed hand + public table), evaluate
   all 10 Strong-10 policies on:
   - legal-riichi states (mask[37] & mask[45] or discards): greedy riichi rate,
     pairwise action disagreement, and exact P(riichi | s, pi) spread across the
     6 PolicyEngine policies (and greedy agreement across all 10 including Mortal).
   - legal-call states (chi/pon/daiminkan legal alongside pass mask[45]):
     greedy call rate, pairwise disagreement, and exact P(call | s, pi) spread.

2. Strict targeting frequency (alpha_target) via bit-for-bit causal score swap:
   On real mid/late-match states (East 3..South 4) where the highest-scoring
   and lowest-scoring opponents differ by >= 4000 pts, create a second
   version of the state by swapping only those two opponents' scores in
   `start_kyoku` (leaving focal player's own score, hand, dora, and every
   draw/discard/call/riichi event in the kyoku bit-for-bit identical!).
   Measure greedy action flip rate and policy TV distance across:
   - symmetric-rank policies (it240, rl_v1, pi0, Clone_Furo, Clone_Menzen,
     S42, m298k, m582500, MortalC)
   - fourth-place-averse policy (saint3)
   Stratified by overall, South round, and threat (opponent riichi).
"""
from __future__ import annotations

import argparse
import gzip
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
for p in (str(V4), str(EXPL / "v2"), str(EXPL), str(ROOT / "training/selfplay")):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import load_libriichi  # noqa: E402
from mjselfplay.evaluate import make_engine  # noqa: E402
from layout import MORTAL_FAMILY, NAMES, PI0_FAMILY, SPECS  # noqa: E402


def _load_json_maybe_gz(path: Path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        lines = [line.strip() for line in fh if line.strip()]
    if not lines:
        return []
    if len(lines) == 1 and lines[0].startswith("["):
        return json.loads(lines[0])
    return [json.loads(line) for line in lines]


def iter_game_logs(games_dir: Path, max_games: int):
    """Read mjai event lists from explanation/tables.py output directory."""
    from tables import games

    count = 0
    if (games_dir / "manifest.json").is_file():
        for g in games(games_dir):
            log_path = games_dir / g["log"]
            if not log_path.is_file():
                continue
            log = _load_json_maybe_gz(log_path)
            if isinstance(log, list) and log:
                yield log
                count += 1
                if count >= max_games:
                    return
        return
    files = sorted(games_dir.glob("*.json.gz"))
    for f in files:
        log = _load_json_maybe_gz(f)
        if isinstance(log, list) and log:
            yield log
            count += 1
            if count >= max_games:
                return


def generate_fresh_logs(n_seeds: int, device: str):
    """Fallback: quickly play n_seeds x 4 rotations of it240 self-play to collect logs."""
    libriichi = load_libriichi()
    eng = make_engine(SPECS["it240"], torch.device(device), "it240")
    logs = []
    # Use Table with log capture via explanation/tables.py if needed
    sim = libriichi.arena.Table(disable_progress_bar=True)
    # Check if play_with_logs exists; otherwise use explanation/tables.py runner
    raise RuntimeError("No existing games_dir found; pass --games-dir pointing to tables.py logs")


def collect_states(games_dir: Path, max_games: int, max_riichi: int, max_call: int, max_swap: int, seed: int):
    libriichi = load_libriichi()
    rng = np.random.default_rng(seed)

    riichi_obs, riichi_mask = [], []
    call_obs, call_mask = [], []
    swap_orig_obs, swap_alt_obs, swap_mask, swap_meta = [], [], [], []

    n_games = 0
    for log in iter_game_logs(games_dir, max_games):
        n_games += 1
        # Split log into kyokus
        kyokus = []
        cur = []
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

            # Sample one random seat per kyoku for independence
            seat = int(rng.integers(0, 4))
            others = [s for s in range(4) if s != seat]
            hi = max(others, key=lambda s: (scores[s], -s))
            lo = min(others, key=lambda s: (scores[s], s))
            opp_gap = scores[hi] - scores[lo]
            can_swap = is_late_match and opp_gap >= 4000 and len(swap_orig_obs) < max_swap

            st = libriichi.state.PlayerState(seat)
            st_swap = None
            if can_swap:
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

                # Check if player `seat` faces a decision right AFTER this event
                line_orig = json.dumps(ev)
                st.update(line_orig)
                if st_swap is not None:
                    st_swap.update(json.dumps(start_swap) if idx == 0 else line_orig)

                if ev_type in ("tsumo", "chi", "pon") and ev.get("actor") == seat:
                    obs, mask = st.encode_obs(4, False)
                    mask = np.asarray(mask, dtype=bool)
                    if mask.sum() < 2:
                        continue
                    obs_a = np.asarray(obs, dtype=np.float32)
                    # 1. Legal riichi state
                    if mask[37] and len(riichi_obs) < max_riichi:
                        riichi_obs.append(obs_a)
                        riichi_mask.append(mask)
                    # 2. Causal score-swap state (sample ~25% of turns to spread across games)
                    if st_swap is not None and len(swap_orig_obs) < max_swap and rng.random() < 0.25:
                        obs_sw, mask_sw = st_swap.encode_obs(4, False)
                        mask_sw = np.asarray(mask_sw, dtype=bool)
                        # Sanity invariant: legal action mask must be bit-for-bit identical!
                        assert np.array_equal(mask, mask_sw), "Score swap changed legal mask!"
                        swap_orig_obs.append(obs_a)
                        swap_alt_obs.append(np.asarray(obs_sw, dtype=np.float32))
                        swap_mask.append(mask)
                        swap_meta.append(dict(
                            is_south=is_south, kyoku=kyoku_num, opp_gap=int(opp_gap),
                            opp_riichi=opp_riichi, own_score=int(scores[seat]),
                            has_riichi=bool(mask[37]),
                        ))
                elif ev_type == "dahai" and ev.get("actor") != seat:
                    # Potential call opportunity (chi/pon/daiminkan + pass)
                    if len(call_obs) < max_call:
                        obs, mask = st.encode_obs(4, False)
                        mask = np.asarray(mask, dtype=bool)
                        if mask[45] and mask[38:43].any():
                            call_obs.append(np.asarray(obs, dtype=np.float32))
                            call_mask.append(mask)
                if (len(riichi_obs) >= max_riichi and len(call_obs) >= max_call
                        and len(swap_orig_obs) >= max_swap):
                    break
            if (len(riichi_obs) >= max_riichi and len(call_obs) >= max_call
                    and len(swap_orig_obs) >= max_swap):
                break

    print(f"[H2 collect] games={n_games} riichi={len(riichi_obs)} call={len(call_obs)} swap={len(swap_orig_obs)}",
          flush=True)
    return (
        np.asarray(riichi_obs, dtype=np.float32), np.asarray(riichi_mask, dtype=bool),
        np.asarray(call_obs, dtype=np.float32), np.asarray(call_mask, dtype=bool),
        np.asarray(swap_orig_obs, dtype=np.float32), np.asarray(swap_alt_obs, dtype=np.float32),
        np.asarray(swap_mask, dtype=bool), swap_meta,
    )


def eval_engine_batched(eng, obs: np.ndarray, masks: np.ndarray, batch: int = 128):
    n = len(obs)
    actions = np.empty(n, dtype=np.int64)
    q_outs = np.empty((n, 46), dtype=np.float32)
    for start in range(0, n, batch):
        end = min(start + batch, n)
        acts, q, _, _ = eng.react_batch(obs[start:end], masks[start:end], None)
        actions[start:end] = np.asarray(acts, dtype=np.int64)
        q_outs[start:end] = np.asarray(q, dtype=np.float32)
    return actions, q_outs


def logp_to_probs(q_outs: np.ndarray, masks: np.ndarray):
    """Convert PolicyEngine log-probs (with -inf on illegal) to exact probabilities."""
    shifted = np.where(masks, q_outs, -1e9)
    m = shifted.max(axis=1, keepdims=True)
    ex = np.where(masks, np.exp(shifted - m), 0.0)
    return ex / ex.sum(axis=1, keepdims=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--games-dir", type=Path, required=True, help="Directory with mjai jsonl/jsonl.gz logs")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--max-games", type=int, default=800)
    p.add_argument("--max-riichi", type=int, default=2000)
    p.add_argument("--max-call", type=int, default=3000)
    p.add_argument("--max-swap", type=int, default=3000)
    p.add_argument("--seed", type=int, default=20261206)
    args = p.parse_args()

    t0 = time.monotonic()
    r_obs, r_msk, c_obs, c_msk, s_o, s_a, s_m, s_meta = collect_states(
        args.games_dir, args.max_games, args.max_riichi, args.max_call, args.max_swap, args.seed
    )
    args.out.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)

    riichi_acts, riichi_probs = {}, {}
    call_acts, call_probs = {}, {}
    swap_res = {}

    is_south = np.array([m["is_south"] for m in s_meta], dtype=bool)
    opp_riichi = np.array([m["opp_riichi"] for m in s_meta], dtype=bool)
    big_gap = np.array([m["opp_gap"] >= 10000 for m in s_meta], dtype=bool)

    for name in NAMES:
        eng = make_engine(SPECS[name], dev, name)
        is_pi0 = (name in PI0_FAMILY)
        # 1. Riichi states
        if len(r_obs):
            acts, q = eval_engine_batched(eng, r_obs, r_msk)
            riichi_acts[name] = (acts == 37)
            if is_pi0:
                riichi_probs[name] = logp_to_probs(q, r_msk)[:, 37]
        # 2. Call states
        if len(c_obs):
            acts, q = eval_engine_batched(eng, c_obs, c_msk)
            call_acts[name] = (acts != 45)
            if is_pi0:
                probs = logp_to_probs(q, c_msk)
                call_probs[name] = 1.0 - probs[:, 45]
        # 3. Causal score-swap states
        if len(s_o):
            a0, q0 = eval_engine_batched(eng, s_o, s_m)
            a1, q1 = eval_engine_batched(eng, s_a, s_m)
            flipped = (a0 != a1)
            entry = dict(
                family="pi0" if is_pi0 else "mortal",
                n=int(len(s_o)),
                flip_all=float(flipped.mean()),
                flip_south=float(flipped[is_south].mean()) if is_south.any() else None,
                flip_threat=float(flipped[opp_riichi].mean()) if opp_riichi.any() else None,
                flip_big_gap_10k=float(flipped[big_gap].mean()) if big_gap.any() else None,
            )
            if is_pi0:
                p0 = logp_to_probs(q0, s_m)
                p1 = logp_to_probs(q1, s_m)
                tv = 0.5 * np.abs(p0 - p1).sum(axis=1)
                entry["tv_mean"] = float(tv.mean())
                entry["tv_south"] = float(tv[is_south].mean()) if is_south.any() else None
                entry["tv_threat"] = float(tv[opp_riichi].mean()) if opp_riichi.any() else None
                entry["tv_big_gap_10k"] = float(tv[big_gap].mean()) if big_gap.any() else None
            swap_res[name] = entry
        del eng
        torch.cuda.empty_cache()
        print(f"[H2] evaluated {name}", flush=True)

    # Summarize strict delta_signal
    def summarize_signal(acts_dict, probs_dict, names_subset):
        mat = np.stack([acts_dict[n] for n in names_subset], axis=0)  # (M, N)
        rates = {n: float(acts_dict[n].mean()) for n in names_subset}
        # Per-state pairwise disagreement rate across policies
        disagree = []
        for i in range(len(names_subset)):
            for j in range(i + 1, len(names_subset)):
                disagree.append(float((mat[i] != mat[j]).mean()))
        # Per-state probability range & pairwise TV among PolicyEngine policies
        pnames = [n for n in names_subset if n in probs_dict]
        p_tv_mean = p_range_mean = None
        if len(pnames) >= 2:
            pmat = np.stack([probs_dict[n] for n in pnames], axis=0)
            p_range_mean = float((pmat.max(axis=0) - pmat.min(axis=0)).mean())
            tvs = [float(np.abs(pmat[i] - pmat[j]).mean())
                   for i in range(len(pnames)) for j in range(i + 1, len(pnames))]
            p_tv_mean = float(np.mean(tvs))
        return dict(
            n_states=int(mat.shape[1]),
            greedy_rates=rates,
            rate_range=float(max(rates.values()) - min(rates.values())),
            pairwise_greedy_disagree_mean=float(np.mean(disagree)),
            pairwise_greedy_disagree_max=float(np.max(disagree)),
            pi0_family_prob_range_mean=p_range_mean,
            pi0_family_prob_tv_mean=p_tv_mean,
        )

    sym_strong = [n for n in NAMES if n not in ("saint3", "Clone_Furo", "Clone_Menzen")]
    summary = dict(
        elapsed_sec=round(time.monotonic() - t0, 1),
        games_dir=str(args.games_dir),
        delta_signal=dict(
            riichi_all10=summarize_signal(riichi_acts, riichi_probs, NAMES),
            riichi_sym7=summarize_signal(riichi_acts, riichi_probs, sym_strong),
            call_all10=summarize_signal(call_acts, call_probs, NAMES),
            call_sym7=summarize_signal(call_acts, call_probs, sym_strong),
        ),
        alpha_target_score_swap=swap_res,
    )
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Write clean markdown README
    lines = [
        "# H2 严格通道量实测（$\\delta_{\\text{信号}}$ 与交换对手分数后的定向率 $\\alpha_{\\text{定向}}$）",
        "",
        f"基于 `{args.games_dir}` 中真实对局状态（耗时 {summary['elapsed_sec']}s）。",
        "",
        "## 1. 严格信号通道 $\\delta_{\\text{信号}}$（相同手牌与牌桌下跨策略分歧）",
        "",
        "| 决策类型 | 策略组 | 样本数 | 策略触发率极差 | 两两贪心分歧均值 | 两两分歧最大 | $\\pi_0$ 家族条件概率极差均值 | $\\pi_0$ 家族两两 TV 均值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in (("合法立直", "riichi_all10"), ("合法立直（对称强7）", "riichi_sym7"),
                       ("合法副露", "call_all10"), ("合法副露（对称强7）", "call_sym7")):
        d = summary["delta_signal"][key]
        lines.append(
            f"| {label} | `{key}` | {d['n_states']} | {d['rate_range']:.4f} | "
            f"{d['pairwise_greedy_disagree_mean']:.4f} | {d['pairwise_greedy_disagree_max']:.4f} | "
            f"{d['pi0_family_prob_range_mean']:.4f} | {d['pi0_family_prob_tv_mean']:.4f} |"
        )
    lines += [
        "",
        "## 2. 严格定向频率 $\\alpha_{\\text{定向}}$（固定自己分数、手牌与牌河，仅互换最高/最低对手分数）",
        "",
        "| 策略 | 家族 | 样本数 | 全部翻转率 | 南场翻转率 | 他家立直下翻转率 | 分差≥1万翻转率 | 策略分布 TV 均值 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in NAMES:
        d = swap_res[n]
        tv_s = f"{d['tv_mean']:.4f}" if "tv_mean" in d else "—"
        lines.append(
            f"| `{n}` | {d['family']} | {d['n']} | **{d['flip_all']:.4f}** | "
            f"{d['flip_south']:.4f} | {d['flip_threat']:.4f} | {d['flip_big_gap_10k']:.4f} | {tv_s} |"
        )
    (args.out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[H2] wrote {args.out / 'summary.json'} and README.md", flush=True)


if __name__ == "__main__":
    main()
