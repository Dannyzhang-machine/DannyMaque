"""Fine-tune executable Human-Style Clones (Clone_Menzen, Clone_Furo) from frozen pi0.

Uses KL-regularized behavioral cloning on Tenhou Houou 2024-2025 style cohorts so the resulting
policies remain strong, playable full-hanchan agents while faithfully exhibiting real human
tight-menzen vs aggressive-furo discard/call habits for Exp 2/3/4 executable interventions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from common import BASE, KAN_SELECT_ROW, ROOT, TILES, iter_tar_games, load_libriichi, read, save
from mjselfplay.engines import load_policy


def _event_to_action(e: dict, mask: np.ndarray, at_kan_select: bool = False) -> int | None:
    t = e["type"]
    if t == "dahai":
        a = TILES.index(e["pai"])
        return a if mask[a] else None
    if t == "reach":
        return 37 if mask[37] else None
    if t == "chi":
        tid = int(BASE[TILES.index(e["pai"])])
        c = sorted(int(BASE[TILES.index(x)]) for x in e["consumed"])
        a = 38 if tid < c[0] else 39 if tid < c[1] else 40
        return a if mask[a] else None
    if t == "pon":
        return 41 if mask[41] else None
    if t in ("daiminkan", "ankan", "kakan"):
        if at_kan_select:
            pai = e.get("pai") or e["consumed"][0]
            a = int(BASE[TILES.index(pai)])
            return a if mask[a] else None
        return 42 if mask[42] else None
    if t == "hora":
        return 43 if mask[43] else None
    if t == "ryukyoku":
        return 44 if mask[44] else None
    return None


def _extract_cohort_samples(tar_paths: list[Path], cohort_names: set[str], max_games: int, max_samples: int):
    """Stream (obs, mask, action) pairs ONLY for decision turns of players in cohort_names."""
    lib = load_libriichi()
    obs_buf, mask_buf, act_buf = [], [], []
    used_games = 0

    for tar_path in tar_paths:
        for _, _, log in iter_tar_games(tar_path):
            if not log or log[0].get("type") != "start_game":
                continue
            names = log[0].get("names", [])
            if len(names) != 4:
                continue
            target_seats = [i for i, nm in enumerate(names) if nm in cohort_names]
            if not target_seats:
                continue

            states = [lib.state.PlayerState(i) for i in range(4)]
            pending_pass: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            ok_game = True
            game_obs, game_mask, game_act = [], [], []

            for e in log:
                t = e["type"]
                if t == "start_kyoku":
                    pending_pass.clear()
                elif t in ("dahai", "reach", "chi", "pon", "daiminkan", "ankan", "kakan", "hora", "ryukyoku"):
                    actor = e.get("actor")
                    # Record PASS (45) for any target seat that had a legal call/ron offer and did NOT act here.
                    if t in ("tsumo", "chi", "pon", "daiminkan", "hora"):
                        for s, (po, pm) in list(pending_pass.items()):
                            if s != actor and pm[45]:
                                game_obs.append(po)
                                game_mask.append(pm)
                                game_act.append(45)
                        pending_pass.clear()

                    if actor in target_seats:
                        st = states[actor]
                        try:
                            o, m = st.encode_obs(4, False)
                            o_arr = np.asarray(o, dtype=np.float16)
                            m_arr = np.asarray(m, dtype=bool)
                            act = _event_to_action(e, m_arr, at_kan_select=False)
                            if act is not None and m_arr.sum() > 1:
                                game_obs.append(o_arr)
                                game_mask.append(m_arr)
                                game_act.append(act)
                        except Exception as exc:
                            raise RuntimeError(f"Cohort encoding failed: {tar_path}, event={e}, seat={actor}") from exc
                        if actor in pending_pass:
                            pending_pass.pop(actor, None)
                elif t == "tsumo":
                    # Any pending pass offers from the previous discard were declined.
                    for s, (po, pm) in list(pending_pass.items()):
                        if pm[45]:
                            game_obs.append(po)
                            game_mask.append(pm)
                            game_act.append(45)
                    pending_pass.clear()

                raw = json.dumps(e)
                try:
                    for s in range(4):
                        cans = states[s].update(raw)
                        if s in target_seats and t in ("dahai", "kakan", "ankan") and e.get("actor") != s and cans.can_pass:
                            o, m = states[s].encode_obs(4, False)
                            m_arr = np.asarray(m, dtype=bool)
                            if m_arr.sum() > 1 and m_arr[45]:
                                pending_pass[s] = (np.asarray(o, dtype=np.float16), m_arr)
                except Exception as exc:
                    raise RuntimeError(f"Cohort replay failed: {tar_path}, event={e}, seat={s}") from exc

            if ok_game and game_obs:
                obs_buf.extend(game_obs)
                mask_buf.extend(game_mask)
                act_buf.extend(game_act)
                used_games += 1
                if (max_games and used_games >= max_games) or (max_samples and len(act_buf) >= max_samples):
                    break
        if (max_games and used_games >= max_games) or (max_samples and len(act_buf) >= max_samples):
            break

    if not act_buf:
        raise ValueError("No samples extracted for cohort")
    n = min(len(act_buf), max_samples) if max_samples else len(act_buf)
    return (
        np.stack(obs_buf[:n], axis=0),
        np.stack(mask_buf[:n], axis=0),
        np.asarray(act_buf[:n], dtype=np.int64),
        used_games,
    )


def train_clone(args):
    profile = read(args.profile)
    cohort_names = set(profile["cohort_players"][args.cohort])
    if not cohort_names:
        raise ValueError(f"Empty cohort {args.cohort!r} in {args.profile}")

    obs, mask, act, n_games = _extract_cohort_samples(
        args.tars, cohort_names, max_games=args.max_games, max_samples=args.max_samples,
    )
    device = torch.device(args.device)
    ref = load_policy(args.base_policy, device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    model = load_policy(args.base_policy, device).train()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    rng = np.random.default_rng(args.seed)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    n = len(act)
    total_steps = args.epochs * max(1, (n + args.batch - 1) // args.batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps))

    logs = []
    for epoch in range(args.epochs):
        perm = rng.permutation(n)
        tot_bc = tot_kl = 0.0
        steps = 0
        for start in range(0, n, args.batch):
            idx = perm[start : start + args.batch]
            o_t = torch.as_tensor(obs[idx], device=device, dtype=torch.float32)
            m_t = torch.as_tensor(mask[idx], device=device, dtype=torch.bool)
            a_t = torch.as_tensor(act[idx], device=device, dtype=torch.long)
            kan = o_t[:, KAN_SELECT_ROW, 0] > 0.5

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                ref_lp = F.log_softmax(ref(o_t, m_t, kan).float(), dim=-1)
                ref_p = ref_lp.exp()

            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(o_t, m_t, kan).float()
                lp = F.log_softmax(logits, dim=-1)
                bc = F.nll_loss(lp, a_t)
                # KL(pi || pi0) masked to legal actions
                p_cur = lp.exp()
                kl = (p_cur * (lp - ref_lp)).masked_fill(~m_t, 0.0).sum(dim=-1).mean()
                loss = bc + args.kl_coef * kl

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            tot_bc += float(bc.item())
            tot_kl += float(kl.item())
            steps += 1
        logs.append(dict(epoch=epoch + 1, bc_nll=tot_bc / steps, kl_to_pi0=tot_kl / steps))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        dict(
            kind="policy_style_clone",
            cohort=args.cohort,
            base_policy=str(args.base_policy),
            config=model.cfg.to_dict(),
            model=model.eval().cpu().state_dict(),
            samples=n,
            games=n_games,
            train_log=logs,
        ),
        args.out,
    )
    save(args.out.with_suffix(".json"), dict(
        cohort=args.cohort, samples=n, games=n_games, kl_coef=args.kl_coef, lr=args.lr, train_log=logs,
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("profile", type=Path)
    p.add_argument("cohort", choices=["menzen", "furo"])
    p.add_argument("out", type=Path)
    p.add_argument("--tars", nargs="+", type=Path, required=True)
    p.add_argument("--base-policy", type=Path, default=ROOT / "models/policy/pi0_bc_20261016.pt")
    p.add_argument("--max-games", type=int, default=1200)
    p.add_argument("--max-samples", type=int, default=120000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--kl-coef", type=float, default=0.20)
    p.add_argument("--device", default="cuda")
    p.add_argument("--seed", type=int, default=2026)
    train_clone(p.parse_args())
