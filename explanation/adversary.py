"""Exp 4: Single-seat PPO Exploiter trainer config & paired 3v1 / externality / generalization / security lineups.

Includes reviewer-proof controls:
- `deviation.json`: [p,p,p,p] vs [init,p,p,p] vs [q,p,p,p] (isolates targeted exploitation `q - init`
  from base strength gap `init - p`!)
- `generalization.json`: [p,S42,S42,S42] vs [init,S42,S42,S42] vs [q,S42,S42,S42] (distinguishes
  true opponent-specific exploitation from generic strength gain!)
- `externality.json`: [p,p,bg1,bg2] vs [init,p,bg1,bg2] vs [q,p,bg1,bg2] (4-seat zero-sum spillover)
- `security.json`: pppp, qppp (3v1), ppqq (2v2 adjacent), pqpq (2v2 across), pqqq (1v3), p_mix (1v3 diverse)
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from common import RL, ROOT, read, save


def _parse_spec(spec: str) -> tuple[str, Path]:
    if ":" not in spec:
        p = Path(spec)
        kind = "reader" if p.suffix == ".json" else "policy"
        path = p if p.is_absolute() else (ROOT / p)
        return kind, path.resolve()
    kind, raw = spec.split(":", 1)
    p = Path(raw)
    path = p if p.is_absolute() else (ROOT / p)
    return kind, path.resolve()


def prepare(a):
    p_kind, p_path = _parse_spec(a.target)
    init_kind, init_path = _parse_spec(a.initial)
    bg1_kind, bg1_path = _parse_spec(a.background1)
    bg2_kind, bg2_path = _parse_spec(a.background2)
    bg3_kind, bg3_path = _parse_spec(a.background3) if a.background3 else (bg1_kind, bg1_path)

    for path in (p_path, init_path, bg1_path, bg2_path, bg3_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    out = a.out.resolve()
    cfg = read(RL / "configs/resume4080.json")
    cfg["models"].update(policy_init=str(init_path), reference=str(init_path))
    cfg["league"].update(
        opponents=[dict(name="frozen_target_p", kind=p_kind, path=str(p_path), weight=1.0, temperature=0.0, epsilon=0.0)],
        snapshot_weight=0.0,
        self_weight=0.0,
    )
    cfg["schedule"].update(iterations=a.iters)
    cfg["rollout"].update(seed_base=a.seed, self_play_seats=1, seeds_per_iter=a.seeds_per_iter)
    if a.branch:
        use_proc = (not a.single_gpu) and (p_kind != "reader")
        cfg["branch"].update(
            enabled=True,
            result_only=True,
            process_per_device=use_proc,
            max_positions=a.max_positions,
            k=a.branch_k,
            budget_jobs=a.max_positions * 3 * a.branch_k,
            weighting="1-p",
            stakes_turn=12,
            stakes_shanten=1,
            stakes_boost=8.0,
        )
        cfg["ppo"].update(advantage="gae", kl_coef=a.kl_coef, ent_coef=0.0, lr=a.lr, accum=a.accum)
        cfg["critic"].update(refresh=False)
    else:
        cfg["branch"].update(enabled=False, result_only=False, process_per_device=False)
        cfg["ppo"].update(advantage="gae", kl_coef=a.kl_coef, ent_coef=0.001, lr=a.lr, accum=a.accum)
    if a.single_gpu:
        cfg["rollout"].update(play_devices=["cuda:0"], play_threads=2)
        cfg["ppo"].update(second_device="none")
        cfg["critic"].update(device="cuda:0")
    save(out / "ppo.json", cfg)

    q_spec = f"policy:{out / 'training/last.pt'}" if not a.exploiter else a.exploiter
    specs = dict(
        p=f"{p_kind}:{p_path}",
        init=f"{init_kind}:{init_path}",
        q=q_spec,
        bg1=f"{bg1_kind}:{bg1_path}",
        bg2=f"{bg2_kind}:{bg2_path}",
        bg3=f"{bg3_kind}:{bg3_path}",
    )

    # 1. 3v1 Symmetric Nash Exploitability + initial-policy control
    save(out / "deviation.json", dict(
        engines={k: specs[k] for k in ("p", "init", "q")},
        tables=dict(
            p=["p", "p", "p", "p"],
            init=["init", "p", "p", "p"],
            q=["q", "p", "p", "p"],
        ),
    ))

    # 2. Cross-opponent generalization control on held-out strong opponent bg1 (and bg2)
    save(out / "generalization.json", dict(
        engines={k: specs[k] for k in ("p", "init", "q", "bg1", "bg2")},
        tables=dict(
            p=["p", "bg1", "bg1", "bg1"],
            init=["init", "bg1", "bg1", "bg1"],
            q=["q", "bg1", "bg1", "bg1"],
            p_bg2=["p", "bg2", "bg2", "bg2"],
            init_bg2=["init", "bg2", "bg2", "bg2"],
            q_bg2=["q", "bg2", "bg2", "bg2"],
        ),
    ))

    # 3. 4-Seat Externality test + initial-policy control
    save(out / "externality.json", dict(
        engines={k: specs[k] for k in ("p", "init", "q", "bg1", "bg2")},
        tables=dict(
            p=["p", "p", "bg1", "bg2"],
            init=["init", "p", "bg1", "bg2"],
            q=["q", "p", "bg1", "bg2"],
        ),
    ))

    # 4. Full Exp 5 Security Hierarchy: 3v1, 2v2 adjacent (ppqq), 2v2 across (pqpq), 1v3 worst-case & mixed
    save(out / "security.json", dict(
        engines={k: specs[k] for k in ("p", "q", "bg1", "bg2", "bg3")},
        tables=dict(
            pppp=["p", "p", "p", "p"],
            qppp=["q", "p", "p", "p"],
            ppqq=["p", "p", "q", "q"],
            pqpq=["p", "q", "p", "q"],
            pqqq=["p", "q", "q", "q"],
            p_mix=["p", "bg1", "bg2", "bg3"],
        ),
    ))

    if a.train:
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("train_reader_opponent.py").resolve()),
                "--config", str(out / "ppo.json"),
                "--out-dir", str(out / "training"),
                "--resume",
            ],
            cwd=RL,
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("target", help="Target universal strategy spec, e.g. reader:...json or policy:...pt")
    p.add_argument("initial", help="Initial learner policy spec, e.g. policy:models/policy/rl_v1_20261019.pt")
    p.add_argument("background1", help="Held-out strong opponent 1 spec (e.g. S42)")
    p.add_argument("background2", help="Background opponent 2 spec (e.g. Danny / Mortal582500)")
    p.add_argument("out", type=Path)
    p.add_argument("--background3", default="", help="Optional 3rd opponent spec for p_mix 1v3 table")
    p.add_argument("--exploiter", default="", help="Optional frozen exploiter spec instead of training/last.pt")
    p.add_argument("--iters", type=int, default=60)
    p.add_argument("--lr", type=float, default=5e-6)
    p.add_argument("--kl-coef", type=float, default=0.0)
    p.add_argument("--accum", type=int, default=2)
    p.add_argument("--seeds-per-iter", type=int, default=64)
    p.add_argument("--branch", action="store_true", help="Use KyokuSim to compare moves from the same mid-hand position")
    p.add_argument("--max-positions", type=int, default=3072)
    p.add_argument("--branch-k", type=int, default=8)
    p.add_argument("--single-gpu", action="store_true")
    p.add_argument("--seed", type=int, default=1230000000)
    p.add_argument("--train", action="store_true")
    prepare(p.parse_args())
