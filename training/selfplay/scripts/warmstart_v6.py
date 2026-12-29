"""Create rl_v6 initial checkpoints (PolicyModel with FiLM+belief/dealin and ValueModel with FiLM+score_head).

Usage:
    # Fast structural upgrade only (identity FiLM, zero-init aux/score heads):
    python scripts/warmstart_v6.py \
        --policy-src ../../models/policy/rl_it240_20261124.pt \
        --policy-out ../../models/policy/rl_v6_init.pt \
        --vg-src ../../models/value/vg_v2_20261015.pt \
        --vg-out ../../models/value/vg_v6_init.pt

    # Optional fast distillation pass aligning w_sym -> rl_it240, w_saint3 -> saint3_it200,
    # and warming up the belief head on offline human_replay shards:
    python scripts/warmstart_v6.py \
        --policy-src ../../models/policy/rl_it240_20261124.pt \
        --saint3-src ../../models/policy/saint3_it200_20261124.pt \
        --human-dir runs/human_replay \
        --distill-steps 500 \
        --policy-out ../../models/policy/rl_v6_init.pt \
        --vg-src ../../models/value/vg_v2_20261015.pt \
        --vg-out ../../models/value/vg_v6_init.pt
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

SELFPLAY_ROOT = Path(__file__).resolve().parents[1]
if str(SELFPLAY_ROOT) not in sys.path:
    sys.path.insert(0, str(SELFPLAY_ROOT))

from mjselfplay import import_deps  # noqa: E402
from mjselfplay.engines import load_policy  # noqa: E402
from mjselfplay.human_replay import HumanReplay  # noqa: E402
from mjselfplay.settlement import SAINT3, SYM_RANK  # noqa: E402

import_deps()
from mjpolicy.model import policy_aux_loss, upgrade_policy_state_dict  # noqa: E402
from mjvalue.common import atomic_save  # noqa: E402
from mjvalue.model import upgrade_value_state_dict  # noqa: E402


def _kl_teacher_student(teacher_logits: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    lp_t = F.log_softmax(teacher_logits.float(), dim=-1)
    lp_s = F.log_softmax(student_logits.float(), dim=-1)
    p_t = lp_t.exp()
    legal = mask.float()
    kl = (p_t * (lp_t - lp_s) * legal).sum(dim=-1)
    keep = (mask.sum(dim=-1) > 1).float()
    return (kl * keep).sum() / keep.sum().clamp(min=1.0)


def distill_policy(
    student,
    *,
    sym_teacher,
    saint3_teacher,
    human_dir: Path,
    steps: int,
    batch_size: int,
    lr: float,
    belief_weight: float,
    dealin_weight: float,
    device: torch.device,
    seed: int = 20261220,
) -> dict:
    """Optional fast warm-start distillation:
    - Aligns student(obs, w=SYM_RANK) -> sym_teacher (rl_it240)
    - Aligns student(obs, w=SAINT3) -> saint3_teacher (saint3_it200), if provided
    - Warms up belief_head / dealin_head on offline human_replay shards
    """
    replay = HumanReplay(human_dir, pool_shards=2, seed=seed)
    student = student.to(device).train()
    sym_teacher = sym_teacher.to(device).eval()
    if saint3_teacher is not None:
        saint3_teacher = saint3_teacher.to(device).eval()
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=1e-4)
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None

    w_sym_1 = torch.as_tensor(SYM_RANK, dtype=torch.float32, device=device)[None, :]
    w_s3_1 = torch.as_tensor(SAINT3, dtype=torch.float32, device=device)[None, :]

    last_metrics: dict[str, float] = {}
    t0 = time.time()
    for step in range(1, steps + 1):
        b = replay.batch(batch_size)
        obs = b["obs"].to(device, non_blocking=True)
        mask = b["mask"].to(device, non_blocking=True)
        ks = b["kan_select"].to(device, non_blocking=True)
        oracle = b["oracle"].to(device, non_blocking=True)
        action = b["action"].to(device, non_blocking=True)
        deal_in = b["deal_in"].to(device, non_blocking=True)
        B = obs.shape[0]

        with torch.no_grad(), torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
            lg_sym_t = sym_teacher(obs, mask, ks).float()
            lg_s3_t = saint3_teacher(obs, mask, ks).float() if saint3_teacher is not None else None

        with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
            lg_sym_s, aux = student(obs, mask, ks, w=w_sym_1.expand(B, -1), return_aux=True)
            loss_sym = _kl_teacher_student(lg_sym_t, lg_sym_s, mask)
            loss_s3 = torch.zeros((), device=device)
            if lg_s3_t is not None:
                lg_s3_s = student(obs, mask, ks, w=w_s3_1.expand(B, -1), return_aux=False)
                loss_s3 = _kl_teacher_student(lg_s3_t, lg_s3_s, mask)
        aux_loss, aux_m = policy_aux_loss(
            aux, oracle, action=action, dealin_target=deal_in,
            belief_weight=belief_weight, dealin_weight=dealin_weight,
        )
        loss = loss_sym + loss_s3 + aux_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        last_metrics = {
            "loss": float(loss.detach()),
            "kl_sym": float(loss_sym.detach()),
            "kl_saint3": float(loss_s3.detach()),
            **aux_m,
        }
        if step % max(1, steps // 10) == 0 or step == steps:
            print(f"[warmstart distill {step}/{steps}] loss={last_metrics['loss']:.4f} "
                  f"kl_sym={last_metrics['kl_sym']:.4f} kl_s3={last_metrics['kl_saint3']:.4f} "
                  f"belief_cnt={last_metrics['belief_count_loss']:.4f} dealin={last_metrics['dealin_loss']:.4f}",
                  flush=True)
    student.eval()
    last_metrics["seconds"] = time.time() - t0
    return last_metrics


def build_warmstart(
    *,
    policy_src: Path,
    policy_out: Path,
    vg_src: Path | None = None,
    vg_out: Path | None = None,
    saint3_src: Path | None = None,
    human_dir: Path | None = None,
    settlement_dim: int = 5,
    film_blocks: int = 8,
    belief_head: bool = True,
    dealin_head: bool = True,
    vg_score_head: bool = True,
    vg_settlement_dim: int = 20,
    distill_steps: int = 0,
    distill_batch: int = 256,
    distill_lr: float = 1e-4,
    belief_weight: float = 0.25,
    dealin_weight: float = 0.25,
    device: str = "cuda",
    seed: int = 20261220,
) -> dict:
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    src_pol_ck = torch.load(policy_src, map_location="cpu", weights_only=False)
    pol_model, pol_cfg = upgrade_policy_state_dict(
        src_pol_ck,
        settlement_dim=settlement_dim,
        film_blocks=film_blocks,
        belief_head=belief_head,
        dealin_head=dealin_head,
    )
    summary: dict = {
        "policy_src": str(policy_src),
        "policy_out": str(policy_out),
        "policy_config": pol_cfg.to_dict(),
    }

    if distill_steps > 0:
        if human_dir is None or not Path(human_dir).exists():
            raise FileNotFoundError(f"Distillation requires --human-dir with shard_*.pt (got {human_dir})")
        sym_teacher = load_policy(policy_src, dev)
        s3_teacher = load_policy(saint3_src, dev) if (saint3_src is not None and Path(saint3_src).exists()) else None
        summary["distill"] = distill_policy(
            pol_model,
            sym_teacher=sym_teacher,
            saint3_teacher=s3_teacher,
            human_dir=Path(human_dir),
            steps=distill_steps,
            batch_size=distill_batch,
            lr=distill_lr,
            belief_weight=belief_weight,
            dealin_weight=dealin_weight,
            device=dev,
            seed=seed,
        )

    pol_model = pol_model.cpu().eval()
    policy_out.parent.mkdir(parents=True, exist_ok=True)
    atomic_save(
        {
            "model": pol_model.state_dict(),
            "config": pol_cfg.to_dict(),
            "kind": "policy_rl",
            "iteration": 0,
            "warmstart_from": str(policy_src),
            **({"distill": summary["distill"]} if "distill" in summary else {}),
        },
        policy_out,
    )

    if vg_src is not None and vg_out is not None:
        src_vg_ck = torch.load(vg_src, map_location="cpu", weights_only=False)
        vg_model, vg_cfg = upgrade_value_state_dict(
            src_vg_ck,
            score_head=vg_score_head,
            settlement_dim=vg_settlement_dim,
        )
        vg_out.parent.mkdir(parents=True, exist_ok=True)
        atomic_save(
            {
                "model": vg_model.cpu().eval().state_dict(),
                "config": vg_cfg.to_dict(),
                "kind": src_vg_ck.get("kind", "global_vg"),
                "labels": src_vg_ck.get("labels"),
                "data_schema_version": src_vg_ck.get("data_schema_version"),
                "warmstart_from": str(vg_src),
            },
            vg_out,
        )
        summary["vg_src"] = str(vg_src)
        summary["vg_out"] = str(vg_out)
        summary["vg_config"] = vg_cfg.to_dict()

    return summary


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy-src", type=Path, default=SELFPLAY_ROOT / "../../models/policy/rl_it240_20261124.pt")
    ap.add_argument("--policy-out", type=Path, default=SELFPLAY_ROOT / "../../models/policy/rl_v6_init.pt")
    ap.add_argument("--vg-src", type=Path, default=SELFPLAY_ROOT / "../../models/value/vg_v2_20261015.pt")
    ap.add_argument("--vg-out", type=Path, default=SELFPLAY_ROOT / "../../models/value/vg_v6_init.pt")
    ap.add_argument("--saint3-src", type=Path, default=SELFPLAY_ROOT / "../../models/policy/saint3_it200_20261124.pt")
    ap.add_argument("--human-dir", type=Path, default=None)
    ap.add_argument("--settlement-dim", type=int, default=5)
    ap.add_argument("--film-blocks", type=int, default=8)
    ap.add_argument("--no-belief-head", action="store_true")
    ap.add_argument("--no-dealin-head", action="store_true")
    ap.add_argument("--vg-settlement-dim", type=int, default=20)
    ap.add_argument("--no-vg-score-head", action="store_true")
    ap.add_argument("--skip-vg", action="store_true")
    ap.add_argument("--distill-steps", type=int, default=0)
    ap.add_argument("--distill-batch", type=int, default=256)
    ap.add_argument("--distill-lr", type=float, default=1e-4)
    ap.add_argument("--belief-weight", type=float, default=0.25)
    ap.add_argument("--dealin-weight", type=float, default=0.25)
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--seed", type=int, default=20261220)
    args = ap.parse_args(argv)

    res = build_warmstart(
        policy_src=args.policy_src.resolve(),
        policy_out=args.policy_out.resolve(),
        vg_src=None if args.skip_vg else args.vg_src.resolve(),
        vg_out=None if args.skip_vg else args.vg_out.resolve(),
        saint3_src=args.saint3_src.resolve() if args.saint3_src is not None else None,
        human_dir=args.human_dir.resolve() if args.human_dir is not None else None,
        settlement_dim=args.settlement_dim,
        film_blocks=args.film_blocks,
        belief_head=not args.no_belief_head,
        dealin_head=not args.no_dealin_head,
        vg_score_head=not args.no_vg_score_head,
        vg_settlement_dim=args.vg_settlement_dim,
        distill_steps=args.distill_steps,
        distill_batch=args.distill_batch,
        distill_lr=args.distill_lr,
        belief_weight=args.belief_weight,
        dealin_weight=args.dealin_weight,
        device=args.device,
        seed=args.seed,
    )
    print(f"Warm-start complete -> policy={res['policy_out']}" +
          (f", vg={res['vg_out']}" if "vg_out" in res else ""), flush=True)


if __name__ == "__main__":
    main()
