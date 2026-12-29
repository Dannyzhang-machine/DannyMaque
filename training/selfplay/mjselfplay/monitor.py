"""每次迭代的监控：critic 与 GRP 的对齐（V 只在训练数据上被钉在 GRP 上，自对弈时不一定），以及学习者的打法。

都在 PPO 之前、用重训前的 critic 计算，所以是样本外的数。

对齐（分别对 V_g、V_h；U 为期望效用）：
- start_gap   一局第一次决策时 U(V) − U(本局开始的 GRP)。局首对不齐只是和动作无关的基线偏移
- end_gap     u_end − U(V(最后一次决策))：局末对不齐会全部算到最后一手头上，是真问题
- step_drift  局内相邻两次决策 U(V) 的平均变化（鞅检验，应 ≈ 0）
- u_mse / u_mse_grp   U(V) 与 U(GRP 开局) 对 u_end 的平方误差：critic 在学习者数据上必须仍然明显好于 GRP

打法（每局一条轨迹，按局统计）：和了率、放铳率、立直率、副露率；第 12 巡时的听牌率（牌效变差最早体现在这里）。
"""

from __future__ import annotations

import torch

from . import import_deps
from .settlement import utility_from_perm_and_score

import_deps()
from mjpolicy.model import A_RIICHI, CALL_ACTIONS  # noqa: E402

OUTCOME_WIN, OUTCOME_DEAL_IN = 0, 1  # mjvalue 的本局结果 7 类：和了 / 放铳 / 被自摸 / 旁观荣和 / 流局得点 / 流局失点 / 流局无变化


def _mean(x: torch.Tensor) -> float:
    return float(x.float().mean()) if x.numel() else float("nan")


@torch.no_grad()
def alignment(b: dict, utility: torch.Tensor) -> dict:
    first = b["step"] == 0
    last = b["step"] == b["traj_len"] - 1
    if "w_self" in b:
        u_grp = utility_from_perm_and_score(b["grp_start"], b.get("score_start"), b["w_self"])
    else:
        u_grp = torch.softmax(b["grp_start"].float(), -1) @ utility
    out = {"u_mse_grp": _mean((b["u_end"] - u_grp)[first].pow(2))}
    for name in ("vg", "vh"):
        key = f"u_{name}"
        if key not in b:
            continue
        v = b[key]
        nxt = torch.cat([v[1:], v[-1:]])
        out[name] = {"start_gap": _mean((v - u_grp)[first]), "start_gap_rms": _mean((v - u_grp)[first].pow(2)) ** 0.5,
                     "end_gap": _mean((b["u_end"] - v)[last]), "end_gap_rms": _mean((b["u_end"] - v)[last].pow(2)) ** 0.5,
                     "step_drift": _mean((nxt - v)[~last]), "u_mse": _mean((b["u_end"] - v)[first].pow(2))}
    return out


@torch.no_grad()
def play_style(b: dict) -> dict:
    traj = b["traj"]
    n = int(traj.max()) + 1
    last = b["step"] == b["traj_len"] - 1
    outcome = torch.full((n,), -1, dtype=torch.long, device=traj.device)
    outcome[traj[last]] = b["outcome"][last]

    def any_per_traj(flag: torch.Tensor) -> torch.Tensor:
        return torch.zeros(n, device=traj.device).index_add_(0, traj, flag.float()) > 0

    act = b["action"]
    riichi = any_per_traj(act == A_RIICHI)
    call = any_per_traj(torch.isin(act, torch.as_tensor(CALL_ACTIONS, device=act.device)))
    # 第 12 巡：每条轨迹在 at_turn ≥ 12 的第一个决策点是否听牌（向听 0）；到不了 12 巡的局不计
    late = b["at_turn"] >= 12
    first_late = late & ~torch.cat([torch.zeros(1, dtype=torch.bool, device=late.device), late[:-1] & (traj[1:] == traj[:-1])])
    tenpai12 = b["shanten"][first_late] <= 0
    return {"rounds": n, "win": _mean(outcome == OUTCOME_WIN), "deal_in": _mean(outcome == OUTCOME_DEAL_IN),
            "riichi": _mean(riichi), "call": _mean(call), "tenpai_turn12": _mean(tenpai12),
            "rounds_turn12": int(first_late.sum())}
