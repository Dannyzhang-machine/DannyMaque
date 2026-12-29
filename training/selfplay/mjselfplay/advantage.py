"""三种优势估计。输入是 labels.attach_model_outputs 附加过的批，一条轨迹 = 学习者在一局里的全部决策点。

U 为期望顺位效用，u = (3, 1, −1, −3)/3；局终 u_end = 下一局开始时 GRP 的 Φ（最后一局为真实名次的效用）。
V 是 critic：`ppo.critic` 选全局模型 V_g（自对弈时看得到四家手牌）或自身视角模型 V_h，记作 U(V(·))。

- gae    主方案。δ_t = U(V(下一次决策)) − U(V(现在))，最后一步 δ = u_end − U(V(最后一次决策))；
         A_t = Σ_k λ^k δ_{t+k}。一局里 δ 之和恒等于 u_end − U(V(开局))：每局的总量来自局末真实结果（经 GRP），
         局内怎么分由 critic 决定；λ 决定局末真实结果往前送多远（λ = 1 等于 mc，λ = 0 完全按 critic 分配）。
- mc     A_t = u_end − U(V(h_t))。本局真实结果减基线，与 Mortal 的信号相同（每手都拿整局结果）。
- skill  A_t = U(Q_h(h_t, a_t)) − U(V_h(h_t))。只看自身视角模型的判断、不含真实结果；
         awbc_gh 的实测（2026-10-18，比 bc 差 0.036 名次）说明它会被策略钻空子，只保留作诊断。
"""

from __future__ import annotations

import torch

KINDS = ("mc", "gae", "skill")
CRITICS = ("vg", "vh")


def compute_advantage(b: dict, kind: str, gae_lambda: float = 0.8, critic: str = "vg") -> torch.Tensor:
    if critic not in CRITICS:
        raise ValueError(f"未知 critic {critic}，可选 {CRITICS}")
    v = b[f"u_{critic}"]
    if kind == "mc":
        return b["u_end"] - v
    if kind == "skill":
        return b["u_qh"] - b["u_vh"]
    if kind == "gae":
        return gae(v, b["u_end"], b["step"], b["traj_len"], gae_lambda)
    raise ValueError(f"未知优势估计 {kind}，可选 {KINDS}")


def gae(v: torch.Tensor, u_end: torch.Tensor, step: torch.Tensor, traj_len: torch.Tensor, lam: float) -> torch.Tensor:
    """要求同一轨迹的样本连续且按 step 递增（Rust 轨迹模式保证），下一状态就是下一行。"""
    last = step == traj_len - 1
    nxt = torch.cat([v[1:], v[-1:]])
    delta = torch.where(last, u_end - v, nxt - v)
    adv = delta.clone()
    for t in range(int(traj_len.max()) - 2, -1, -1):
        idx = torch.nonzero((step == t) & ~last).squeeze(1)
        if idx.numel():
            adv[idx] = delta[idx] + lam * adv[idx + 1]
    return adv


def normalize(adv: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """按批标准化（只用有效样本的统计量）。"""
    a = adv[keep]
    return (adv - a.mean()) / (a.std() + 1e-8)
