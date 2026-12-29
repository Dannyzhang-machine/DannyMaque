"""PPO 截断目标 + KL(π‖π₀) + 熵，可选分叉推演项（rl_v3，见 branch）。

- 比率 r = π_θ(a|h) / π_old(a|h)，两者都用对局时的采样温度 T（行为策略就是 softmax(logits / T)）；
- KL(π‖π₀) 与熵用 T = 1 的策略本身计算，把策略拉在人类打法附近、防止退化成怪招；
- 只有一个合法动作的决策点不计（梯度为零）。
- pg_keep（可选）：哪些决策点计 PPO 的策略梯度；推演过的局面改用推演项，不确定但没推演到的局面默认只计 KL。
  pg_w（可选，浮点，优先于 pg_keep）：每个决策点 PPO 项的权重。rl_v4 在推演过的局面上 PPO 项与推演项各占一半
  （两者估计同一个梯度，取平均方差更小），其余局面为 1。
- 推演项（b 里有 roll_mask 时）：推演过的局面上对全部候选 c 求 Σ_c π_old(c)·min(r_c·Â_c, clip(r_c)·Â_c)，
  r_c = π_θ(c) / π_old(c)（T=1）。在 θ = old 处梯度等于 ∇ Σ_c π(c)·Â_c；截断与 PPO 项相同，一批数据推不远。

denom：除数（计入的决策点数）。一个小批拆到两张卡上算时，两半都除以整个小批的点数，
两半的损失、梯度和统计量直接相加就等于整批的结果。统计量返回张量，不在每一步同步 GPU。
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def ppo_loss(logits: torch.Tensor, b: dict, adv: torch.Tensor, *, temperature: float, clip: float, kl_coef: float,
             ent_coef: float, denom: torch.Tensor | None = None, branch_weight: float = 1.0,
             aux: dict | None = None, aux_belief_coef: float = 0.0, aux_dealin_coef: float = 0.0):
    mask, action = b["mask"], b["action"]
    keep = (mask.sum(-1) > 1).float()
    n = keep.sum().clamp(min=1.0) if denom is None else denom
    if "pg_w" in b:
        pg = keep * b["pg_w"].float()
    else:
        pg = keep * b["pg_keep"].float() if "pg_keep" in b else keep
    t = max(temperature, 1e-6)
    lp_t = F.log_softmax(logits / t, -1).gather(1, action[:, None]).squeeze(1)
    ratio = torch.exp(lp_t - b["logp_old"])
    surr = torch.minimum(ratio * adv, ratio.clamp(1 - clip, 1 + clip) * adv)
    lp = F.log_softmax(logits, -1)
    p = lp.exp()
    legal = mask.float()
    if "logits_ref" in b and kl_coef != 0.0:
        lp_ref = F.log_softmax(b["logits_ref"], -1)
        kl_ref = (p * (lp - lp_ref) * legal).sum(-1)
    elif "logits_ref" in b:
        lp_ref = F.log_softmax(b["logits_ref"], -1)
        kl_ref = (p * (lp - lp_ref) * legal).sum(-1)
    else:
        kl_ref = torch.zeros_like(lp_t)
    entropy = -(p * lp * legal).sum(-1)
    obj = surr * pg
    branch = torch.zeros_like(obj)
    if "roll_mask" in b:
        rm = b["roll_mask"].float() * keep
        rr = torch.exp(lp.gather(1, b["roll_cand"]) - b["roll_logp_old"])
        ra = b["roll_adv"]
        rs = torch.minimum(rr * ra, rr.clamp(1 - clip, 1 + clip) * ra)
        branch = (b["roll_w"] * rs).sum(-1) * rm
        obj = obj + branch_weight * branch
    loss = ((-obj + kl_coef * kl_ref - ent_coef * entropy) * keep).sum() / n

    aux_stats: dict[str, torch.Tensor] = {}
    if aux is not None and (aux_belief_coef > 0.0 or aux_dealin_coef > 0.0) and "oracle" in b:
        from . import import_deps  # noqa: PLC0415

        import_deps()
        from mjpolicy.model import policy_aux_loss  # noqa: PLC0415

        frac = keep.sum() / n
        dealin_t = b.get("dealin_target", b.get("deal_in")) if aux_dealin_coef > 0.0 else None
        aux_total, aux_m = policy_aux_loss(aux, b["oracle"], action=action, dealin_target=dealin_t,
                                           belief_weight=aux_belief_coef, dealin_weight=aux_dealin_coef)
        loss = loss + aux_total * frac
        for ak, av in aux_m.items():
            tval = av if torch.is_tensor(av) else torch.tensor(float(av), device=logits.device)
            aux_stats[f"aux_{ak}"] = tval.detach() * frac

    with torch.no_grad():
        stats = {
            "policy_loss": (-surr * pg).sum() / n,
            "kl_ref": (kl_ref * keep).sum() / n,
            "entropy": (entropy * keep).sum() / n,
            "approx_kl_old": ((b["logp_old"] - lp_t) * keep).sum() / n,
            "clip_frac": (((ratio - 1).abs() > clip).float() * pg).sum() / n,
            **aux_stats,
        }
        if "roll_mask" in b:
            stats["branch_obj"] = branch.sum() / n
    return loss, stats


def split_pg_gradients(model, b: dict, adv: torch.Tensor, rows: torch.Tensor, *, temperature: float, minibatch: int,
                       take, autocast=None, generator: torch.Generator | None = None) -> dict:
    """推演过的局面上，GAE 项与推演项各自的策略梯度：两种信号谁的噪声小、方向是否一致（rl_v5b 的分项诊断）。

    在当前参数（θ = θ_old，截断不起作用）处，两项的梯度分别是
      GAE：  mean_i ∇log π_T(a_i) · Â_i（采样到的动作、GAE 优势，PPO 项去掉权重）
      推演： mean_i Σ_c π_old(c) ∇log π(c) · Â_c^roll（全部候选，等于 ∇ Σ_c π(c) Â_c^roll）
    两者估计的是同一个梯度（局面上的策略改进方向）。把局面随机分成不相交的两半 A、B，各算一遍：
      g_A · g_B 是 |G|² 的无偏估计（两半的噪声独立）；|g_A|² − g_A·g_B ≈ tr(Σ) / n_half；
      (g_A^gae · g_B^roll + g_B^gae · g_A^roll) / 2 是 G_gae · G_roll 的无偏估计。
    跨迭代把这些点积分别相加，再算 B_simple = tr(Σ) / |G|² 与扣噪声的余弦 G_gae·G_roll / (|G_gae| |G_roll|)。
    take(b, idx, device) 取一批数据；adv 是标准化后的 GAE 优势（与 PPO 项同一尺度，推演优势也按这个尺度）。
    → {"n_half", "gae_ab", "gae_sq", "roll_ab", "roll_sq", "cross", "same_half_cross"}；局面少于 64 个时返回空。
    """
    if len(rows) < 64:
        return {}
    params = [p for p in model.parameters() if p.requires_grad]
    device = params[0].device
    perm = rows[torch.randperm(len(rows), generator=generator).to(rows.device)]
    h = len(perm) // 2
    halves = (perm[:h], perm[h:2 * h])
    t = max(temperature, 1e-6)
    grads = []
    for half in halves:
        acc = {"gae": [torch.zeros_like(p, dtype=torch.float32) for p in params],
               "roll": [torch.zeros_like(p, dtype=torch.float32) for p in params]}
        for s in range(0, h, minibatch):
            idx = half[s:s + minibatch]
            c = take(b, idx.cpu(), device)
            with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
                if int(getattr(getattr(model, "cfg", None), "settlement_dim", 0)) > 0 and "w_self" in c:
                    logits = model(c["obs"], c["mask"], c["kan_select"], w=c["w_self"]).float()
                else:
                    logits = model(c["obs"], c["mask"], c["kan_select"]).float()
            lp_t = F.log_softmax(logits / t, -1).gather(1, c["action"][:, None]).squeeze(1)
            gae = (lp_t * adv[idx.to(adv.device)].to(device)).sum() / h
            lp = F.log_softmax(logits, -1)
            roll = (c["roll_w"] * lp.gather(1, c["roll_cand"]) * c["roll_adv"]).sum() / h
            for name, obj in (("gae", gae), ("roll", roll)):
                gs = torch.autograd.grad(obj, params, retain_graph=name == "gae", allow_unused=True)
                for a, g in zip(acc[name], gs):
                    if g is not None:
                        a.add_(g.float())
        grads.append({k: torch.cat([x.flatten() for x in v]) for k, v in acc.items()})
    (A, B) = grads

    def dot(x, y):
        return float(torch.dot(x.double(), y.double()))

    return {"n_half": h,
            "gae_ab": dot(A["gae"], B["gae"]), "gae_sq": (dot(A["gae"], A["gae"]) + dot(B["gae"], B["gae"])) / 2,
            "roll_ab": dot(A["roll"], B["roll"]), "roll_sq": (dot(A["roll"], A["roll"]) + dot(B["roll"], B["roll"])) / 2,
            "cross": (dot(A["gae"], B["roll"]) + dot(B["gae"], A["roll"])) / 2,
            "same_half_cross": (dot(A["gae"], A["roll"]) + dot(B["gae"], B["roll"])) / 2}


def summarize_split(recs: list[dict]) -> dict:
    """多次迭代的 split_pg_gradients 结果 → 两项各自的 |G|²、每个样本的 tr(Σ)、B_simple，以及扣噪声的余弦。

    各次迭代的 n_half 不同：tr(Σ) 按 (|g|² − g_A·g_B)·n_half 逐次换算后再平均；|G|² 与交叉项直接平均。
    """
    recs = [r for r in recs if r]
    if not recs:
        return {}
    import numpy as np  # noqa: PLC0415

    out = {"iterations": len(recs), "n_half_mean": float(np.mean([r["n_half"] for r in recs]))}
    for k in ("gae", "roll"):
        g2 = float(np.mean([r[f"{k}_ab"] for r in recs]))
        tr = float(np.mean([(r[f"{k}_sq"] - r[f"{k}_ab"]) * r["n_half"] for r in recs]))
        out[k] = {"g2": g2, "trace_sigma": tr, "b_simple": tr / g2 if g2 > 0 else float("inf")}
    cross = float(np.mean([r["cross"] for r in recs]))
    g2g, g2r = out["gae"]["g2"], out["roll"]["g2"]
    out["cross"] = cross
    out["cos"] = cross / (g2g * g2r) ** 0.5 if g2g > 0 and g2r > 0 else float("nan")
    return out
