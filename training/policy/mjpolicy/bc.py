"""π₀ 行为克隆：优势加权、按决策类型分层的指标、用场况模型评价策略。

**三种训练（变体名 bc / awbc_g / awbc_gh；同一份样本流可同时喂给多个模型，样本与顺序完全相同，可直接配对比较）**

- `none`   普通行为克隆：人类动作的交叉熵。
- `skill`  （变体 awbc_gh）优势加权行为克隆（AWR）：每个样本的交叉熵乘以 w = min(exp(A/β), w_max)，按批归一化。
           A = U(Q_h(h, a_人)) − U(V_h(h))，即运气与实力分解里的实力项（自身视角模型 V_h / Q_h 给出）。
           人类的失误（A 明显为负，例如急了的强攻、放铳）权重接近 0；好手权重大于 1。
           这一项已经去掉了摸牌运气和信息运气：一手正确但最后放铳的牌不会被惩罚。
- `skill_g`（变体 awbc_g）同上，但用全局模型 V_g / Q_g（能看到对手手牌）给出 A。
           A_g = A_h + 信息运气；awbc_gh 用的 V_h 是以 V_g 为老师训练的，所以它就是 g、h 分离后的实力项。对比实验：
           E[A_g | h, a] = A_h，所以它无偏但噪声更大；不需要等 V_h 训练完。

β = "auto" 时取 A 的滑动标准差乘以 beta_scale，使权重的尺度与 A 的实际分布匹配。

**用场况模型评价策略**（老师对 46 个动作都算 Q，只在合法动作上）

- policy_adv   E_{a~π}[A(h, a)]：策略按老师的眼光比“这个局面的平均人类”好多少（单步策略改进估计）
- human_adv    人类实际动作的 A 的平均（应 ≈ 0：V 本来就是人类动作的平均）
- blunder      π 选到 A < −blunder_threshold 的动作的概率（“抽风率”）
- greedy_adv / greedy_blunder  π 取最大概率动作时的同样指标（实战一般取最大）

注意：老师的 Q 是用人类的实际动作训练的，人类很少选的动作上 Q 不可靠，所以这些指标只是诊断，
最终强弱以对战为准。
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import import_mjvalue
from .model import A_AGARI, A_PASS, A_RIICHI, CALL_ACTIONS

import_mjvalue()
from mjvalue.model import ACTION_SPACE, ValueConfig, ValueModel  # noqa: E402

WEIGHTINGS = ("none", "skill", "skill_g")
TEACHER_KIND = {"skill": "selfview_vh", "skill_g": "global_vg"}

# 决策类型（按优先级判定）：杠选牌、能和、能立直、能鸣牌（对他家舍牌的响应）、其余为普通弃牌
DECISION_TYPES = ("kan_select", "agari", "riichi", "call", "discard")


def decision_type(mask: torch.Tensor, kan_select: torch.Tensor) -> torch.Tensor:
    t = torch.full(kan_select.shape, DECISION_TYPES.index("discard"), dtype=torch.long, device=mask.device)
    can_call = mask[:, list(CALL_ACTIONS)].any(-1) & mask[:, A_PASS]
    t[can_call] = DECISION_TYPES.index("call")
    t[mask[:, A_RIICHI]] = DECISION_TYPES.index("riichi")
    t[mask[:, A_AGARI]] = DECISION_TYPES.index("agari")
    t[kan_select.bool()] = DECISION_TYPES.index("kan_select")
    return t


def load_teacher(path, device, expect_kind: str) -> ValueModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("kind") != expect_kind:
        raise ValueError(f"{path} 的 kind 是 {ckpt.get('kind')}，这里需要 {expect_kind}")
    m = ValueModel(ValueConfig(**ckpt["config"])).to(device).eval()
    m.load_state_dict(ckpt["model"])
    for p in m.parameters():
        p.requires_grad_(False)
    return m


@torch.no_grad()
def teacher_advantages(teacher: ValueModel, b: dict, autocast_dtype) -> dict:
    """→ {"adv": [B] 人类动作的 A, "adv_all": [B, 46] 每个动作的 A（非法动作为 0）}，A 以期望顺位效用计。"""
    oracle = b.get("oracle") if teacher.cfg.oracle_rows else None
    with torch.autocast(b["obs"].device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        tiles, h = teacher.encode(b["obs"], b.get("tokens"), b.get("n_tokens"), oracle, b.get("glob"))
        v = teacher.v_head(h)
        actions = torch.arange(ACTION_SPACE, device=h.device)[None, :] + ACTION_SPACE * b["kan_select"].long()[:, None]
        q = teacher.q_from(tiles, h, actions)  # [B, 46, 26]
    u = teacher.perm_utility_self
    v_logits, q_logits = v[:, :24].float(), q[..., :24].float()
    if teacher.cfg.grp_prior:
        v_logits = v_logits + b["grp_start"]
        q_logits = q_logits + b["grp_start"][:, None, :]
    u_v = torch.softmax(v_logits, -1) @ u
    u_q = torch.softmax(q_logits, -1) @ u  # [B, 46]
    adv_all = (u_q - u_v[:, None]).masked_fill(~b["mask"], 0.0)
    return {"adv": adv_all.gather(1, b["action"][:, None]).squeeze(1), "adv_all": adv_all}


class AdvantageScale:
    """β = "auto"：A 的标准差的滑动平均（只用有多个合法动作的样本）。存进 checkpoint 以便续训。"""

    def __init__(self, beta, beta_scale: float, momentum: float = 0.99):
        self.fixed = None if beta == "auto" else float(beta)
        self.scale, self.momentum = float(beta_scale), momentum
        self.std: float | None = None

    def update(self, adv: torch.Tensor, keep: torch.Tensor) -> float:
        if self.fixed is not None:
            return self.fixed
        a = adv[keep]
        if a.numel() > 1:
            s = float(a.float().std())
            self.std = s if self.std is None else self.momentum * self.std + (1 - self.momentum) * s
        return max(self.std or 1e-3, 1e-4) * self.scale

    def state_dict(self):
        return {"std": self.std}

    def load_state_dict(self, d):
        self.std = d.get("std")


def bc_weighted_loss(logits, b: dict, *, label_smoothing: float, adv=None, beta: float = 1.0, w_max: float = 20.0):
    """交叉熵（合法动作上的 softmax），可选优势加权。返回 (loss, 统计[nll 和, 权重和, 权重平方和, 有效样本数])。"""
    mask, action = b["mask"], b["action"]
    lp = F.log_softmax(logits, dim=-1)
    nll = -lp.gather(1, action[:, None]).squeeze(1)
    n_legal = mask.sum(-1)
    keep = n_legal > 1
    loss_i = nll
    if label_smoothing > 0:
        uniform = -(lp.masked_fill(~mask, 0.0)).sum(-1) / n_legal
        loss_i = (1 - label_smoothing) * nll + label_smoothing * uniform
    k = keep.float()
    if adv is None:
        w = k
    else:
        w = torch.exp((adv.float() / beta).clamp(max=float(torch.log(torch.tensor(w_max))))) * k
    loss = (loss_i * w).sum() / w.sum().clamp(min=1e-6)
    stats = torch.stack([(nll * k).sum(), w.sum(), w.pow(2).sum(), k.sum()]).detach()
    return loss, stats


SCALARS = ["n", "nll", "correct", "adv_n", "policy_adv", "human_adv", "greedy_adv", "blunder", "greedy_blunder",
           "human_blunder"]


class BCMetrics:
    """按决策类型分层：样本数、NLL、top-1 命中率；有老师时另有策略评价（见模块说明）。"""

    def __init__(self, device, blunder_threshold: float = 0.05):
        self.t = torch.zeros(len(DECISION_TYPES), len(SCALARS), dtype=torch.float64, device=device)
        self.thr = blunder_threshold
        # 人类与 π 的动作分布（只看有选择的局面）：立直、鸣牌、和牌、pass 的比例
        self.rate = torch.zeros(2, 4, dtype=torch.float64, device=device)

    @torch.no_grad()
    def update(self, logits, b: dict, teacher_out: dict | None = None):
        mask, action = b["mask"], b["action"]
        keep = mask.sum(-1) > 1
        if not bool(keep.any()):
            return
        lp = F.log_softmax(logits.float(), -1)
        p = lp.exp()
        nll = -lp.gather(1, action[:, None]).squeeze(1)
        greedy = logits.argmax(-1)
        typ = decision_type(mask, b["kan_select"])
        cols = {"n": torch.ones_like(nll), "nll": nll, "correct": (greedy == action).double()}
        if teacher_out is not None:
            a_all, a = teacher_out["adv_all"].double(), teacher_out["adv"].double()
            bad = (a_all < -self.thr) & mask
            cols |= {"adv_n": torch.ones_like(nll), "policy_adv": (p.double() * a_all).sum(-1), "human_adv": a,
                     "greedy_adv": a_all.gather(1, greedy[:, None]).squeeze(1),
                     "blunder": (p.double() * bad).sum(-1), "greedy_blunder": bad.gather(1, greedy[:, None]).squeeze(1).double(),
                     "human_blunder": (a < -self.thr).double()}
        for name, val in cols.items():
            j = SCALARS.index(name)
            self.t[:, j].index_add_(0, typ[keep], val[keep].double())
        sel = keep & (typ != DECISION_TYPES.index("kan_select"))
        for k, act in enumerate((A_RIICHI, list(CALL_ACTIONS), A_AGARI, A_PASS)):
            hum = (action[sel, None] == torch.as_tensor(act, device=action.device).reshape(1, -1)).any(-1)
            pol = p[sel][:, act].reshape(int(sel.sum()), -1).sum(-1)
            self.rate[0, k] += hum.double().sum()
            self.rate[1, k] += pol.double().sum()

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.t)
            dist.all_reduce(self.rate)

    def result(self) -> dict:
        t = self.t.sum(0).tolist()
        n = max(t[0], 1.0)

        def pack(row):
            r = dict(zip(SCALARS, row))
            m = max(r["n"], 1.0)
            out = {"samples": int(r["n"]), "nll": r["nll"] / m, "acc": r["correct"] / m}
            if r["adv_n"] > 0:
                an = r["adv_n"]
                out |= {k: r[k] / an for k in ("policy_adv", "human_adv", "greedy_adv", "blunder", "greedy_blunder",
                                                "human_blunder")}
            return out

        res = pack(t)
        res["by_type"] = {name: pack(self.t[i].tolist()) for i, name in enumerate(DECISION_TYPES)}
        rate = self.rate.tolist()
        res["action_rate"] = {name: {"human": rate[0][k] / n, "policy": rate[1][k] / n}
                              for k, name in enumerate(("riichi", "call", "agari", "pass"))}
        return res
