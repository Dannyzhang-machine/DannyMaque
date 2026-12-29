"""v2 自身视角模型 V_h / Q_h：以冻结的全局模型 V_g 为目标，并辅助“猜对手手牌”。

V_h 只看玩家自己能看到的信息 h（v4 观测 + 本局事件 + 公开局况 + GRP 先验），不看对手手牌。训练目标：

    V_h(h)    ← V_g(s)          同一决策点、看得到对手手牌的全局估计
    Q_h(h, a) ← Q_g(s, a)       人类实际动作 a 之后的全局估计

用 h 回归 V_g(s)，学到的是 E[V_g(s) | h]。于是下面两项在给定 h 时期望为 0，运气与实力分解才成立：

    信息运气 = U(V_g(s)) − U(V_h(h))                       对手手牌比“我能推断的”好还是坏
    实力     = U(Q_h(h, a)) − U(V_h(h))                    这一手比我在这个局面的平均水平好多少

（U 为期望效用，u = (3, 1, −1, −3)/3。）所以目标是 V_g 的输出，而不是本局或半庄的最终结果。

损失（每个样本等权）：
    CE(P_g, V_h) + w_u·(U(V_h) − U(P_g))² + w_q·[CE(P_gq, Q_h) + w_u·(U(Q_h) − U(P_gq))²]
    + w_b·[对手每种牌张数 CE + 听牌 BCE + 是否听牌 BCE] + w_o·CE(本局结果)
P_g / P_gq 是 V_g / Q_g 的排列分布（软标签）。猜手牌的标签直接取特权观测（Rust 与 V_g 输入同一份），
只用作训练时的辅助信号：迫使主干把“读牌”需要的信息编码出来；推理时不需要特权观测。

评估指标：
- kl_v / kl_q          对 V_g / Q_g 的 KL（越低越好），按巡目分层。模型选择看 kl_v + kl_q
- student / teacher    同一批样本上 V_h 与 V_g 的局终 KL、终局 NLL、优势等（TDMetrics）。期望 GRP > V_h > V_g
- info_mean / info_rms 信息运气的均值（应 ≈ 0）与均方根（信息运气有多大），按巡目分层
- belief_*             对手手牌：张数 CE；逐牌准确率与“全猜 0 张”的基准；对手实际持有的牌猜对张数的比例；
                       听牌 BCE；是否听牌的准确率与基准率（全猜没听牌的准确率 = 1 − 基准率）
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

from .model import N_COUNT, ValueConfig, ValueModel
from .td import TURN_GROUPS, TDMetrics, forward_td

ORACLE_PER_OPP = 17  # 特权观测每家 17 行：张数阈值 4、赤宝 3、向听 one-hot 7、向听标量 1、听牌 1、振听 1
DEFAULT_SV_WEIGHTS = {"utility": 1.0, "q": 1.0, "belief": 0.5, "outcome": 0.1}


def belief_targets(oracle: torch.Tensor) -> dict:
    """特权观测 [B, 51, 34] → 三家对手的每种牌张数 [B,3,34]、听牌 [B,3,34]、是否听牌 [B,3]。"""
    o = oracle.float().view(oracle.shape[0], 3, ORACLE_PER_OPP, 34)
    return {"count": o[:, :, 0:4].sum(2).round().long().clamp(0, N_COUNT - 1),
            "wait": o[:, :, 15], "tenpai": o[:, :, 7, 0]}  # 向听 one-hot 第 0 行 = 0 向听（听牌）


def load_teacher(path, device) -> ValueModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("kind") != "global_vg":
        raise ValueError(f"{path} 不是全局模型 V_g 的 checkpoint（kind={ckpt.get('kind')}）")
    teacher = ValueModel(ValueConfig(**ckpt["config"])).to(device).eval()
    teacher.load_state_dict(ckpt["model"])
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher


@torch.no_grad()
def teacher_targets(teacher, b: dict, autocast_dtype) -> dict:
    out = forward_td(teacher, b, autocast_dtype)
    res = {"v_logits": out["v_logits"].float(), "q_logits": out["q_logits"].float()}
    if "v_score" in out:
        res["v_score"] = out["v_score"].float()
    if "q_score" in out:
        res["q_score"] = out["q_score"].float()
    return res


def forward_sv(model, b: dict, autocast_dtype):
    """自身视角模型：不传特权观测。"""
    kwargs = {"glob": b.get("glob"), "grp_start": b.get("grp_start")}
    w = b.get("w_table") if b.get("w_table") is not None else b.get("w")
    if w is not None:
        kwargs["w"] = w
    with torch.autocast(b["obs"].device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        return model(b["obs"], b["action"], b["kan_select"], b.get("tokens"), b.get("n_tokens"), **kwargs)


def _soft_ce(target_logits, logits):
    p = torch.softmax(target_logits, -1)
    lp = F.log_softmax(logits.float(), -1)
    ce = -(p * lp).sum(-1)
    h = -(p * p.clamp_min(1e-12).log()).sum(-1)
    return ce, ce - h, p, lp


def belief_loss(out: dict, tgt: dict):
    """返回逐样本的 [张数 CE, 听牌 BCE, 是否听牌 BCE]（各自对 3 家 × 34 张取平均）。"""
    count_ce = F.cross_entropy(out["belief_count"].float().reshape(-1, N_COUNT), tgt["count"].reshape(-1),
                               reduction="none").view(tgt["count"].shape).mean((1, 2))
    wait_bce = F.binary_cross_entropy_with_logits(out["belief_wait"].float(), tgt["wait"], reduction="none").mean((1, 2))
    tenpai_bce = F.binary_cross_entropy_with_logits(out["belief_tenpai"].float(), tgt["tenpai"], reduction="none").mean(1)
    return count_ce, wait_bce, tenpai_bce


def sv_loss(out: dict, b: dict, teacher: dict, perm_utility_self: torch.Tensor, w: dict,
            v_score_target: torch.Tensor | None = None, score_weight: float = 0.0,
            q_score_target: torch.Tensor | None = None):
    """返回 (loss, 统计)；统计为批内求和：[V KL, Q KL, V 效用 MSE, 张数 CE, 听牌 BCE, 是否听牌 BCE, 结果 NLL, 样本数]。"""
    v_ce, v_kl, p_v, v_lp = _soft_ce(teacher["v_logits"], out["v_logits"])
    q_ce, q_kl, p_q, q_lp = _soft_ce(teacher["q_logits"], out["q_logits"])
    v_mse = (v_lp.exp() @ perm_utility_self - p_v @ perm_utility_self).pow(2)
    q_mse = (q_lp.exp() @ perm_utility_self - p_q @ perm_utility_self).pow(2)
    outcome = F.cross_entropy(out["v_outcome"].float(), b["outcome"], reduction="none")
    loss = v_ce + w["utility"] * v_mse + w["q"] * (q_ce + w["utility"] * q_mse) + w["outcome"] * outcome
    if score_weight > 0.0 and "v_score" in out:
        v_tgt = v_score_target if v_score_target is not None else teacher.get("v_score")
        if v_tgt is not None:
            loss = loss + score_weight * (out["v_score"].float() - v_tgt.float()).pow(2)
            q_tgt = q_score_target if q_score_target is not None else teacher.get("q_score", v_tgt)
            if "q_score" in out and q_tgt is not None:
                loss = loss + score_weight * w["q"] * (out["q_score"].float() - q_tgt.float()).pow(2)
    zero = torch.zeros_like(v_ce)
    count_ce = wait_bce = tenpai_bce = zero
    if "belief_count" in out:
        count_ce, wait_bce, tenpai_bce = belief_loss(out, belief_targets(b["oracle"]))
        loss = loss + w["belief"] * (count_ce + wait_bce + tenpai_bce)
    n = v_ce.shape[0]
    stats = torch.stack([v_kl.sum(), q_kl.sum(), v_mse.sum(), count_ce.sum(), wait_bce.sum(), tenpai_bce.sum(),
                         outcome.sum(), torch.tensor(float(n), device=v_ce.device)])
    return loss.sum() / n, stats.detach()


SV_TRAIN_STATS = ("v_kl", "q_kl", "v_utility_mse", "belief_count_ce", "belief_wait_bce", "belief_tenpai_bce", "outcome_nll")


def summarize_sv_train(stats: torch.Tensor) -> dict:
    s = stats.tolist()
    n = max(s[-1], 1.0)
    out = {name: s[i] / n for i, name in enumerate(SV_TRAIN_STATS)}
    out["samples"] = int(s[-1])
    return out


SV_SCALARS = ["n", "kl_v", "kl_q", "info_sum", "info_sq", "info_q_sq", "count_ce", "count_correct", "count_zero",
              "count_held_correct", "count_held_n", "wait_bce", "tenpai_bce", "tenpai_correct", "tenpai_pos"]


class SVMetrics:
    """自身视角模型的评估：对 V_g 的拟合、信息运气、猜手牌；另带学生与老师各自的 TDMetrics。"""

    def __init__(self, device):
        self.s = torch.zeros(len(SV_SCALARS), dtype=torch.float64, device=device)
        # 分层：[kl_v 和, info 平方和, 样本数]
        self.turn = torch.zeros(3, len(TURN_GROUPS), dtype=torch.float64, device=device)
        self.student = TDMetrics(device)
        self.teacher = TDMetrics(device)
        self.has_belief = False

    def _add(self, name, value):
        self.s[SV_SCALARS.index(name)] += value

    @torch.no_grad()
    def update(self, out: dict, b: dict, teacher: dict, perm_utility_self: torch.Tensor):
        self.student.update(out, b, perm_utility_self)
        self.teacher.update(teacher, b, perm_utility_self)
        _, v_kl, p_v, v_lp = _soft_ce(teacher["v_logits"], out["v_logits"])
        _, q_kl, p_q, q_lp = _soft_ce(teacher["q_logits"], out["q_logits"])
        u = perm_utility_self
        info = (p_v @ u - v_lp.exp() @ u).double()  # 信息运气 U(V_g) − U(V_h)
        info_q = ((p_q @ u - p_v @ u) - (q_lp.exp() @ u - v_lp.exp() @ u)).double()  # 动作层面的信息运气
        self._add("n", v_kl.shape[0])
        self._add("kl_v", v_kl.double().sum())
        self._add("kl_q", q_kl.double().sum())
        self._add("info_sum", info.sum())
        self._add("info_sq", info.pow(2).sum())
        self._add("info_q_sq", info_q.pow(2).sum())
        for j, (_, lo, hi) in enumerate(TURN_GROUPS):
            m = (b["at_turn"] >= lo) & (b["at_turn"] <= hi)
            self.turn[0, j] += v_kl[m].double().sum()
            self.turn[1, j] += info[m].pow(2).sum()
            self.turn[2, j] += m.sum()
        if "belief_count" in out:
            self.has_belief = True
            tgt = belief_targets(b["oracle"])
            count_ce, wait_bce, tenpai_bce = belief_loss(out, tgt)
            self._add("count_ce", count_ce.double().sum())
            pred = out["belief_count"].argmax(-1)
            self._add("count_correct", (pred == tgt["count"]).double().mean((1, 2)).sum())
            self._add("count_zero", (tgt["count"] == 0).double().mean((1, 2)).sum())  # 基准：全猜 0 张的准确率
            held = tgt["count"] > 0
            self._add("count_held_correct", (pred == tgt["count"])[held].double().sum())
            self._add("count_held_n", held.sum())
            self._add("wait_bce", wait_bce.double().sum())
            self._add("tenpai_bce", tenpai_bce.double().sum())
            self._add("tenpai_correct", ((out["belief_tenpai"] > 0).float() == tgt["tenpai"]).double().mean(1).sum())
            self._add("tenpai_pos", tgt["tenpai"].double().mean(1).sum())

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(self.s)
            dist.all_reduce(self.turn)
        self.student.all_reduce()
        self.teacher.all_reduce()

    def result(self) -> dict:
        s = dict(zip(SV_SCALARS, self.s.tolist()))
        n = max(s["n"], 1.0)
        r = {"samples": int(s["n"]), "kl_v": s["kl_v"] / n, "kl_q": s["kl_q"] / n,
             "info_mean": s["info_sum"] / n, "info_rms": (s["info_sq"] / n) ** 0.5,
             "info_q_rms": (s["info_q_sq"] / n) ** 0.5}
        r["select"] = r["kl_v"] + r["kl_q"]
        t = self.turn.tolist()
        r["by_turn"] = {g[0]: {"kl_v": t[0][j] / max(t[2][j], 1.0), "info_rms": (t[1][j] / max(t[2][j], 1.0)) ** 0.5,
                               "samples": int(t[2][j])} for j, g in enumerate(TURN_GROUPS)}
        if self.has_belief:
            r["belief"] = {"count_ce": s["count_ce"] / n, "count_acc": s["count_correct"] / n,
                           "count_acc_allzero": s["count_zero"] / n,
                           "count_acc_held": s["count_held_correct"] / max(s["count_held_n"], 1.0),
                           "wait_bce": s["wait_bce"] / n, "tenpai_bce": s["tenpai_bce"] / n,
                           "tenpai_acc": s["tenpai_correct"] / n, "tenpai_rate": s["tenpai_pos"] / n}
        r["student"] = self.student.result()
        r["teacher"] = self.teacher.result()
        return r


@torch.no_grad()
def run_sv_eval(model, teacher, loader, perm_utility_self, autocast_dtype=None) -> SVMetrics:
    core = model.module if hasattr(model, "module") else model
    was = core.training
    core.eval()
    acc = SVMetrics(loader.device)
    try:
        for b in loader:
            acc.update(forward_sv(core, b, autocast_dtype), b, teacher_targets(teacher, b, autocast_dtype), perm_utility_self)
    finally:
        loader.close()
        core.train(was)
    return acc
