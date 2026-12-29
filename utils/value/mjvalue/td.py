"""v2 全局场况模型 V_g：TD(λ) 目标、损失与评估。

V_g 看自己的 v4 观测 + 三家对手的手牌（特权观测，不含牌山）+ 本局事件 + 本局开始时的局况，
输出“按人类这样继续打下去，这个半庄四家最终名次排列”的分布（24 类，相对座位）。它是 GRP 在局内的细化：

- 起点：logits = 本局开始时冻结 GRP 的对数概率 + 修正量（修正量零初始化）；
- 局边界：一局结束时的价值就是 GRP 对下一局开始的估计（最后一局为真实名次），即 `end_target`；
- 局内：TD(λ)。同一座位、同一局的决策点按顺序构成一条轨迹 s_0..s_{T-1}，

      y_{T-1} = end_target
      y_t     = (1 − λ) · P̄(s_{t+1}) + λ · y_{t+1}

  P̄ 是目标网络（在线网络的指数滑动平均，或 λ 的在线网络不求导）给出的排列分布。λ = 1 退化为直接拟合局终标签
  （蒙特卡洛），λ 越小越依赖下一步的估计、方差越小。排列分布的凸组合仍是排列分布，所以 y 可直接作软标签。

损失（每个样本等权）：CE(y, V) + w_u·(U(V) − U(y))² + w_q·[CE(y, Q(s,a)) + w_u·(U(Q) − U(y))²] + w_o·CE(本局结果)。
Q(s,a) 的单步目标与 V 相同（都是下一个决策点的价值），区别只在 Q 看得到动作 a，所以 Q − V 就是动作的优势。

评估指标（越低越好的 KL 都是“交叉熵 − 标签熵”）：
- end_kl_v / end_kl_grp     对局终标签的 KL：V_g 与“只看本局开始”的 GRP。V_g 必须明显更低，且越到后巡越低
- final_nll_v / final_nll_grp   对半庄最终排列的 NLL（与 v1 可比的口径）
- u_mse_v / u_mse_grp       期望效用对 U(局终标签) 的平方误差
- drift_step / drift_end    鞅检验：轨迹内相邻决策点 U(V) 的平均变化、最后一个决策点到局终标签的平均变化，都应 ≈ 0
- adv_dealin / adv_safe     A = U(Q) − U(V) 在放铳弃牌 / 安全弃牌上的均值
"""

from __future__ import annotations

import torch
import torch.distributed as dist
import torch.nn.functional as F

TURN_GROUPS = [("turn0-5", 0, 5), ("turn6-11", 6, 11), ("turn12+", 12, 99)]
ROUND_GROUPS = [("east", 0, 3), ("south1-3", 4, 6), ("south4_all_last", 7, 7), ("west_plus", 8, 15)]
DEFAULT_TD_WEIGHTS = {"utility": 1.0, "q": 1.0, "outcome": 0.1}


def forward_td(model, b: dict, autocast_dtype):
    kwargs = {"oracle": b.get("oracle"), "glob": b.get("glob"), "grp_start": b.get("grp_start")}
    w = b.get("w_table") if b.get("w_table") is not None else b.get("w")
    if w is not None:
        kwargs["w"] = w
    with torch.autocast(b["obs"].device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
        return model(b["obs"], b["action"], b["kan_select"], b.get("tokens"), b.get("n_tokens"), **kwargs)


@torch.no_grad()
def lambda_targets(p_boot: torch.Tensor, end_target: torch.Tensor, step: torch.Tensor, traj_len: torch.Tensor,
                   lam: float) -> torch.Tensor:
    """批内 λ-回报。要求同一轨迹的样本连续且按 step 递增（Rust 轨迹模式保证），所以 s_{t+1} 就是下一行。"""
    y = end_target.float().clone()
    not_last = step < traj_len - 1
    for t in range(int(traj_len.max()) - 2, -1, -1):
        idx = torch.nonzero((step == t) & not_last).squeeze(1)
        if idx.numel():
            y[idx] = (1.0 - lam) * p_boot[idx + 1].float() + lam * y[idx + 1]
    return y


def check_layout(b: dict):
    """训练开始时检查一次批内轨迹布局（违反时 λ-回报会错位）。"""
    step, length, traj = b["step"], b["traj_len"], b["traj"]
    nxt = step < length - 1
    idx = torch.nonzero(nxt).squeeze(1)
    if not bool(((step[idx + 1] == step[idx] + 1) & (traj[idx + 1] == traj[idx])).all()):
        raise RuntimeError("批内轨迹不连续：Rust 轨迹模式的批次布局与 lambda_targets 的假设不一致")


def td_loss(out: dict, b: dict, y: torch.Tensor, perm_utility_self: torch.Tensor, w: dict,
            v_score_target: torch.Tensor | None = None, score_weight: float = 0.0,
            q_score_target: torch.Tensor | None = None):
    """返回 (loss, 统计)；统计为批内求和：[V 交叉熵, V KL, Q 交叉熵, V 效用 MSE, 结果 NLL, 样本数]。"""
    v_lp = F.log_softmax(out["v_logits"].float(), -1)
    q_lp = F.log_softmax(out["q_logits"].float(), -1)
    u_y = y @ perm_utility_self
    v_ce = -(y * v_lp).sum(-1)
    q_ce = -(y * q_lp).sum(-1)
    v_mse = (v_lp.exp() @ perm_utility_self - u_y).pow(2)
    q_mse = (q_lp.exp() @ perm_utility_self - u_y).pow(2)
    outcome = F.cross_entropy(out["v_outcome"].float(), b["outcome"], reduction="none")
    per_sample = v_ce + w["utility"] * v_mse + w["q"] * (q_ce + w["utility"] * q_mse) + w["outcome"] * outcome
    if score_weight > 0.0 and v_score_target is not None and "v_score" in out:
        v_score_mse = (out["v_score"].float() - v_score_target.float()).pow(2)
        score_term = v_score_mse
        if "q_score" in out:
            q_tgt = v_score_target if q_score_target is None else q_score_target
            score_term = score_term + w["q"] * (out["q_score"].float() - q_tgt.float()).pow(2)
        per_sample = per_sample + score_weight * score_term
    n = y.shape[0]
    loss = per_sample.sum() / n
    entropy = -(y * y.clamp_min(1e-12).log()).sum(-1)
    stats = torch.stack([v_ce.sum(), (v_ce - entropy).sum(), q_ce.sum(), v_mse.sum(), outcome.sum(),
                         torch.tensor(float(n), device=y.device)])
    return loss, stats.detach()


TRAIN_STAT_NAMES = ("v_ce", "v_kl", "q_ce", "v_utility_mse", "outcome_nll")


def summarize_train(stats: torch.Tensor) -> dict:
    s = stats.tolist()
    n = max(s[-1], 1.0)
    out = {name: s[i] / n for i, name in enumerate(TRAIN_STAT_NAMES)}
    out["samples"] = int(s[-1])
    return out


SCALARS = ["n", "end_ce_v", "end_ce_q", "end_ce_grp", "end_h", "final_nll_v", "final_nll_grp", "u_mse_v", "u_mse_grp",
           "drift_step_sum", "drift_step_sq", "drift_step_n", "drift_end_sum", "drift_end_sq", "drift_end_n",
           "a_di1_sum", "a_di1_n", "a_di0_sum", "a_di0_n", "a_sq"]


class TDMetrics:
    def __init__(self, device):
        self.device = device
        self.s = torch.zeros(len(SCALARS), dtype=torch.float64, device=device)
        # 分层：[V 的局终 KL 和, GRP 的局终 KL 和, 样本数]
        self.turn = torch.zeros(3, len(TURN_GROUPS), dtype=torch.float64, device=device)
        self.round = torch.zeros(3, len(ROUND_GROUPS), dtype=torch.float64, device=device)

    def _add(self, name, value):
        self.s[SCALARS.index(name)] += value

    @torch.no_grad()
    def update(self, out: dict, b: dict, perm_utility_self: torch.Tensor):
        lp_v = F.log_softmax(out["v_logits"].float(), -1)
        lp_q = F.log_softmax(out["q_logits"].float(), -1)
        lp_g = F.log_softmax(b["grp_start"].float(), -1)
        z = b["end_target"].float()
        h = -(z * z.clamp_min(1e-12).log()).sum(-1)
        ce_v, ce_q, ce_g = -(z * lp_v).sum(-1), -(z * lp_q).sum(-1), -(z * lp_g).sum(-1)
        perm = b["perm"]
        u_z = z @ perm_utility_self
        u_v, u_q, u_g = lp_v.exp() @ perm_utility_self, lp_q.exp() @ perm_utility_self, lp_g.exp() @ perm_utility_self
        self._add("n", z.shape[0])
        self._add("end_ce_v", ce_v.double().sum())
        self._add("end_ce_q", ce_q.double().sum())
        self._add("end_ce_grp", ce_g.double().sum())
        self._add("end_h", h.double().sum())
        self._add("final_nll_v", -lp_v.gather(1, perm[:, None]).double().sum())
        self._add("final_nll_grp", -lp_g.gather(1, perm[:, None]).double().sum())
        self._add("u_mse_v", (u_v - u_z).double().pow(2).sum())
        self._add("u_mse_grp", (u_g - u_z).double().pow(2).sum())

        # 鞅检验：同一轨迹相邻决策点的 U(V) 变化；最后一个决策点到局终标签的变化
        step, length = b["step"], b["traj_len"]
        mid = torch.nonzero(step < length - 1).squeeze(1)
        d = (u_v[mid + 1] - u_v[mid]).double()
        self._add("drift_step_sum", d.sum())
        self._add("drift_step_sq", d.pow(2).sum())
        self._add("drift_step_n", d.numel())
        last = step == length - 1
        d = (u_z[last] - u_v[last]).double()
        self._add("drift_end_sum", d.sum())
        self._add("drift_end_sq", d.pow(2).sum())
        self._add("drift_end_n", d.numel())

        adv = (u_q - u_v).double()
        di1, di0 = b["deal_in"] == 1, b["deal_in"] == 0
        self._add("a_di1_sum", adv[di1].sum())
        self._add("a_di1_n", di1.sum())
        self._add("a_di0_sum", adv[di0].sum())
        self._add("a_di0_n", di0.sum())
        self._add("a_sq", adv.pow(2).sum())

        kl_v, kl_g = (ce_v - h).double(), (ce_g - h).double()
        for table, key, groups in ((self.turn, b["at_turn"], TURN_GROUPS), (self.round, b["round_idx"], ROUND_GROUPS)):
            for j, (_, lo, hi) in enumerate(groups):
                m = (key >= lo) & (key <= hi)
                table[0, j] += kl_v[m].sum()
                table[1, j] += kl_g[m].sum()
                table[2, j] += m.sum()

    def all_reduce(self):
        if dist.is_available() and dist.is_initialized():
            for t in (self.s, self.turn, self.round):
                dist.all_reduce(t)

    def result(self) -> dict:
        s = dict(zip(SCALARS, self.s.tolist()))
        n = max(s["n"], 1.0)
        r = {
            "samples": int(s["n"]),
            "end_kl_v": (s["end_ce_v"] - s["end_h"]) / n,
            "end_kl_q": (s["end_ce_q"] - s["end_h"]) / n,
            "end_kl_grp": (s["end_ce_grp"] - s["end_h"]) / n,
            "final_nll_v": s["final_nll_v"] / n,
            "final_nll_grp": s["final_nll_grp"] / n,
            "u_mse_v": s["u_mse_v"] / n,
            "u_mse_grp": s["u_mse_grp"] / n,
            "drift_step": s["drift_step_sum"] / max(s["drift_step_n"], 1.0),
            "drift_step_rms": (s["drift_step_sq"] / max(s["drift_step_n"], 1.0)) ** 0.5,
            "drift_end": s["drift_end_sum"] / max(s["drift_end_n"], 1.0),
            "drift_end_rms": (s["drift_end_sq"] / max(s["drift_end_n"], 1.0)) ** 0.5,
            "adv_dealin": s["a_di1_sum"] / s["a_di1_n"] if s["a_di1_n"] else None,
            "adv_safe": s["a_di0_sum"] / s["a_di0_n"] if s["a_di0_n"] else None,
            "adv_std": (s["a_sq"] / n) ** 0.5,
        }
        for name, table, groups in (("by_turn", self.turn, TURN_GROUPS), ("by_round", self.round, ROUND_GROUPS)):
            t = table.tolist()
            r[name] = {g[0]: {"end_kl_v": t[0][j] / max(t[2][j], 1.0), "end_kl_grp": t[1][j] / max(t[2][j], 1.0),
                              "samples": int(t[2][j])} for j, g in enumerate(groups)}
        return r


@torch.no_grad()
def run_td_eval(model, loader, perm_utility_self, autocast_dtype=None) -> TDMetrics:
    core = model.module if hasattr(model, "module") else model
    was = core.training
    core.eval()
    acc = TDMetrics(loader.device)
    try:
        for b in loader:
            acc.update(forward_td(core, b, autocast_dtype), b, perm_utility_self)
    finally:
        loader.close()
        core.train(was)
    return acc
