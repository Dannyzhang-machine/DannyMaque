"""自对弈牌谱 → 训练批。

1. 每场牌谱用 mjgrp.extract 取局边界、终局点数与名次，冻结 GRP 算每个局边界的排列分布；
2. mjvalue_rs 多场并行编码学习者座位的全部决策点（process_games，轨迹模式，v4 观测 + 特权观测 + 事件 token；不含杠选牌二段决策）；
3. 用 `LabelTable.from_games` 附加与离线训练完全相同的局况向量、GRP 先验与局终标签（`attach_td`）；
4. 冻结模型的输出（不求导，分块计算）：
   - u_vg  全局模型 V_g(s) 的期望效用
   - u_vh / u_qh  自身视角模型 V_h(h)、Q_h(h, a) 的期望效用（a 为学习者实际动作）
   - u_end  局终标签的期望效用（下一局开始时 GRP 的 Φ，最后一局为真实名次的效用）
   - vg_v_logits / vg_q_logits  V_g 的排列 logits：在线重训直接复用，不再重复前向
   - logp_old  更新前的出牌模型在采样温度下对实际动作的对数概率（PPO 的旧策略）
   - logits_ref  π₀ 的 logits（KL 约束）
   - top_a / top_p  更新前的出牌模型（T=1）概率最大的 top_k 个动作与概率（top_k > 0 时；分叉推演选局面用）
   V_g / V_h 放在另一张卡上时，两张卡各算各的（V_g / V_h 在后台线程里），结果与在一张卡上算相同。
"""

from __future__ import annotations

import threading
from contextlib import nullcontext

import numpy as np
import torch

from . import import_deps
from .engines import side_stream
from .settlement import (
    SYM_RANK,
    rotate_table_w,
    score_to_norm,
    utility_from_perm_and_score,
    utility_from_perm_probs_and_score,
)

import_deps()
from mjgrp.extract import extract_text  # noqa: E402
from mjgrp.model import GRPConfig, GRPModel  # noqa: E402
from mjvalue import load_ext  # noqa: E402
from mjvalue.data import LabelTable, _to_torch  # noqa: E402
from mjvalue.selfview import forward_sv  # noqa: E402
from mjvalue.td import forward_td  # noqa: E402


HOST_KEYS = ("obs", "oracle", "tokens")


def load_grp(path, device) -> GRPModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = GRPModel(GRPConfig(**ckpt["config"])).to(device)
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in ckpt["model"].items()})
    return model.eval()


@torch.no_grad()
def grp_log_probs(grp: GRPModel, boundaries: list[np.ndarray], device, *, with_score: bool = False):
    """每场 [局数, 7] → [局数, 24] 校准对数概率（绝对座位排列）。平台按天凤（arena 是天凤规则）。

    with_score=True 时返回 (logp_list, score_list)，其中 score_list[i] 为 [局数, 4] 的预测终局分数（10k-pt 单位）。
    """
    T = max(len(b) for b in boundaries)
    x = torch.zeros(len(boundaries), T, 7, dtype=torch.long, device=device)
    for i, b in enumerate(boundaries):
        x[i, :len(b)] = torch.from_numpy(b.astype(np.int64))
        x[i, len(b):] = x[i, len(b) - 1]  # 填充用最后一行，因果模型不受影响
    plat = torch.zeros(len(boundaries), dtype=torch.long, device=device)
    if with_score:
        try:
            logits, score_pred = grp(x, plat, with_score=True)
        except TypeError:
            logits = grp(x, plat)
            score_pred = (x[..., 3:7].float() - 250.0) / 100.0
        lp = grp.calibrated_log_probs(logits)
        lps = [lp[i, :len(b)].cpu().numpy() for i, b in enumerate(boundaries)]
        scores = [score_pred[i, :len(b)].float().cpu().numpy() for i, b in enumerate(boundaries)]
        return lps, scores
    lp = grp.calibrated_log_probs(grp(x, plat))
    return [lp[i, :len(b)].cpu().numpy() for i, b in enumerate(boundaries)]


def encode_logs(logs, grp: GRPModel, device, threads: int = 0, *, return_texts: bool = False):
    """GameLog 列表 → (附加了标签的批, LabelTable, 统计)（return_texts=True 时另附 texts 供 Brancher 复用）。

    game_ref 是 logs 的下标。threads：编码线程数，0 = 全部核。
    当任一 GameLog 带有 seat_weights（multi-settlement 模式）时，自动附加：
      - w_self [N, 5]：决策者自己的归一化结算向量
      - w_table [N, 20]：[w_self, w_shimo, w_toimen, w_kami]
      - score_start [N]、score_end [N]：本局开始 / 下一局开始（或终局）的 10k-pt 期望分数
      - u_end [N]：按 w_self 计算的 exact 局终效用
      - dealin_target [N]：放铳二值标签（-1 = 非弃牌/加杠，0 = 安全，1 = 紧随荣和 target==seat）
    """
    ext = load_ext()
    texts = [g.text() for g in logs]
    records = [extract_text(t) for t in texts]
    boundaries = [r.boundaries for r in records]
    has_weights = any(getattr(g, "seat_weights", None) is not None for g in logs)
    if has_weights:
        grp_lps, grp_scores = grp_log_probs(grp, boundaries, device, with_score=True)
    else:
        grp_lps = grp_log_probs(grp, boundaries, device)
        grp_scores = None
    final_scores_np = np.array([r.final_scores for r in records], dtype=np.int64)
    labels = LabelTable.from_games(boundaries, np.array([r.rank_by_player for r in records]),
                                   final_scores_np, grp_lps, device)
    # 多场并行编码（释放 GIL，用全部核；结果与逐场 process_game 拼接相同）
    d = dict(ext.process_games(texts, [list(g.learner_seats) for g in logs], with_obs=True, with_oracle=True,
                               threads=threads))
    if not len(d["action"]):
        raise RuntimeError("自对弈牌谱里没有学习者的决策点")
    learner_ranks = [rec.rank_by_player[s] for g, rec in zip(logs, records) for s in g.learner_seats]
    # 观测类的大张量（每个决策点约 74 KB，一次迭代约 6 GB）直接用 Rust 返回的内存（不再复制一份锁页内存：
    # 那样峰值翻倍，而且 CUDA 的锁页内存缓存只增不减），用到时按块拷到 GPU；其余放 GPU
    b = {k: v if k in HOST_KEYS else v.to(device) for k, v in _to_torch(d).items()}
    del d
    b = labels.attach_td(b)
    # 轨迹编号：同一场、同一座位、同一局的决策点连续（Rust 轨迹模式保证），step 归零处开始新轨迹
    b["traj"] = torch.cumsum((b["step"] == 0).long(), 0) - 1
    # deal_in 由 mjvalue_rs 按 MJAI 精确检测紧随 Dahai/Kakan 后的 Hora(actor!=seat, target==seat)
    b["dealin_target"] = b["deal_in"].clone()
    if has_weights:
        sw_list = [
            np.asarray(g.seat_weights, dtype=np.float32) if getattr(g, "seat_weights", None) is not None
            else np.repeat(SYM_RANK[None, :], 4, axis=0)
            for g in logs
        ]
        sw_all = torch.from_numpy(np.stack(sw_list, axis=0)).to(device)  # [G, 4, 5]
        g_idx, k_idx, s_idx = b["game_ref"], b["kyoku"], b["seat"]
        b["w_self"] = sw_all[g_idx, s_idx]  # [N, 5]
        b["w_table"] = rotate_table_w(sw_all[g_idx], s_idx)  # [N, 20]
        score_cat = torch.from_numpy(np.concatenate(grp_scores, axis=0).astype(np.float32)).to(device)  # [total_bnd, 4]
        start_row = labels.offsets[g_idx]
        row = start_row + k_idx
        nxt = torch.clamp(row + 1, max=score_cat.shape[0] - 1)
        last = b["is_last_kyoku"]
        final_norm = score_to_norm(labels.final_scores.float())  # [G, 4]
        score_start = score_cat[row, s_idx]
        score_next = torch.where(last, final_norm[g_idx, s_idx], score_cat[nxt, s_idx])
        b["score_start"] = score_start
        b["score_end"] = score_next
        b["u_end"] = utility_from_perm_probs_and_score(b["end_target"], score_next, b["w_self"])
    stats = {"games": len(logs), "samples": int(b["action"].shape[0]), "avg_rank": float(np.mean(learner_ranks)) + 1.0}
    if return_texts:
        return b, labels, stats, texts
    return b, labels, stats


def _chunks(n: int, size: int):
    for s in range(0, n, size):
        yield slice(s, s + size)


def _take(b: dict, sel, device=None) -> dict:
    """取一部分决策点（切片或下标张量），都拷到 device（默认 action 所在的设备；留在内存里的大张量也拷过去）。"""
    n = b["action"].shape[0]
    device = b["action"].device if device is None else torch.device(device)
    out = {}
    for k, v in b.items():
        if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n:
            v = v[sel.to(v.device) if torch.is_tensor(sel) else sel]
            out[k] = v if v.device == device else v.to(device, non_blocking=True)
    return out


def _autocast(device, dtype):
    return torch.autocast(torch.device(device).type, dtype=dtype, enabled=dtype is not None)


def _forward_policy(model, c: dict, autocast_dtype):
    has_w = int(getattr(model.cfg, "settlement_dim", 0)) > 0 and "w_self" in c
    with _autocast(c["obs"].device, autocast_dtype):
        if has_w:
            return model(c["obs"], c["mask"], c["kan_select"], w=c["w_self"]).float()
        return model(c["obs"], c["mask"], c["kan_select"]).float()


def _forward_value(model, c: dict, autocast_dtype, *, is_global: bool):
    has_w = int(getattr(model.cfg, "settlement_dim", 0)) > 0 and "w_table" in c
    if not has_w:
        return forward_td(model, c, autocast_dtype) if is_global else forward_sv(model, c, autocast_dtype)
    with _autocast(c["obs"].device, autocast_dtype):
        return model(c["obs"], c["action"], c["kan_select"], c.get("tokens"), c.get("n_tokens"),
                     oracle=c.get("oracle") if is_global else None, glob=c.get("glob"),
                     grp_start=c.get("grp_start"), w=c["w_table"])


@torch.no_grad()
def _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k: int = 0) -> dict:
    out: dict[str, list] = {"logp_old": []}
    if reference is not None:
        out["logits_ref"] = []
    if top_k:
        out["top_a"] = []
        out["top_p"] = []
    device = next(policy.parameters()).device
    t = max(temperature, 1e-6)
    for sl in _chunks(b["action"].shape[0], chunk):
        c = _take(b, sl, device)
        lg = _forward_policy(policy, c, autocast_dtype)
        if reference is not None:
            out["logits_ref"].append(_forward_policy(reference, c, autocast_dtype))
        out["logp_old"].append(torch.log_softmax(lg / t, -1).gather(1, c["action"][:, None]).squeeze(1))
        if top_k:
            tp, ta = torch.softmax(lg, -1).topk(min(top_k, lg.shape[1]), dim=-1)
            out["top_p"].append(tp)
            out["top_a"].append(ta)
    return out


@torch.no_grad()
def _value_outputs(b, vg, vh, autocast_dtype, chunk, *, eval_vh: bool = True) -> dict:
    keys = ["u_vg", "vg_v_logits", "vg_q_logits"]
    if bool(getattr(vg.cfg, "score_head", False)):
        keys += ["vg_v_score", "vg_q_score"]
    if eval_vh and vh is not None:
        keys += ["u_vh", "u_qh"]
    out = {k: [] for k in keys}
    device = next(vg.parameters()).device
    src = b["action"].device
    # 跨卡拷贝会等源卡当前 stream 上排着的计算（出牌模型的前向）做完；这个线程在源卡上换一条自己的 stream，
    # 批里的张量在打分前已经算好（主线程同步过），不需要等
    side = (torch.cuda.stream(side_stream(src)) if src.type == "cuda" and src != device else nullcontext())
    with side:
        return _value_chunks(b, vg, vh, autocast_dtype, chunk, device, out, eval_vh=eval_vh)


def _value_chunks(b, vg, vh, autocast_dtype, chunk, device, out, *, eval_vh: bool = True) -> dict:
    u = vg.perm_utility_self
    multi_w = "w_self" in b
    for sl in _chunks(b["action"].shape[0], chunk):
        c = _take(b, sl, device)
        g = _forward_value(vg, c, autocast_dtype, is_global=True)
        if multi_w:
            out["u_vg"].append(utility_from_perm_and_score(g["v_logits"].float(), g.get("v_score"), c["w_self"]))
        else:
            out["u_vg"].append(torch.softmax(g["v_logits"].float(), -1) @ u)
        out["vg_v_logits"].append(g["v_logits"].float())  # 在线重训复用：V_g 的 TD 自举目标与 V_h 的老师
        out["vg_q_logits"].append(g["q_logits"].float())
        if "vg_v_score" in out and "v_score" in g:
            out["vg_v_score"].append(g["v_score"].float())
            out["vg_q_score"].append(g["q_score"].float())
        if eval_vh and vh is not None:
            h = _forward_value(vh, c, autocast_dtype, is_global=False)
            if multi_w:
                out["u_vh"].append(utility_from_perm_and_score(h["v_logits"].float(), h.get("v_score"), c["w_self"]))
                out["u_qh"].append(utility_from_perm_and_score(h["q_logits"].float(), h.get("q_score"), c["w_self"]))
            else:
                out["u_vh"].append(torch.softmax(h["v_logits"].float(), -1) @ u)
                out["u_qh"].append(torch.softmax(h["q_logits"].float(), -1) @ u)
    return out


@torch.no_grad()
def attach_model_outputs(b: dict, *, policy, reference, vg, vh, temperature: float, autocast_dtype, chunk: int = 1024,
                         top_k: int = 0, eval_vh: bool = True):
    """在批上附加冻结模型的输出（见模块说明）。policy / reference 是 PolicyModel，vg / vh 是 ValueModel。

    vg / vh 与 policy 不在同一张卡上时，V_g / V_h 在后台线程里用它们自己的卡算，与出牌模型同时进行。
    eval_vh=False 时跳过 V_h 评估（ppo.critic="vg" 时省下 GPU1 推理时间）。
    """
    for m in (policy, reference, vg, vh):
        if m is not None:
            m.eval()
    device = b["action"].device
    if next(vg.parameters()).device == next(policy.parameters()).device:
        out = _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k)
        out |= _value_outputs(b, vg, vh, autocast_dtype, chunk, eval_vh=eval_vh)
    else:
        box: dict = {}

        def run():
            try:
                box["out"] = _value_outputs(b, vg, vh, autocast_dtype, chunk, eval_vh=eval_vh)
            except BaseException as e:  # noqa: BLE001  交给主线程抛出
                box["error"] = e

        worker = threading.Thread(target=run, name="score_value", daemon=True)
        worker.start()
        out = _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k)
        worker.join()
        if "error" in box:
            raise box["error"]
        out |= box["out"]
    for k, v in out.items():
        if v:
            b[k] = torch.cat(v).to(device)
    if "w_self" in b:
        b["u_end"] = utility_from_perm_probs_and_score(b["end_target"], b.get("score_end"), b["w_self"])
    else:
        u_ref = (vh if vh is not None else vg).perm_utility_self.to(device)
        b["u_end"] = b["end_target"] @ u_ref
    return b
