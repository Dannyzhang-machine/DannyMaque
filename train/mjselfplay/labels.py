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
def grp_log_probs(grp: GRPModel, boundaries: list[np.ndarray], device) -> list[np.ndarray]:
    """每场 [局数, 7] → [局数, 24] 校准对数概率（绝对座位排列）。平台按天凤（arena 是天凤规则）。"""
    try:
        return _grp_log_probs_batch(grp, boundaries, device)
    except torch.cuda.OutOfMemoryError:
        if len(boundaries) <= 1:
            raise
    # Leave the exception scope before retrying so the failed forward's tensors can be freed.
    middle = len(boundaries) // 2
    return grp_log_probs(grp, boundaries[:middle], device) + grp_log_probs(grp, boundaries[middle:], device)


def _grp_log_probs_batch(grp, boundaries, device):
    T = max(len(b) for b in boundaries)
    x = torch.zeros(len(boundaries), T, 7, dtype=torch.long, device=device)
    for i, b in enumerate(boundaries):
        x[i, :len(b)] = torch.from_numpy(b.astype(np.int64))
        x[i, len(b):] = x[i, len(b) - 1]  # 填充用最后一行，因果模型不受影响
    lp = grp.calibrated_log_probs(grp(x, torch.zeros(len(boundaries), dtype=torch.long, device=device)))
    return [lp[i, :len(b)].cpu().numpy() for i, b in enumerate(boundaries)]


def encode_logs(logs, grp: GRPModel, device, threads: int = 0, *, with_oracle: bool = True,
                with_tokens: bool = True) -> tuple[dict, LabelTable, dict]:
    """GameLog 列表 → (附加了标签的批, LabelTable, 统计)。game_ref 是 logs 的下标。threads：编码线程数，0 = 全部核。"""
    ext = load_ext()
    texts = [g.text() for g in logs]
    records = [extract_text(t) for t in texts]
    boundaries = [r.boundaries for r in records]
    labels = LabelTable.from_games(boundaries, np.array([r.rank_by_player for r in records]),
                                   np.array([r.final_scores for r in records]), grp_log_probs(grp, boundaries, device), device)
    # 多场并行编码（释放 GIL，用全部核；结果与逐场 process_game 拼接相同）
    try:
        d = dict(ext.process_games(texts, [list(g.learner_seats) for g in logs], with_obs=True, with_oracle=with_oracle,
                                   threads=threads, with_tokens=with_tokens))
    except TypeError:
        d = dict(ext.process_games(texts, [list(g.learner_seats) for g in logs], with_obs=True, with_oracle=with_oracle,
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
    stats = {"games": len(logs), "samples": int(b["action"].shape[0]), "avg_rank": float(np.mean(learner_ranks)) + 1.0}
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


@torch.no_grad()
def _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k: int = 0,
                    second_policy=None) -> dict:
    device = next(policy.parameters()).device
    t = max(temperature, 1e-6)
    n = b["action"].shape[0]
    if second_policy is not None and reference is None and n >= chunk * 2:
        dev2 = next(second_policy.parameters()).device
        if dev2 != device:
            mid = (n // 2 // chunk) * chunk or (n // 2)
            box: dict = {}

            src = b["action"].device

            @torch.no_grad()
            def run_half(pol, sl_range):
                d = next(pol.parameters()).device
                with torch.cuda.device(d):
                    side = torch.cuda.stream(side_stream(src)) if src.type == "cuda" and src != d else nullcontext()
                    res = {"logp_old": []} | ({"top_a": [], "top_p": []} if top_k else {})
                    with side:
                        for s in range(sl_range.start, sl_range.stop, chunk):
                            c = _take(b, slice(s, min(s + chunk, sl_range.stop)), d)
                            with _autocast(d, autocast_dtype):
                                lg = pol(c["obs"], c["mask"], c["kan_select"]).float()
                            res["logp_old"].append(torch.log_softmax(lg / t, -1).gather(1, c["action"][:, None]).squeeze(1).to(device))
                            if top_k:
                                tp, ta = torch.softmax(lg, -1).topk(min(top_k, lg.shape[1]), dim=-1)
                                res["top_p"].append(tp.to(device))
                                res["top_a"].append(ta.to(device))
                    return res

            def worker():
                try:
                    box["out2"] = run_half(second_policy, slice(mid, n))
                except BaseException as e:  # noqa: BLE001
                    box["error"] = e

            th = threading.Thread(target=worker, name="score_policy2", daemon=True)
            th.start()
            out1 = run_half(policy, slice(0, mid))
            th.join()
            if "error" in box:
                raise box["error"]
            out2 = box["out2"]
            return {k: out1[k] + out2[k] for k in out1}

    out = {"logp_old": []} | ({"logits_ref": []} if reference is not None else {}) | ({"top_a": [], "top_p": []} if top_k else {})
    for sl in _chunks(n, chunk):
        c = _take(b, sl, device)
        with _autocast(device, autocast_dtype):
            lg = policy(c["obs"], c["mask"], c["kan_select"]).float()
            if reference is not None:
                out["logits_ref"].append(reference(c["obs"], c["mask"], c["kan_select"]).float())
        out["logp_old"].append(torch.log_softmax(lg / t, -1).gather(1, c["action"][:, None]).squeeze(1))
        if top_k:
            tp, ta = torch.softmax(lg, -1).topk(min(top_k, lg.shape[1]), dim=-1)
            out["top_p"].append(tp)
            out["top_a"].append(ta)
    return out


@torch.no_grad()
def _value_outputs(b, vg, vh, autocast_dtype, chunk) -> dict:
    out = {k: [] for k in ("u_vg", "u_vh", "u_qh", "vg_v_logits", "vg_q_logits")}
    device = next(vg.parameters()).device
    src = b["action"].device
    # 跨卡拷贝会等源卡当前 stream 上排着的计算（出牌模型的前向）做完；这个线程在源卡上换一条自己的 stream，
    # 批里的张量在打分前已经算好（主线程同步过），不需要等
    side = (torch.cuda.stream(side_stream(src)) if src.type == "cuda" and src != device else nullcontext())
    with side:
        return _value_chunks(b, vg, vh, autocast_dtype, chunk, device, out)


def _value_chunks(b, vg, vh, autocast_dtype, chunk, device, out) -> dict:
    u = vh.perm_utility_self
    for sl in _chunks(b["action"].shape[0], chunk):
        c = _take(b, sl, device)
        g = forward_td(vg, c, autocast_dtype)
        out["u_vg"].append(torch.softmax(g["v_logits"].float(), -1) @ u)
        out["vg_v_logits"].append(g["v_logits"].float())  # 在线重训复用：V_g 的 TD 自举目标与 V_h 的老师
        out["vg_q_logits"].append(g["q_logits"].float())
        h = forward_sv(vh, c, autocast_dtype)
        out["u_vh"].append(torch.softmax(h["v_logits"].float(), -1) @ u)
        out["u_qh"].append(torch.softmax(h["q_logits"].float(), -1) @ u)
    return out


@torch.no_grad()
def attach_model_outputs(b: dict, *, policy, reference, vg, vh, temperature: float, autocast_dtype, chunk: int = 1024,
                         top_k: int = 0, second_policy=None):
    """在批上附加冻结模型的输出（见模块说明）。policy / reference 是 PolicyModel，vg / vh 是 ValueModel。

    vg / vh 与 policy 不在同一张卡上时，V_g / V_h 在后台线程里用它们自己的卡算，与出牌模型同时进行。
    当 vg / vh 为 None（如 result_only 分叉训练关闭 critic 时），跳过 V_g / V_h 的 8 万样本前向；
    当 reference 为 None（如 kl_coef == 0 时），跳过 reference 的 8 万样本前向；
    若同时提供了 second_policy（在另一张卡上），则两张卡各算一半样本的 policy 前向。
    """
    for m in (policy, reference, vg, vh, second_policy):
        if m is not None:
            m.eval()
    device = b["action"].device
    if vg is None or vh is None:
        out = _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k,
                              second_policy=second_policy)
    elif next(vg.parameters()).device == next(policy.parameters()).device:
        out = _policy_outputs(b, policy, reference, temperature, autocast_dtype, chunk, top_k)
        out |= _value_outputs(b, vg, vh, autocast_dtype, chunk)
    else:
        box: dict = {}

        def run():
            try:
                box["out"] = _value_outputs(b, vg, vh, autocast_dtype, chunk)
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
        b[k] = torch.cat(v).to(device)
    if vh is not None:
        b["u_end"] = b["end_target"] @ vh.perm_utility_self.to(device)
    elif "u_true" in b:
        b["u_end"] = b["u_true"]
    return b
