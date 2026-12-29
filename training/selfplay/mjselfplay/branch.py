"""训练内的分叉推演（rl_v3–v6）：有争议的局面上，从当前决策点分叉比较候选动作的价值。

系统测试（docs/design/system-test-202610.md）的结论：每局一个结果的策略梯度信号太弱，
推演用公共随机数（CRN）比较同一局面的几个候选，摸牌运气大部分抵消。

rl_v6 Route 3 超压缩分叉（由 DEFAULT_BRANCH 新键开启，旧配置默认 100% 兼容 rl_v3–v5）：
1. 高杠杆选局面（weighting="critical"）：在 1 - p_top1 基础上，叠加后巡/低向听与南3/南4近分权重，
   仅对最关键的 ~10–15% 不确定局面分叉（只用玩家可见信息，零隐藏信息泄漏）；
2. 两阶段 Sequential Halving（halving=True, k0=2, k1=4, early_stop_gap）：
   - Round 1：前 C 个候选 × k0 次 CRN 截断推演（H=max_turns），淘汰最差候选（或明显领先时提前停止）；
   - Round 2：保留前 2 个胶着候选，用**全新独立 CRN 种子**跑 k1 次推演（复用同一份 PrefixCache，
     零 JSON 重复解析，零 winner's curse 选择偏差）；
3. 在线 w-V_g 叶子自举（max_turns > 0）：截断叶子导出的 (leaf_obs, leaf_priv51) + (grp_start, glob, w_table)
   在 GPU 上批量过 V_g，再按决策者的 w_self 投影为连续结算效用；
4. 15% 整局锚点（anchor_frac > 0）与漂移监控：同一批中混入 max_turns=0 的整局推演，
   并在锚点局面上配对统计 leaf_full_bias / leaf_full_corr 作为反 critic-hacking 安全阀；
5. 可选后端（backend="cpu" | "gpu"）：默认 CPU KyokuSim.prepare_prefixes + run_truncated，
   gpu 后端委托给 gpu_branch.GpuBranchBackend（不可用时告警并平滑回退 CPU）；
6. 可选短窗口分叉回放（replay_iters > 0）：FIFO 环形缓冲复用最近若干次迭代的分叉目标。
"""

from __future__ import annotations

import queue
import threading
import time
import warnings
from collections import deque
from dataclasses import replace

import numpy as np
import torch
import torch.nn.functional as F

from . import import_deps, load_libriichi, trace
from .labels import grp_log_probs
from .settlement import utility_from_perm_and_score, utility_from_rank_and_score

import_deps()
from mjgrp.extract import extract_text, ranks_from_scores  # noqa: E402

DEFAULT_BRANCH = {
    "enabled": False,
    "p_min": 0.05,  # 候选动作的最低概率（当前策略，T=1）；次选达到它的局面才算不确定
    "max_cands": 3,  # 旧版固定宽度配置。rl_threshold 用 null 启用完整分布选取。
    "control_fraction": 0.05,
    "explore_fraction": 0.05,
    "k": 4,  # 非 halving 模式每个候选的推演次数（公共随机数）
    "budget_jobs": 48000,  # 每次迭代最多推演多少次
    "max_seconds": 180.0,  # 每次迭代推演的时间上限，到时不再派新块（已派出的块做完）
    "threads_per_device": 2,  # 每张卡几个推演线程（各自一套引擎）
    "jobs_per_call": 2048,  # 一次 sim 调用的推演数
    "weight": 1.0,  # 推演项相对于 PPO 项的权重
    "gae_on_uncertain": False,  # 不确定但没抽到推演的局面是否仍用 GAE 的策略梯度（False：只计 KL）
    "gae_weight_on_rolled": 0.0,  # 推演过的局面上 PPO 项（GAE）的权重
    # 选局面的抽样权重："1-p" | "uniform" | "stakes" | "critical"
    "weighting": "1-p",
    "stakes_turn": 12,
    "stakes_shanten": 1,
    "stakes_boost": 8.0,
    "time_frac": 0.0,
    "seed": 0,
    # ---- rl_v6 Route 3 超压缩分叉扩展键（默认关闭以保持 rl_v3~v5 100% 兼容） ----
    "backend": "cpu",             # "cpu" | "gpu"
    "max_turns": 0,               # 0 = 整局推演；>0（如 3）= H 巡截断 + 在线 V_g 叶子自举
    "halving": False,             # True = 两阶段 Sequential Halving（k0 -> 剪枝 -> 新种子 k1）
    "k0": 2,                      # Round 1 每候选 CRN 次数
    "k1": 4,                      # Round 2 前 2 胶着候选的新种子 CRN 次数
    "early_stop_gap": 0.15,       # Round 1 第一名领先第二名 >= 此阈值时跳过 Round 2（0 = 不早停）
    "anchor_frac": 0.0,           # 截断模式下用整局（max_turns=0）锚定的局面比例（如 0.15）
    "critical_top_frac": 0.15,    # weighting="critical" 时最多选取不确定/有效局面的比例上限
    "critical_south_boost": 3.0,  # 南3/南4近分局面的额外权重
    "critical_score_gap": 8000,   # 南3/南4近分阈值（点数）
    "replay_iters": 0,            # 短窗口分叉回放迭代数（0 = 关闭，如 3）
    "replay_weight": 0.5,         # 回放分叉项权重
}

# 动作编号（Mortal v4 的 46 个动作）→ 类别，用于按动作类别比较 GAE 与推演
ACTION_GROUPS = {"discard": range(0, 37), "riichi": [37], "chi": [38, 39, 40], "pon": [41], "kan": [42], "agari": [43],
                 "ryukyoku": [44], "pass": [45]}


def select_positions(b: dict, cfg: dict, rng: np.random.Generator) -> dict:
    """→ {"rows": 批里的下标 [P], "cand": 候选动作 [P, C]（-1 填充）, "n_uncertain": 不确定局面数}。

    要求 b 里有 top_a / top_p（labels.attach_model_outputs(top_k=...)）。只有一个合法动作的局面不选。
    仅使用玩家可见特征（策略概率、巡目、自身向听、公开局序与分数），零隐藏信息泄漏。
    """
    if cfg.get("max_cands") is None:
        from .branch_selection import select_training
        if cfg.get("halving"):
            raise ValueError("uncapped candidates require fixed paired draws, set halving=false")
        return select_training(b, cfg, rng)
    top_a = b["top_a"].cpu().numpy()
    top_p = b["top_p"].cpu().numpy()
    keep = (b["mask"].sum(-1) > 1).cpu().numpy()
    C = min(int(cfg["max_cands"]), top_a.shape[1])
    ok = top_p[:, :C] >= float(cfg["p_min"])
    uncertain = keep & ok[:, 1]
    rows = np.flatnonzero(uncertain)
    out = {"n_uncertain": int(len(rows)), "uncertain": uncertain}
    if not len(rows):
        out |= {"rows": rows, "cand": np.zeros((0, C), dtype=np.int64)}
        return out
    weighting = cfg.get("weighting", "1-p")
    if weighting not in ("1-p", "uniform", "stakes", "critical"):
        raise ValueError(f"branch.weighting 应为 1-p / uniform / stakes / critical（是 {weighting}）")
    w = np.clip(1.0 - top_p[rows, 0], 1e-6, None) if weighting != "uniform" else np.ones(len(rows))
    if weighting in ("stakes", "critical"):
        at_turn = b["at_turn"][rows].cpu().numpy() if "at_turn" in b else np.zeros(len(rows), dtype=np.int64)
        shanten = b["shanten"][rows].cpu().numpy() if "shanten" in b else np.full(len(rows), 6, dtype=np.int64)
        late = (at_turn >= int(cfg["stakes_turn"])) & (shanten <= int(cfg["stakes_shanten"]))
        w = w * np.where(late, float(cfg["stakes_boost"]), 1.0)
        out["n_stakes"] = int(late.sum())
        if weighting == "critical":
            # 中后巡听牌/一向听温和加权
            mid_crit = (~late) & (at_turn >= max(6, int(cfg["stakes_turn"]) - 4)) & (shanten <= 1)
            w = w * np.where(mid_crit, 1.5, 1.0)
            # 南3/南4/西入且与某家分差 <= critical_score_gap 时额外加权（全部为公开信息）
            if "glob" in b:
                glob_r = b["glob"][rows].cpu().numpy()
                round_idx = (b["round_idx"][rows].cpu().numpy()
                             if "round_idx" in b else np.rint(glob_r[:, 0] * 8.0).astype(np.int64))
                scores_pts = glob_r[:, 3:7] * 100000.0
                min_gap = np.abs(scores_pts[:, 0:1] - scores_pts[:, 1:4]).min(axis=1)
                south_close = (round_idx >= 6) & (min_gap <= float(cfg.get("critical_score_gap", 8000)))
                w = w * np.where(south_close, float(cfg.get("critical_south_boost", 3.0)), 1.0)
                out["n_critical_south"] = int(south_close.sum())
    # 加权不放回抽样（Efraimidis–Spirakis：key = log(u)/w，取最大的若干个）
    key = np.log(np.clip(rng.random(len(rows)), 1e-12, 1.0)) / w
    order = rows[np.argsort(-key)]
    n_c = ok[order].sum(1)
    if cfg.get("halving", False):
        k0 = max(1, int(cfg.get("k0", 2)))
        k1 = max(1, int(cfg.get("k1", 4)))
        jobs_per_pos = n_c * k0 + np.minimum(2, n_c) * k1
    else:
        jobs_per_pos = n_c * int(cfg["k"])
    cum = np.cumsum(jobs_per_pos)
    take = order[cum <= int(cfg["budget_jobs"])]
    if weighting == "critical":
        top_frac = float(cfg.get("critical_top_frac", 0.15))
        if 0.0 < top_frac < 1.0 and len(take):
            cap = max(1, int(round(int(keep.sum()) * top_frac)))
            take = take[:cap]
    cand = np.where(ok[take], top_a[take, :C], -1).astype(np.int64)
    out |= {"rows": take, "cand": cand}
    return out


def kyoku_lines(lines: list[str], event_idx: int) -> list[str]:
    """从决策点所在局的 start_kyoku 到 event_idx（含）的事件行（同 mjeval.rollout）。"""
    start = event_idx
    while start >= 0 and '"start_kyoku"' not in lines[start]:
        start -= 1
    if start < 0:
        raise ValueError("找不到 start_kyoku")
    return lines[start:event_idx + 1]


def _kyoku_slice(lines: list[str], event_idx: int) -> tuple[int, list[str], int]:
    """返回 (start_line_idx, 本局所有行直到 event_idx 含, 局内相对 event_idx)。"""
    start = event_idx
    while start >= 0 and '"start_kyoku"' not in lines[start]:
        start -= 1
    if start < 0:
        raise ValueError("找不到 start_kyoku")
    return start, lines[start:event_idx + 1], event_idx - start


def _outcome_to_legacy_tuple(oc: dict) -> tuple:
    """把 KyokuSim.run_truncated 返回的单条非截断 outcome 字典转为 next_boundary 兼容的 7 元组。"""
    if not oc.get("ok", False):
        return (oc.get("error") or "sim_error", [0, 0, 0, 0], 0, False, False, False, int(oc.get("turns", 0)))
    ke = oc.get("kyoku_end")
    if isinstance(ke, (tuple, list)) and len(ke) >= 7:
        return tuple(ke[:7])
    if isinstance(ke, dict):
        return (
            "",
            list(ke.get("scores", oc.get("scores", [25000, 25000, 25000, 25000]))),
            int(ke.get("kyotaku", oc.get("kyotaku", 0))),
            bool(ke.get("has_hora", oc.get("has_hora", False))),
            bool(ke.get("can_renchan", oc.get("can_renchan", False))),
            bool(ke.get("abortive", oc.get("abortive", False))),
            int(ke.get("steps", oc.get("turns", 0))),
        )
    return (
        "",
        list(oc.get("scores", [25000, 25000, 25000, 25000])),
        int(oc.get("kyotaku", 0)),
        bool(oc.get("has_hora", False)),
        bool(oc.get("can_renchan", False)),
        bool(oc.get("abortive", False)),
        int(oc.get("turns", 0)),
    )


def _score_full_outcomes(
    grp,
    device: torch.device,
    items: list[tuple[np.ndarray, int, int, tuple]],
    w_self_list: list[np.ndarray] | None,
    fallback_valuer,
) -> np.ndarray:
    """对整局结束的推演结果估值。w_self_list 为 None 时走 legacy Valuer，否则按各自 w_self 用 GRP(with_score=True) 估值。"""
    from mjeval.rollout import next_boundary  # noqa: PLC0415

    if w_self_list is None:
        return fallback_valuer.values(items)
    out = np.full(len(items), np.nan, dtype=np.float64)
    seqs: list[np.ndarray] = []
    where: list[tuple[int, int, np.ndarray]] = []
    for i, ((bnd, k, seat, res_tup), w_vec) in enumerate(zip(items, w_self_list)):
        if res_tup[0]:
            continue
        nxt, final = next_boundary(bnd[k], res_tup)
        if final is not None:
            rk = ranks_from_scores(final.tolist())[seat]
            out[i] = utility_from_rank_and_score(rk, float(final[seat]), w_vec)
        else:
            seqs.append(np.concatenate([bnd[:k + 1], nxt[None]], 0))
            where.append((i, seat, w_vec))
    for s in range(0, len(seqs), 4096):
        lps, scores = grp_log_probs(grp, seqs[s:s + 4096], device, with_score=True)
        for lp, sc, (i, seat, w_vec) in zip(lps, scores, where[s:s + 4096]):
            out[i] = float(utility_from_perm_and_score(lp[-1], sc[-1, seat], w_vec, seat=seat))
    return out


@torch.inference_mode()
def _score_leaves_vg(
    vg,
    device: torch.device,
    leaf_obs: np.ndarray,
    leaf_priv51: np.ndarray,
    leaf_parent_rows: np.ndarray,
    b: dict,
    autocast_dtype,
    chunk: int = 512,
) -> np.ndarray:
    """用在线 w-V_g 批量给截断推演的叶子局面估值，并按决策者 w_self 投影成连续结算效用。"""
    n = len(leaf_parent_rows)
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    vg.eval()
    vals = np.empty((n,), dtype=np.float32)
    has_w_table = int(getattr(vg.cfg, "settlement_dim", 0)) > 0 and "w_table" in b
    multi_w = "w_self" in b
    is_b1 = getattr(vg.cfg, "arch", "b0") == "b1"
    u_legacy = vg.perm_utility_self.to(device)
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        rows_np = leaf_parent_rows[s:e]
        rows_t = torch.from_numpy(rows_np).long()
        obs_t = torch.from_numpy(np.ascontiguousarray(leaf_obs[s:e])).to(device=device, dtype=torch.float32, non_blocking=True)
        ora_t = torch.from_numpy(np.ascontiguousarray(leaf_priv51[s:e])).to(device=device, dtype=torch.float32, non_blocking=True)
        grp_start = b["grp_start"][rows_t.to(b["grp_start"].device)].to(device, non_blocking=True)
        glob = b["glob"][rows_t.to(b["glob"].device)].to(device, non_blocking=True)
        w_table = (b["w_table"][rows_t.to(b["w_table"].device)].to(device, non_blocking=True)
                   if has_w_table else None)
        if is_b1:
            if "tokens" in b and "n_tokens" in b:
                tok = b["tokens"][rows_t.to(b["tokens"].device)].to(device, non_blocking=True)
                ntok = b["n_tokens"][rows_t.to(b["n_tokens"].device)].to(device, non_blocking=True)
            else:
                tok = torch.zeros((e - s, 1, 8), dtype=torch.uint8, device=device)
                tok[:, 0, 0] = 1  # BOS
                ntok = torch.ones((e - s,), dtype=torch.long, device=device)
        else:
            tok, ntok = None, None
        act = torch.zeros((e - s,), dtype=torch.long, device=device)
        ks = torch.zeros((e - s,), dtype=torch.bool, device=device)
        with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
            if has_w_table:
                out = vg(obs_t, act, ks, tok, ntok, oracle=ora_t, glob=glob, grp_start=grp_start, w=w_table)
            else:
                out = vg(obs_t, act, ks, tok, ntok, oracle=ora_t, glob=glob, grp_start=grp_start)
        if multi_w:
            w_self = b["w_self"][rows_t.to(b["w_self"].device)].to(device, non_blocking=True)
            u = utility_from_perm_and_score(out["v_logits"].float(), out.get("v_score"), w_self)
        else:
            u = torch.softmax(out["v_logits"].float(), -1) @ u_legacy
        vals[s:e] = u.float().cpu().numpy()
    return vals


class BranchReplayBuffer:
    """短窗口分叉目标 FIFO 环形缓冲（replay_iters > 0 时启用）。存紧缩 CPU 张量以省内存。"""

    def __init__(self, max_iters: int = 3):
        self.max_iters = int(max(0, max_iters))
        self.buf: deque[dict[str, torch.Tensor]] = deque(maxlen=max(1, self.max_iters))

    def __len__(self) -> int:
        return sum(int(item["roll_cand"].shape[0]) for item in self.buf) if self.max_iters > 0 else 0

    def push(self, b: dict):
        if self.max_iters <= 0 or "roll_mask" not in b:
            return
        rows = torch.nonzero(b["roll_mask"]).squeeze(1)
        if not rows.numel():
            return
        rows_cpu = rows.cpu()
        item: dict[str, torch.Tensor] = {
            "obs": b["obs"][rows_cpu.to(b["obs"].device)].to(device="cpu", dtype=torch.float16).contiguous(),
            "mask": b["mask"][rows_cpu.to(b["mask"].device)].cpu().contiguous(),
            "kan_select": b["kan_select"][rows_cpu.to(b["kan_select"].device)].cpu().contiguous(),
            "roll_cand": b["roll_cand"][rows_cpu.to(b["roll_cand"].device)].cpu().contiguous(),
            "roll_adv": b["roll_adv"][rows_cpu.to(b["roll_adv"].device)].cpu().contiguous(),
            "roll_w": b["roll_w"][rows_cpu.to(b["roll_w"].device)].cpu().contiguous(),
            "roll_logp_old": b["roll_logp_old"][rows_cpu.to(b["roll_logp_old"].device)].cpu().contiguous(),
        }
        if "w_self" in b:
            item["w_self"] = b["w_self"][rows_cpu.to(b["w_self"].device)].cpu().contiguous()
        self.buf.append(item)

    def sample_batch(self, batch_size: int, device: torch.device, rng: np.random.Generator | None = None) -> dict | None:
        if self.max_iters <= 0 or not self.buf:
            return None
        items = list(self.buf)
        lengths = [int(it["roll_cand"].shape[0]) for it in items]
        total = sum(lengths)
        if total == 0:
            return None
        gen = rng if rng is not None else np.random.default_rng()
        n = min(int(batch_size), total)
        # Concatenate compactly on CPU then index
        keys = items[0].keys()
        width = max(it["roll_cand"].shape[1] for it in items)
        cat = {}
        for k in keys:
            if all(k in it for it in items):
                parts = [it[k] for it in items]
                if k.startswith("roll_"):
                    parts = [F.pad(v, (0, width - v.shape[1])) if v.shape[1] < width else v for v in parts]
                cat[k] = torch.cat(parts, dim=0)
        idx = torch.from_numpy(gen.choice(total, size=n, replace=False)).long()
        return {k: v[idx].to(device, non_blocking=True) for k, v in cat.items()}


def branch_replay_loss(logits: torch.Tensor, rb: dict, *, clip: float) -> torch.Tensor:
    """对回放缓冲里的分叉目标计算截断替代目标损失。"""
    lp = F.log_softmax(logits.float(), -1)
    rr = torch.exp(lp.gather(1, rb["roll_cand"]) - rb["roll_logp_old"])
    ra = rb["roll_adv"]
    rs = torch.minimum(rr * ra, rr.clamp(1.0 - clip, 1.0 + clip) * ra)
    return -(rb["roll_w"] * rs).sum(-1).mean()


class Brancher:
    """推演线程与它们的引擎。支持 legacy 全流程及 rl_v6 Route 3 超压缩分叉（PrefixCache / 截断+V_g / Halving / GPU 后端）。

    learners：{设备: 学习者权重}（与对局线程共用同一份权重，PPO 原地更新后仍然有效）；
    league：取对手的贪心引擎；vg_models：可选 {设备: V_g} 或单个 V_g（max_turns > 0 截断推演叶子估值用）。
    """

    def __init__(self, cfg: dict, grp_path, learners: dict, league, utility, slot_base: int = 1000,
                 *, vg_models=None):
        from mjeval.rollout import Valuer  # noqa: PLC0415

        from .engines import PolicyEngine  # noqa: PLC0415

        lib = load_libriichi()
        if not hasattr(lib.arena, "KyokuSim"):
            raise ImportError("libriichi 没有 arena.KyokuSim：需要仓库里的补丁版（bash scripts/build_libriichi.sh）")
        self.cfg, self.league = cfg, league
        self._gpu_warned = False
        self._vg_lock = threading.Lock()
        devices = list(learners)
        n = max(1, int(cfg["threads_per_device"])) * len(devices)
        self.workers = []
        for t in range(n):
            d = devices[t % len(devices)]
            vg_m = vg_models[d] if isinstance(vg_models, dict) and d in vg_models else (
                next(iter(vg_models.values())) if isinstance(vg_models, dict) and vg_models else vg_models
            )
            self.workers.append({
                "device": d, "slot": slot_base + t, "sim": lib.arena.KyokuSim(),
                "learner": PolicyEngine(learners[d], d, name="branch_learner", temperature=0.0),
                "valuer": Valuer(grp_path, utility, d),
                "vg": vg_m,
                "gpu_backend": None,
                "gpu_checked": False,
            })

    def _opponent(self, w: dict, spec):
        if spec.kind == "self":
            return w["learner"]
        return self.league.engine(replace(spec, temperature=0.0, epsilon=0.0), w["device"], slot=w["slot"])

    def _get_gpu_backend(self, w: dict):
        if w["gpu_checked"]:
            return w["gpu_backend"]
        w["gpu_checked"] = True
        try:
            from .gpu_branch import GpuBranchBackend  # noqa: PLC0415

            ok, reason = GpuBranchBackend.is_available(w["device"])
            if ok:
                w["gpu_backend"] = GpuBranchBackend(w["device"])
                return w["gpu_backend"]
            if not self._gpu_warned:
                self._gpu_warned = True
                warnings.warn(f"branch.backend='gpu' 不可用（{reason}），自动回退到 CPU KyokuSim", RuntimeWarning)
        except Exception as exc:  # noqa: BLE001
            if not self._gpu_warned:
                self._gpu_warned = True
                warnings.warn(f"branch.backend='gpu' 初始化失败（{exc}），自动回退到 CPU KyokuSim", RuntimeWarning)
        return None

    def _seat_eidx(self, w: dict, engines: list, index: dict, log, legacy_spec) -> list[int]:
        """构造 4 席引擎下标 eidx（兼容 4 席异构 seat_specs + seat_weights 与 legacy 1v3）。"""
        seat_specs = getattr(log, "seat_specs", None)
        seat_weights = getattr(log, "seat_weights", None)
        if seat_specs is not None:
            eidx = []
            for s in range(4):
                sp = seat_specs[s]
                sw = seat_weights[s] if seat_weights is not None else None
                base = w["learner"] if sp.kind == "self" else self._opponent(w, sp)
                w_key = (np.asarray(sw, dtype=np.float32).tobytes()
                         if (sw is not None and getattr(base, "w_dim", 0) > 0) else b"")
                ekey = (sp.kind, sp.name, sp.path, w_key)
                if ekey not in index:
                    eng = (base.with_settlement(sw, name=sp.name)
                           if (sw is not None and hasattr(base, "with_settlement") and getattr(base, "w_dim", 0) > 0)
                           else base)
                    index[ekey] = len(engines)
                    engines.append(eng)
                eidx.append(index[ekey])
            return eidx

        # Legacy 1v3 / self-play
        if legacy_spec.kind == "self":
            return [0, 0, 0, 0]
        ekey = ("legacy", legacy_spec.name)
        if ekey not in index:
            index[ekey] = len(engines)
            engines.append(self._opponent(w, legacy_spec))
        learner_seats = set(log.learner_seats)
        return [0 if s in learner_seats else index[ekey] for s in range(4)]

    def run(
        self,
        logs: list,
        log_specs: list,
        b: dict,
        sel: dict,
        iteration: int,
        max_seconds: float | None = None,
        *,
        texts: list[str] | None = None,
    ) -> dict:
        """→ {"u": [P, C, K] 推演价值, "jobs", "errors", "error_examples", "seconds", "done", ...}。

        当开启 max_turns > 0 / halving / backend=="gpu" / seat_weights 时自动启用 Route 3 超压缩路径；
        旧配置继续走原 KyokuSim.run 路径保持 100% 兼容。
        texts：可选，来自 encode_logs(..., return_texts=True)，避免重复解压 .json.gz。
        """
        cfg = self.cfg
        halving = bool(cfg.get("halving", False))
        max_turns = int(cfg.get("max_turns", 0))
        backend = str(cfg.get("backend", "cpu")).lower()
        has_weights = "w_self" in b or any(getattr(g, "seat_weights", None) is not None for g in logs)
        use_compressed = halving or max_turns > 0 or backend == "gpu" or has_weights

        k0 = max(1, int(cfg.get("k0", 2)))
        k1 = max(1, int(cfg.get("k1", 4)))
        K = max(k0, k1) if halving else int(cfg["k"])

        rows, cand = sel["rows"], sel["cand"]
        P, C = cand.shape
        u = np.full((P, C, K), np.nan, dtype=np.float32)
        k_expected = np.zeros((P, C), dtype=np.int32) if halving else None
        info: dict = {
            "u": u, "jobs": 0, "errors": 0, "error_examples": [], "seconds": 0.0, "done": 0,
            "k_expected": k_expected, "early_stopped": 0, "round2_positions": 0,
            "anchor_positions": 0, "leaf_count": 0,
            "leaf_full_bias": float("nan"), "leaf_full_corr": float("nan"),
            "leaf_full_mae": float("nan"), "leaf_full_n": 0,
        }
        if not P:
            return info
        t0 = time.time()
        game = b["game_ref"][rows].cpu().numpy()
        seat = b["seat"][rows].cpu().numpy()
        kyoku = b["kyoku"][rows].cpu().numpy()
        event = b["event_idx"][rows].cpu().numpy()
        game_texts: dict[int, tuple[list[str], np.ndarray]] = {}
        for g in np.unique(game):
            gi = int(g)
            text = texts[gi] if texts is not None else logs[gi].text()
            game_texts[gi] = ([ln for ln in text.split("\n") if ln.strip()], extract_text(text).boundaries.astype(np.int64))

        # 确定锚点局面（max_turns > 0 且 anchor_frac > 0 时，anchor_frac 比例的局面做整局锚定 + 叶子漂移对拍）
        anchor_frac = float(cfg.get("anchor_frac", 0.0)) if max_turns > 0 else 0.0
        is_anchor = np.zeros(P, dtype=bool)
        if anchor_frac > 0.0 and P > 0:
            arng = np.random.default_rng((int(cfg["seed"]) * 131 + iteration * 9973) & 0xFFFFFFFF)
            n_anc = max(1, int(round(P * anchor_frac))) if P >= 2 else (1 if arng.random() < anchor_frac else 0)
            if n_anc > 0:
                is_anchor[arng.choice(P, size=min(P, n_anc), replace=False)] = True

        avg_jobs_pos = max(1, int((cand >= 0).sum(1).mean() * (k0 if halving else K)))
        per = max(1, int(cfg["jobs_per_call"]) // avg_jobs_pos)
        todo: queue.SimpleQueue = queue.SimpleQueue()
        for s in range(0, P, per):
            todo.put(np.arange(s, min(P, s + per)))
        deadline = t0 + float(cfg["max_seconds"] if max_seconds is None else max_seconds)
        lock = threading.Lock()
        errors: list[BaseException] = []
        drift_pairs: list[tuple[float, float]] = []
        base = (int(cfg["seed"]) * 1_000_003 + iteration * 7_919) % (1 << 61)

        def work(w: dict):
            while not errors and time.time() < deadline:
                try:
                    idx = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    if use_compressed:
                        self._chunk_compressed(
                            w, idx, logs, log_specs, game_texts, b, rows, game, seat, kyoku, event, cand,
                            is_anchor, base, u, k_expected, info, drift_pairs, lock,
                        )
                    else:
                        self._chunk(w, idx, logs, log_specs, game_texts, game, seat, kyoku, event, cand, K, base, u, info, lock)
                except BaseException as e:  # noqa: BLE001  交给主线程抛出
                    errors.append(e)
                    return

        threads = [threading.Thread(target=work, args=(w,), name=f"branch{i}", daemon=True)
                   for i, w in enumerate(self.workers)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if errors:
            raise errors[0]

        if drift_pairs:
            arr = np.asarray(drift_pairs, dtype=np.float64)
            v_leaf, v_full = arr[:, 0], arr[:, 1]
            ok_d = np.isfinite(v_leaf) & np.isfinite(v_full)
            if ok_d.any():
                vl, vf = v_leaf[ok_d], v_full[ok_d]
                info["leaf_full_n"] = int(ok_d.sum())
                info["leaf_full_bias"] = float(np.mean(vl - vf))
                info["leaf_full_mae"] = float(np.mean(np.abs(vl - vf)))
                if len(vl) >= 2 and np.std(vl) > 1e-12 and np.std(vf) > 1e-12:
                    info["leaf_full_corr"] = float(np.corrcoef(vl, vf)[0, 1])

        info["seconds"] = time.time() - t0
        return info

    def _chunk(self, w, idx, logs, log_specs, texts, game, seat, kyoku, event, cand, K, base, u, info, lock):
        engines = [w["learner"]]
        index: dict = {}
        jobs, meta = [], []
        for j in idx:
            g = int(game[j])
            lines, _ = texts[g]
            kl = kyoku_lines(lines, int(event[j]))
            eidx = self._seat_eidx(w, engines, index, logs[g], log_specs[g])
            for ci, a in enumerate(cand[j]):
                if a < 0:
                    continue
                for k in range(K):
                    # 公共随机数：同一局面、同一个 k，各候选用同一个种子
                    sd = (base + (int(j) + 1) * 1_000_003 + k * 104_729) % (1 << 63)
                    jobs.append((kl, int(seat[j]), int(a), sd, eidx))
                    meta.append((j, ci, k))
        tr = trace.current()
        with tr.span("branch.sim_run", jobs=len(jobs)):
            res = w["sim"].run(engines, jobs)
        items = [(texts[int(game[j])][1], int(kyoku[j]), int(seat[j]), r) for (j, _, _), r in zip(meta, res)]
        with tr.span("branch.grp_value", jobs=len(jobs)):
            vals = w["valuer"].values(items)
        bad = [r[0] for r in res if r[0]]
        with lock:
            for (j, ci, k), v in zip(meta, vals):
                u[j, ci, k] = v
            info["jobs"] += len(jobs)
            info["errors"] += len(bad)
            info["done"] += len(idx)
            if bad and len(info["error_examples"]) < 5:
                info["error_examples"].append(bad[0][:300])

    def _run_truncated_batch(
        self,
        w: dict,
        prefix_cache,
        kyoku_lines_list: list[list[str]],
        positions_list: list[tuple[int, int, int]],
        jobs_trunc: list[tuple[int, int, int, list[int], int]],
        engines: list,
        seat_weights_per_pos: np.ndarray | None,
        batch_size: int,
    ) -> dict:
        """执行一批截断/整局混合推演，优先走 gpu 后端（若配置且可用），否则走 CPU KyokuSim.run_truncated。"""
        cfg = self.cfg
        if str(cfg.get("backend", "cpu")).lower() == "gpu":
            gb = self._get_gpu_backend(w)
            if gb is not None:
                sw_jobs = None
                if seat_weights_per_pos is not None and len(jobs_trunc):
                    pids = [int(job[0]) for job in jobs_trunc]
                    sw_jobs = seat_weights_per_pos[pids]
                if prefix_cache is not None and type(prefix_cache).__name__ == "GpuPrefixCache":
                    return gb.run_truncated(
                        prefix_cache=prefix_cache,
                        jobs=jobs_trunc,
                        engines=engines,
                        seat_weights=sw_jobs,
                        batch_size=batch_size,
                    )
                return gb.run_truncated(
                    kyoku_lines_list,
                    positions_list,
                    jobs_trunc,
                    engines,
                    seat_weights=sw_jobs,
                    batch_size=batch_size,
                )
        sim = w["sim"]
        if prefix_cache is not None and hasattr(sim, "run_truncated"):
            return sim.run_truncated(prefix_cache, jobs_trunc, engines, batch_size)
        # Fallback to legacy KyokuSim.run when patched libriichi.pyd is not yet built (e.g. unit test on old binary)
        legacy_jobs = []
        for pid, act, sd, eidx, _mt in jobs_trunc:
            k_i, rel_ev, st = positions_list[pid]
            legacy_jobs.append((kyoku_lines_list[k_i][:rel_ev + 1], st, act, sd, eidx))
        res = sim.run(engines, legacy_jobs)
        outcomes = []
        for r in res:
            ok = not bool(r[0])
            outcomes.append({
                "ok": ok,
                "truncated": False,
                "leaf_idx": -1,
                "turns": int(r[6]),
                "scores": list(r[1]),
                "kyoku_end": r,
                "error": r[0] if r[0] else None,
            })
        return {
            "outcomes": outcomes,
            "leaf_obs": np.zeros((0, 1012, 34), dtype=np.float16),
            "leaf_priv51": np.zeros((0, 51, 34), dtype=np.float16),
            "leaf_job_idx": np.zeros((0,), dtype=np.int32),
        }

    def _evaluate_truncated_result(
        self,
        w: dict,
        out_dict: dict,
        meta: list[tuple[int, int, int]],
        texts: dict[int, tuple[list[str], np.ndarray]],
        b: dict,
        rows: np.ndarray,
        game: np.ndarray,
        seat: np.ndarray,
        kyoku: np.ndarray,
    ) -> tuple[np.ndarray, list[str], int]:
        """把 run_truncated 的输出字典（混合了截断叶子与整局终态）统一打分返回 vals [N_jobs]。"""
        outcomes = out_dict["outcomes"]
        n = len(outcomes)
        vals = np.full(n, np.nan, dtype=np.float32)
        bad: list[str] = []
        has_w = "w_self" in b
        w_self_np = b["w_self"][rows].cpu().numpy() if has_w else None

        full_indices: list[int] = []
        full_items: list[tuple] = []
        full_ws: list[np.ndarray] | None = [] if has_w else None

        for idx_job, (oc, (j, _ci, _k)) in enumerate(zip(outcomes, meta)):
            if not oc.get("ok", False):
                err = oc.get("error") or "sim_error"
                bad.append(str(err))
                continue
            if not oc.get("truncated", False):
                full_indices.append(idx_job)
                full_items.append((texts[int(game[j])][1], int(kyoku[j]), int(seat[j]), _outcome_to_legacy_tuple(oc)))
                if full_ws is not None:
                    full_ws.append(w_self_np[j])

        tr = trace.current()
        if full_items:
            with tr.span("branch.grp_value", jobs=len(full_items)):
                fvals = _score_full_outcomes(w["valuer"].grp, w["device"], full_items, full_ws, w["valuer"])
            for idx_job, v in zip(full_indices, fvals):
                vals[idx_job] = float(v)

        leaf_job_idx = np.asarray(out_dict["leaf_job_idx"], dtype=np.int64)
        n_leaves = len(leaf_job_idx)
        if n_leaves > 0:
            vg = w["vg"]
            if vg is None:
                raise RuntimeError("branch.max_turns > 0 截断推演产生了叶子局面，但未提供 V_g 模型（vg_models）")
            parent_rows = np.array([int(rows[meta[int(ji)][0]]) for ji in leaf_job_idx], dtype=np.int64)
            dev = next(vg.parameters()).device
            autocast_dtype = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
            with tr.span("branch.vg_leaf", leaves=n_leaves):
                with self._vg_lock:
                    lvals = _score_leaves_vg(
                        vg, dev, out_dict["leaf_obs"], out_dict["leaf_priv51"], parent_rows, b, autocast_dtype
                    )
            for ji, lv in zip(leaf_job_idx, lvals):
                if outcomes[int(ji)].get("ok", False):
                    vals[int(ji)] = float(lv)

        return vals, bad, n_leaves

    def _chunk_compressed(
        self,
        w,
        idx,
        logs,
        log_specs,
        texts,
        b,
        rows,
        game,
        seat,
        kyoku,
        event,
        cand,
        is_anchor,
        base,
        u,
        k_expected,
        info,
        drift_pairs,
        lock,
    ):
        cfg = self.cfg
        halving = bool(cfg.get("halving", False))
        max_turns = int(cfg.get("max_turns", 0))
        k0 = max(1, int(cfg.get("k0", 2))) if halving else int(cfg["k"])
        k1 = max(1, int(cfg.get("k1", 4)))
        early_gap = float(cfg.get("early_stop_gap", 0.15))
        batch_size = int(cfg.get("jobs_per_call", 2048))

        engines = [w["learner"]]
        index: dict = {}

        # 为本块内每个 position 构造去重后的 kyoku_lines 与 PrefixCache（Round 1 & Round 2 复用，零重复解析！）
        kyoku_lines_list: list[list[str]] = []
        kyoku_map: dict[tuple[int, int], int] = {}
        positions_list: list[tuple[int, int, int]] = []
        pos_eidx: list[list[int]] = []
        pos_sw: list[np.ndarray] = []

        for j in idx:
            g = int(game[j])
            lines, _ = texts[g]
            start_i, kl, rel_ev = _kyoku_slice(lines, int(event[j]))
            kkey = (g, start_i)
            if kkey not in kyoku_map:
                kyoku_map[kkey] = len(kyoku_lines_list)
                kyoku_lines_list.append(kl)
            else:
                # 保证缓存的 kyoku_lines 足够长覆盖到本 position 的 rel_ev
                ki = kyoku_map[kkey]
                if len(kl) > len(kyoku_lines_list[ki]):
                    kyoku_lines_list[ki] = kl
            positions_list.append((kyoku_map[kkey], rel_ev, int(seat[j])))
            pos_eidx.append(self._seat_eidx(w, engines, index, logs[g], log_specs[g]))
            sw = getattr(logs[g], "seat_weights", None)
            pos_sw.append(np.asarray(sw, dtype=np.float32) if sw is not None else np.zeros((4, 5), dtype=np.float32))

        seat_weights_arr = np.stack(pos_sw, axis=0) if pos_sw else None
        sim = w["sim"]
        prefix_cache = None
        if str(cfg.get("backend", "cpu")).lower() == "gpu":
            gb = self._get_gpu_backend(w)
            if gb is not None:
                with trace.current().span("branch.prepare_prefixes", positions=len(positions_list)):
                    prefix_cache = gb.prepare_prefixes(kyoku_lines_list, positions_list)
            elif hasattr(sim, "prepare_prefixes"):
                with trace.current().span("branch.prepare_prefixes", positions=len(positions_list)):
                    prefix_cache = sim.prepare_prefixes(kyoku_lines_list, positions_list)
        elif hasattr(sim, "prepare_prefixes"):
            with trace.current().span("branch.prepare_prefixes", positions=len(positions_list)):
                prefix_cache = sim.prepare_prefixes(kyoku_lines_list, positions_list)

        # ---- Round 1 ----
        jobs_r1: list[tuple[int, int, int, list[int], int]] = []
        meta_r1: list[tuple[int, int, int]] = []
        # 锚点局面额外配对一次截断推演，计算 leaf_full_bias / leaf_full_corr（仅当有 V_g 时）
        drift_jobs: list[tuple[int, int, int, list[int], int]] = []
        drift_meta: list[tuple[int, int, int]] = []
        for local_i, j in enumerate(idx):
            mt = 0 if is_anchor[j] else max_turns
            eidx = pos_eidx[local_i]
            for ci, a in enumerate(cand[j]):
                if a < 0:
                    continue
                for k in range(k0):
                    sd = (base + (int(j) + 1) * 1_000_003 + k * 104_729) % (1 << 63)
                    jobs_r1.append((local_i, int(a), sd, eidx, mt))
                    meta_r1.append((int(j), ci, k))
                    if is_anchor[j] and max_turns > 0 and w["vg"] is not None and k == 0:
                        drift_jobs.append((local_i, int(a), sd, eidx, max_turns))
                        drift_meta.append((int(j), ci, k))

        tr = trace.current()
        with tr.span("branch.sim_run_r1", jobs=len(jobs_r1)):
            out_r1 = self._run_truncated_batch(
                w, prefix_cache, kyoku_lines_list, positions_list, jobs_r1, engines, seat_weights_arr, batch_size
            )
        vals_r1, bad_r1, leaves_r1 = self._evaluate_truncated_result(
            w, out_r1, meta_r1, texts, b, rows, game, seat, kyoku
        )

        # 收集 Round 1 结果到局部缓冲
        C = cand.shape[1]
        r1_u: dict[int, np.ndarray] = {int(j): np.full((C, k0), np.nan, dtype=np.float32) for j in idx}
        for (j, ci, k), v in zip(meta_r1, vals_r1):
            r1_u[j][ci, k] = v

        # 若有锚点漂移对拍任务，跑一次轻量的 H-turn 截断推演与同种子整局结果配对
        local_drift: list[tuple[float, float]] = []
        drift_leaves = 0
        if drift_jobs:
            with tr.span("branch.drift_probe", jobs=len(drift_jobs)):
                out_dr = self._run_truncated_batch(
                    w, prefix_cache, kyoku_lines_list, positions_list, drift_jobs, engines, seat_weights_arr, batch_size
                )
            vals_dr, _bad_dr, drift_leaves = self._evaluate_truncated_result(
                w, out_dr, drift_meta, texts, b, rows, game, seat, kyoku
            )
            for (j, ci, k), vl in zip(drift_meta, vals_dr):
                vf = float(r1_u[j][ci, k])
                if np.isfinite(vl) and np.isfinite(vf):
                    local_drift.append((float(vl), vf))

        total_jobs = len(jobs_r1)
        total_bad = list(bad_r1)
        total_leaves = leaves_r1 + drift_leaves
        early_stopped = 0
        round2_pos = 0

        if not halving:
            with lock:
                for (j, ci, k), v in zip(meta_r1, vals_r1):
                    u[j, ci, k] = v
                info["jobs"] += total_jobs
                info["errors"] += len(total_bad)
                info["done"] += len(idx)
                info["anchor_positions"] += int(is_anchor[idx].sum())
                info["leaf_count"] += total_leaves
                drift_pairs.extend(local_drift)
                if total_bad and len(info["error_examples"]) < 5:
                    info["error_examples"].append(total_bad[0][:300])
            return

        # ---- Round 2 (2-Stage Sequential Halving: top-2 contested candidates, FRESH disjoint CRN seeds!) ----
        jobs_r2: list[tuple[int, int, int, list[int], int]] = []
        meta_r2: list[tuple[int, int, int]] = []
        r2_survivors: dict[int, list[int]] = {}
        early_keep: list[int] = []

        for local_i, j in enumerate(idx):
            jj = int(j)
            q1 = r1_u[jj].mean(axis=1)  # 任意一次失败即 NaN
            valid_c = [ci for ci in range(C) if cand[jj, ci] >= 0 and np.isfinite(q1[ci])]
            if len(valid_c) < 2:
                continue
            valid_c.sort(key=lambda ci: float(q1[ci]), reverse=True)
            gap = float(q1[valid_c[0]] - q1[valid_c[1]])
            if early_gap > 0.0 and gap >= early_gap:
                early_keep.append(jj)
                early_stopped += 1
                continue
            top2 = valid_c[:2]
            r2_survivors[jj] = top2
            round2_pos += 1
            mt = 0 if is_anchor[jj] else max_turns
            eidx = pos_eidx[local_i]
            for ci in top2:
                a = int(cand[jj, ci])
                for k in range(k1):
                    # FRESH CRN seeds disjoint from Round 1 -> ZERO winner's curse!
                    sd = (base + (jj + 1) * 1_000_003 + (1_000_000 + k) * 104_729) % (1 << 63)
                    jobs_r2.append((local_i, a, sd, eidx, mt))
                    meta_r2.append((jj, ci, k))

        vals_r2 = np.zeros((0,), dtype=np.float32)
        if jobs_r2:
            with tr.span("branch.sim_run_r2", jobs=len(jobs_r2)):
                out_r2 = self._run_truncated_batch(
                    w, prefix_cache, kyoku_lines_list, positions_list, jobs_r2, engines, seat_weights_arr, batch_size
                )
            vals_r2, bad_r2, leaves_r2 = self._evaluate_truncated_result(
                w, out_r2, meta_r2, texts, b, rows, game, seat, kyoku
            )
            total_jobs += len(jobs_r2)
            total_bad.extend(bad_r2)
            total_leaves += leaves_r2

        with lock:
            # 早停局面：写入 Round 1 的 k0 个无缺口估值
            for jj in early_keep:
                for ci in range(C):
                    if cand[jj, ci] >= 0 and np.all(np.isfinite(r1_u[jj][ci])):
                        u[jj, ci, :k0] = r1_u[jj][ci]
                        k_expected[jj, ci] = k0
            # Round 2 胶着局面：只写 top-2 幸存者的全新独立种子 k1 估值（零 winner's curse！）
            for jj, top2 in r2_survivors.items():
                for ci in top2:
                    k_expected[jj, ci] = k1
            for (jj, ci, k), v in zip(meta_r2, vals_r2):
                u[jj, ci, k] = v

            info["jobs"] += total_jobs
            info["errors"] += len(total_bad)
            info["done"] += len(idx)
            info["early_stopped"] += early_stopped
            info["round2_positions"] += round2_pos
            info["anchor_positions"] += int(is_anchor[idx].sum())
            info["leaf_count"] += total_leaves
            drift_pairs.extend(local_drift)
            if total_bad and len(info["error_examples"]) < 5:
                info["error_examples"].append(total_bad[0][:300])


# Alias for clarity in rl_v6 code & tests
CompressedBrancher = Brancher


def branch_targets(b: dict, sel: dict, res: dict, scale: float) -> dict:
    """推演结果 → 批上的推演项（ppo.ppo_loss 读取），返回统计量。

    - roll_mask [n]：这个决策点用推演项；roll_cand / roll_adv / roll_w / roll_logp_old [n, C]：候选、优势（除以 scale）、
      π_old(c)（T=1，未归一）、log π_old(c)；无效候选的 roll_w = 0。
    - 一个候选的预期推演次数中有任何一次失败就丢掉这个候选；有效候选少于 2 个的局面不用推演项。
    - 兼容 legacy 固定 k（res 无 k_expected）与 Sequential Halving 可变 k（k0 早停 / k1 二轮新种子）。
    """
    device = b["action"].device
    n = b["action"].shape[0]
    rows, cand, u = sel["rows"], sel["cand"], res["u"]
    k_exp = res.get("k_expected")
    C = cand.shape[1] if cand.ndim == 2 else 1
    roll_mask = torch.zeros(n, dtype=torch.bool, device=device)
    roll_cand = torch.zeros(n, C, dtype=torch.long, device=device)
    roll_adv = torch.zeros(n, C, device=device)
    roll_w = torch.zeros(n, C, device=device)
    roll_lp = torch.zeros(n, C, device=device)
    stats = {"positions": 0}
    if len(rows):
        if k_exp is None:
            q = u.mean(2)  # 任何一次失败（NaN）都让这个候选变成 NaN
        else:
            P_loc = u.shape[0]
            q = np.full((P_loc, C), np.nan, dtype=np.float32)
            for j in range(P_loc):
                for ci in range(C):
                    ke = int(k_exp[j, ci])
                    if ke > 0:
                        vals_c = u[j, ci, :ke]
                        if np.all(np.isfinite(vals_c)):
                            q[j, ci] = float(vals_c.mean())
        valid = np.isfinite(q) & (cand >= 0)
        use = (valid.sum(1) >= 2) & ~np.asarray(sel.get("audit", False))
        top_a = b["top_a"][rows].cpu().numpy()
        top_p = b["top_p"][rows].cpu().numpy()
        # 探索动作可来自任意合法位置，按动作 ID 对齐旧策略概率。
        match = top_a[:, None, :] == cand[:, :, None]
        if not np.all(match.sum(2)[valid] == 1):
            raise ValueError("candidate not found in old policy")
        p = np.where(valid, (match * top_p[:, None, :]).sum(2), 0.0)
        pn = p / np.clip(p.sum(1, keepdims=True), 1e-12, None)
        qz = np.where(valid, q, 0.0)
        base = (pn * qz).sum(1, keepdims=True)
        adv = np.where(valid, qz - base, 0.0)
        r = rows[use]
        roll_mask[torch.from_numpy(r).to(device)] = True
        rt = torch.from_numpy(r).to(device)
        roll_cand[rt] = torch.from_numpy(np.where(valid[use], cand[use], 0)).to(device)
        roll_adv[rt] = torch.from_numpy((adv[use] / max(scale, 1e-8)).astype(np.float32)).to(device)
        roll_w[rt] = torch.from_numpy(p[use].astype(np.float32)).to(device)
        roll_lp[rt] = torch.from_numpy(np.where(valid[use], np.log(np.clip(p[use], 1e-12, None)), 0.0).astype(np.float32)).to(device)
        stats = {"positions": int(use.sum())}
        # 监控只看首选（候选第 0 个）推演成功的局面
        s0 = use & valid[:, 0]
        if s0.any():
            a_u, q_u, v_u, uu = adv[s0], q[s0], valid[s0], u[s0]
            best = np.where(v_u, q_u, -np.inf).argmax(1)
            # 拆半选优的遗憾：仅对满长度（所有 k 均有限）的样本算拆半
            regret = []
            if k_exp is None:
                h = uu.shape[2] // 2
                for x, y in (((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))) if h >= 1 else ()):
                    qa = np.where(v_u, uu[:, :, x].mean(2), -np.inf)
                    qb = np.where(v_u, uu[:, :, y].mean(2), 0.0)
                    pick = qa.argmax(1)
                    regret.append(qb[np.arange(len(pick)), pick] - qb[:, 0])
            else:
                ke_s0 = k_exp[s0]
                for row_i in range(len(uu)):
                    vc = np.flatnonzero(v_u[row_i])
                    kmin = int(ke_s0[row_i, vc].min())
                    h = kmin // 2
                    if h >= 1:
                        for x, y in ((slice(0, h), slice(h, 2 * h)), (slice(h, 2 * h), slice(0, h))):
                            qa = np.full(C, -np.inf)
                            qb = np.zeros(C)
                            qa[vc] = uu[row_i, vc, x].mean(1)
                            qb[vc] = uu[row_i, vc, y].mean(1)
                            regret.append(float(qb[int(qa.argmax())] - qb[0]))
            stats |= {
                "cands_mean": float(v_u.sum(1).mean()),
                "adv_abs_mean": float(np.abs(a_u[v_u]).mean()),  # 原始效用单位
                "top_adv_mean": float(a_u[:, 0].mean()),  # 首选相对于策略平均的优势（无选择偏差）
                "top_not_best": float((best != 0).mean()),  # 含推演噪声
                "split_regret": float(np.mean(regret)) if regret else float("nan"),
            }
    b["roll_mask"], b["roll_cand"], b["roll_adv"], b["roll_w"], b["roll_logp_old"] = roll_mask, roll_cand, roll_adv, roll_w, roll_lp
    return stats


def compare_gae(b: dict, raw: torch.Tensor, scale: float) -> dict:
    """推演过的局面上，同一个动作（学习者实际打出、且在候选里）的两种优势估计：GAE 的原始优势 vs 推演优势（原始效用单位）。"""
    if "roll_mask" not in b:
        return {}
    rows = torch.nonzero(b["roll_mask"]).squeeze(1)
    if not len(rows):
        return {}
    act = b["action"][rows]
    hit = (b["roll_cand"][rows] == act[:, None]) & (b["roll_w"][rows] > 0)
    has = hit.any(1)
    r = ((b["roll_adv"][rows] * hit).sum(1) * scale)[has].double().cpu().numpy()
    g = raw[rows][has].double().cpu().numpy()
    a = act[has].cpu().numpy()
    out = {}
    for name, ids in ACTION_GROUPS.items():
        m = np.isin(a, np.asarray(list(ids)))
        if not m.any():
            continue
        gg, rr = g[m], r[m]
        d = gg - rr
        out[name] = {"n": int(m.sum()), "g": float(gg.sum()), "r": float(rr.sum()), "gg": float((gg * gg).sum()),
                     "rr": float((rr * rr).sum()), "gr": float((gg * rr).sum()), "d": float(d.sum()), "dd": float((d * d).sum())}
    return out


def summarize_compare(sums: dict) -> dict:
    """compare_gae 的累计量（可以是多次迭代相加）→ {类别: {n, gae_mean, roll_mean, diff, diff_se, corr}}。"""
    out = {}
    for name, s in sums.items():
        n = s["n"]
        if n < 2:
            continue
        diff = s["d"] / n
        var_d = max(s["dd"] / n - diff * diff, 0.0) * n / (n - 1)
        mg, mr = s["g"] / n, s["r"] / n
        cov = s["gr"] / n - mg * mr
        vg, vr = s["gg"] / n - mg * mg, s["rr"] / n - mr * mr
        out[name] = {"n": n, "gae_mean": mg, "roll_mean": mr, "diff": diff, "diff_se": (var_d / n) ** 0.5,
                     "corr": cov / (vg * vr) ** 0.5 if vg > 0 and vr > 0 else float("nan")}
    return out
