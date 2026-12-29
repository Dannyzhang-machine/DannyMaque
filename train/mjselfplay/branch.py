"""训练内的分叉推演（rl_v3）：有争议的局面上，每个候选动作从这一手起推演到本局结束，直接比较候选的价值。

系统测试（docs/design/system-test-202610.md）的结论：每局一个结果的策略梯度信号太弱（真实价值差 0.001–0.007，
单局结果标准差 0.19），critic 在动作层面也不够准（V_g 与推演的相关 0.44）。推演用公共随机数比较同一局面的几个候选，
摸牌运气大部分抵消，而且只推演到本局结束（之后用 GRP），噪声比整局结果小得多。

1. 选局面（select_positions）：学习者这一批的决策点里，当前策略（T=1）次选概率 ≥ p_min 的局面为"不确定"；
   max_cands 为 null 时保留所有达到阈值的动作，单独标记抽查局面和额外探索动作。旧配置仍可复现；
2. 推演（Brancher.run）：libriichi.arena.KyokuSim，决策点之前按原牌谱回放，决策点执行候选动作，未见牌按种子重洗，
   四家手牌保持真实；之后四个座位都贪心打完本局：学习者座位用当前权重，其余座位用这局原来的对手（自对弈为当前权重）。
   同一局面的各候选用同一组 k 个种子。价值 = 本局结束后决策者的期望效用（下一局开始时 GRP 的 Φ；半庄结束时为真实名次），
   与强化学习每局最后一手的信号同一口径（mjeval.rollout.Valuer）；
3. 优势（branch_targets）：Q̂(c) = k 次平均，基线 = 当前策略在候选上重新归一后的加权平均，Â(c) = Q̂(c) − 基线。
   损失见 ppo.ppo_loss：对全部候选求 Σ_c π_old(c)·截断比率·Â(c)，梯度等于 ∇ Σ_c π(c)·Â(c)，
   比只用采样到的那一个动作信息多得多（有争议局面按 T=1 采样多半抽到首选）。

四家手牌是真实的，所以单个局面的 Q̂ 是"看得见手牌"的价值；但局面本身是按真实分布抽到的，按局面平均后的策略梯度无偏，
策略学到的是对隐藏信息求期望后的选择。这和 V_g 作为 critic 用特权观测是同一个道理。
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import replace

import numpy as np
import torch

from . import import_deps, load_libriichi, trace

import_deps()
from mjgrp.extract import extract_text  # noqa: E402

DEFAULT_BRANCH = {
    "enabled": False,
    "result_only": False,
    "adv_scale": 0.1,
    "control_fraction": 0.05,
    "explore_fraction": 0.05,
    "max_positions": 8192,
    "p_min": 0.05,  # 候选动作的最低概率（当前策略，T=1）；次选达到它的局面才算不确定
    "max_cands": 3,
    "k": 4,  # 每个候选的推演次数（公共随机数）。总预算固定时 k 小、局面多，覆盖更广，梯度噪声相同
    "budget_jobs": 48000,  # 每次迭代最多推演多少次（局面数 × 候选数 × k）
    "max_seconds": 180.0,  # 每次迭代推演的时间上限，到时不再派新块（已派出的块做完）
    "threads_per_device": 2,  # 每张卡几个推演线程（各自一套引擎；一个线程等模型时另一个用 CPU 编码）
    "process_per_device": False,
    "group_by_opponent": False,
    "process_rayon_threads": 6,
    "process_graph_max_batch": 256,
    "process_device_weights": [],
    "fp32_guard_margin": 0.0,
    "jobs_per_call": 2048,  # 一次 KyokuSim.run 的推演数：越大每一步送给模型的批越大，内存也越多
    "weight": 1.0,  # 推演项相对于 PPO 项的权重（两者的优势用同一个尺度，见 branch_targets）
    "gae_on_uncertain": False,  # 不确定但没抽到推演的局面是否仍用 GAE 的策略梯度（False：只计 KL）
    # 推演过的局面上 PPO 项（GAE）的权重。0（rl_v3）：只用推演项；rl_v4 取 0.5、推演项 weight 也取 0.5，两种估计取平均
    "gae_weight_on_rolled": 0.0,
    # 选局面的抽样权重："1-p"：按 1 − 首选概率（越不确定越容易抽到）；"uniform"：不确定的局面等概率（Q 的测试集要有代表性）；
    # "stakes"（rl_v5b）：1 − 首选概率，再乘高风险系数——自己第 stakes_turn 巡以后、向听 ≤ stakes_shanten 的局面乘 stakes_boost。
    # 推演的信噪比与候选的真实差距平方成正比，系统测试 Q3 显示 rl_v1 的收益几乎全在这类局面。
    # 只用自己看得见的量（巡目、自己的向听、策略概率）挑：按隐藏信息挑会改变"同一观测下手牌的分布"，推演项就有偏
    "weighting": "1-p",
    "stakes_turn": 12,
    "stakes_shanten": 1,
    "stakes_boost": 8.0,
    # 推演时间占整次迭代的比例上限（0 = 只按 max_seconds）：本次迭代推演之前已用的时间为 T 时，推演最多 T·f/(1−f) 秒。
    # 吞吐变了（CUDA Graph、每次迭代的局数）也能保持同样的算力占比
    "time_frac": 0.0,
    "seed": 0,
    "record_ranks": False,  # v9：每次续打顺带记录决策者的名次分布（只记录，不参与训练）
}

# 动作编号（Mortal v4 的 46 个动作）→ 类别，用于按动作类别比较 GAE 与推演
ACTION_GROUPS = {"discard": range(0, 37), "riichi": [37], "chi": [38, 39, 40], "pon": [41], "kan": [42], "agari": [43],
                 "ryukyoku": [44], "pass": [45]}


def select_positions(b: dict, cfg: dict, rng: np.random.Generator) -> dict:
    """→ {"rows": 批里的下标 [P], "cand": 候选动作 [P, C]（-1 填充）, "n_uncertain": 不确定局面数}。

    要求 b 里有 top_a / top_p（labels.attach_model_outputs(top_k=...)）。只有一个合法动作的局面不选。
    """
    if cfg.get("result_only") or cfg.get("max_cands") is None:
        return select_result_positions(b, cfg, rng)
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
    # 加权不放回抽样（Efraimidis–Spirakis：key = u^(1/w)，取最大的若干个）
    weighting = cfg.get("weighting", "1-p")
    if weighting not in ("1-p", "uniform", "stakes"):
        raise ValueError(f"branch.weighting 应为 1-p / uniform / stakes（是 {weighting}）")
    w = np.clip(1.0 - top_p[rows, 0], 1e-6, None) if weighting != "uniform" else np.ones(len(rows))
    if weighting == "stakes":
        late = ((b["at_turn"][rows].cpu().numpy() >= int(cfg["stakes_turn"]))
                & (b["shanten"][rows].cpu().numpy() <= int(cfg["stakes_shanten"])))
        w = w * np.where(late, float(cfg["stakes_boost"]), 1.0)
        out["n_stakes"] = int(late.sum())
    key = np.log(rng.random(len(rows))) / w
    order = rows[np.argsort(-key)]
    n_c = ok[order].sum(1)
    cum = np.cumsum(n_c * int(cfg["k"]))
    take = order[cum <= int(cfg["budget_jobs"])]
    cand = np.where(ok[take], top_a[take, :C], -1).astype(np.int64)
    out |= {"rows": take, "cand": cand}
    return out


def select_result_positions(b, cfg, rng):
    """Visible-information-only stratified roots; all candidates use the same fixed K.
    The branch objective averages the sampled roots. KL averages natural rollout roots.
    Without a cap all qualifying actions are retained, and audits are recorded separately.
    The fixed-width path below is for reproducing the earlier V9 experiments.
    """
    if cfg.get("max_cands") is None:
        from .branch_selection import select_training
        return select_training(b, cfg, rng)
    a = b["top_a"].cpu().numpy()
    p = b["top_p"].cpu().numpy()
    mask = b["mask"].cpu().numpy().astype(bool)
    keep = mask.sum(1) > 1
    p_min = float(cfg["p_min"])
    uncertain = keep & (p[:, 1] >= p_min)
    C = int(cfg["max_cands"])
    assert C >= 2 and a.shape[1] == mask.shape[1]
    legal = np.take_along_axis(mask, a[:, :C], axis=1)
    active = legal.copy()
    if C >= 3:
        active[:, 2:] &= p[:, 2:C] >= p_min
    explore = float(cfg["explore_fraction"])
    u_idx = np.flatnonzero(uncertain)
    c_idx = np.flatnonzero(keep & ~uncertain)
    weighting = cfg.get("weighting", "uniform")
    if weighting not in ("1-p", "uniform", "stakes"):
        raise ValueError(f"branch.weighting 应为 1-p / uniform / stakes（是 {weighting}）")
    if len(u_idx):
        if weighting == "uniform":
            u_order = rng.permutation(u_idx)
        else:
            w = np.clip(1.0 - p[u_idx, 0], 1e-6, None)
            if weighting == "stakes":
                late = ((b["at_turn"][u_idx].cpu().numpy() >= int(cfg["stakes_turn"]))
                        & (b["shanten"][u_idx].cpu().numpy() <= int(cfg["stakes_shanten"])))
                w = w * np.where(late, float(cfg["stakes_boost"]), 1.0)
            key = np.log(rng.random(len(u_idx))) / w
            u_order = u_idx[np.argsort(-key)]
    else:
        u_order = u_idx
    c_order = rng.permutation(c_idx)
    max_pos = min(int(cfg["max_positions"]), len(u_order) + len(c_order))
    nc_target = min(int(round(max_pos * float(cfg["control_fraction"]))), len(c_order))
    nu_target = min(max_pos - nc_target, len(u_order))
    nc_target = min(max_pos - nu_target, len(c_order))
    pool = np.concatenate([u_order[:nu_target], c_order[:nc_target]])
    rng.shuffle(pool)
    cand = np.where(active[pool], a[pool, :C], -1)
    if C >= 3 and explore > 0:
        for j in np.flatnonzero(rng.random(len(pool)) < explore):
            if cand[j, C - 1] < 0:
                used = cand[j, :C - 1]
                other = np.setdiff1d(np.flatnonzero(mask[pool[j]]), used[used >= 0])
                if len(other):
                    cand[j, C - 1] = rng.choice(other)
    n_c = (cand >= 0).sum(1)
    cum = np.cumsum(n_c * int(cfg["k"]))
    take = cum <= int(cfg["budget_jobs"])
    rows = pool[take]
    cand = cand[take]
    nc = int((~uncertain[rows]).sum())
    return {"n_uncertain": int(uncertain.sum()), "uncertain": uncertain, "rows": rows,
            "cand": cand.astype(np.int64), "control_selected": nc}


def kyoku_lines(lines: list[str], event_idx: int) -> list[str]:
    """从决策点所在局的 start_kyoku 到 event_idx（含）的事件行（同 mjeval.rollout）。"""
    start = event_idx
    while start >= 0 and '"start_kyoku"' not in lines[start]:
        start -= 1
    if start < 0:
        raise ValueError("找不到 start_kyoku")
    return lines[start:event_idx + 1]



def opponent_batches(opponents, batch_size, workers):
    """Keep similar engines in a batch, preserving coarse sampling order under the time limit."""
    wave_size = batch_size * workers * 4
    for start in range(0, len(opponents), wave_size):
        indices = np.arange(start, min(start + wave_size, len(opponents)))
        order = indices[np.argsort(opponents[indices], kind="stable")]
        for offset in range(0, len(order), batch_size):
            yield order[offset:offset + batch_size]

class Brancher:
    """推演线程与它们的引擎。每个线程一套引擎实例（同一个实例不能被两个线程同时用）、一个 KyokuSim、一个 GRP 估值器。

    learners：{设备: 学习者权重}（与对局线程共用同一份权重，PPO 原地更新后仍然有效）；league：取对手的贪心引擎。
    """

    def __init__(self, cfg: dict, grp_path, learners: dict, league, utility, slot_base: int = 1000):
        from mjeval.rollout import Valuer  # noqa: PLC0415

        from .engines import PolicyEngine  # noqa: PLC0415

        lib = load_libriichi()
        if not hasattr(lib.arena, "KyokuSim"):
            raise ImportError("libriichi 没有 arena.KyokuSim：需要仓库里的补丁版（bash scripts/build_libriichi.sh）")
        self.cfg, self.league = cfg, league
        devices = list(learners)
        n = max(1, int(cfg["threads_per_device"])) * len(devices)
        self.workers = []
        for t in range(n):
            d = devices[t % len(devices)]
            self.workers.append({
                "device": d, "slot": slot_base + t, "sim": lib.arena.KyokuSim(),
                "learner": PolicyEngine(learners[d], d, name="branch_learner", temperature=0.0),
                "valuer": Valuer(grp_path, utility, d),
            })

    def _opponent(self, w: dict, spec):
        if spec.kind == "self":
            return w["learner"]
        return self.league.engine(replace(spec, temperature=0.0, epsilon=0.0), w["device"], slot=w["slot"])

    def run(self, logs: list, log_specs: list, b: dict, sel: dict, iteration: int, max_seconds: float | None = None) -> dict:
        """→ {"u": [P, C, k] 推演价值（失败为 NaN、没来得及推演的也是 NaN）, "jobs", "errors", "error_examples", "seconds", "done"}。

        max_seconds：这次的时间上限（默认 cfg["max_seconds"]）。到时不再派新块；选中的局面按抽样顺序派，先做完的是优先的。"""
        cfg = self.cfg
        K = int(cfg["k"])
        rows, cand = sel["rows"], sel["cand"]
        P, C = cand.shape
        u = np.full((P, C, K), np.nan, dtype=np.float32)
        info = {"u": u, "jobs": 0, "errors": 0, "error_examples": [], "seconds": 0.0, "done": 0}
        if cfg.get("record_ranks"):  # v9: decision maker's rank distribution per rollout (record only)
            info["ranks"] = np.full((P, C, K, 4), np.nan, dtype=np.float32)
            info["steps"] = np.full((P, C, K), -1, dtype=np.int32)  # v9: rollout length per job (record only)
        if not P:
            return info
        t0 = time.time()
        game = b["game_ref"][rows].cpu().numpy()
        seat = b["seat"][rows].cpu().numpy()
        kyoku = b["kyoku"][rows].cpu().numpy()
        event = b["event_idx"][rows].cpu().numpy()
        texts: dict[int, tuple[list[str], np.ndarray]] = {}
        for g in np.unique(game):
            text = logs[g].text()
            texts[int(g)] = ([ln for ln in text.split("\n") if ln.strip()], extract_text(text).boundaries.astype(np.int64))
        per = int(cfg.get("_positions_per_call") or max(1, int(cfg["jobs_per_call"]) // max(1, int((cand >= 0).sum(1).mean() * K))))
        root_ids = np.asarray(sel.get("root_ids", np.arange(P)), dtype=np.int64)
        todo: queue.SimpleQueue = queue.SimpleQueue()
        if cfg.get("group_by_opponent", False):
            opponents = np.asarray([log_specs[int(g)].name for g in game])
            for batch in opponent_batches(opponents, per, len(self.workers)):
                todo.put(batch)
        else:
            for s in range(0, P, per):
                todo.put(np.arange(s, min(P, s + per)))
        deadline = t0 + float(cfg["max_seconds"] if max_seconds is None else max_seconds)
        lock = threading.Lock()
        errors: list[BaseException] = []
        base = (int(cfg["seed"]) * 1_000_003 + iteration * 7_919) % (1 << 61)

        def work(w: dict):
            while not errors and time.time() < deadline:
                try:
                    idx = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    self._chunk(w, idx, logs, log_specs, texts, game, seat, kyoku, event, cand, K, base, root_ids, u, info, lock)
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
        info["seconds"] = time.time() - t0
        return info

    def _chunk(self, w, idx, logs, log_specs, texts, game, seat, kyoku, event, cand, K, base, root_ids, u, info, lock):
        engines = [w["learner"]]
        index: dict[str, int] = {}
        jobs, meta = [], []
        for j in idx:
            g = int(game[j])
            lines, _ = texts[g]
            kl = kyoku_lines(lines, int(event[j]))
            spec = log_specs[g]
            if spec.kind == "self":
                eidx = [0, 0, 0, 0]
            else:
                if spec.name not in index:
                    index[spec.name] = len(engines)
                    engines.append(self._opponent(w, spec))
                learner_seats = set(logs[g].learner_seats)
                eidx = [0 if s in learner_seats else index[spec.name] for s in range(4)]
            for ci, a in enumerate(cand[j]):
                if a < 0:
                    continue
                for k in range(K):
                    # 公共随机数：同一局面、同一个 k，各候选用同一个种子
                    sd = (base + (int(root_ids[j]) + 1) * 1_000_003 + k * 104_729) % (1 << 63)
                    jobs.append((kl, int(seat[j]), int(a), sd, eidx))
                    meta.append((j, ci, k))
        tr = trace.current()
        with tr.span("branch.sim_run", jobs=len(jobs)):
            for engine in engines:
                engine.branch_actions_only = True
            res = w["sim"].run(engines, jobs)
        items = [(texts[int(game[j])][1], int(kyoku[j]), int(seat[j]), r) for (j, _, _), r in zip(meta, res)]
        with tr.span("branch.grp_value", jobs=len(jobs)):
            from .engines import cuda_work
            with cuda_work(w["device"]):
                if "ranks" in info:
                    vals, rks = w["valuer"].values_ranks(items)
                else:
                    vals, rks = w["valuer"].values(items), None
        bad = [r[0] for r in res if r[0]]
        with lock:
            for (j, ci, k), v in zip(meta, vals):
                u[j, ci, k] = v
            if rks is not None:
                for (j, ci, k), rk in zip(meta, rks):
                    info["ranks"][j, ci, k] = rk
            if "steps" in info:
                for (j, ci, k), r in zip(meta, res):
                    info["steps"][j, ci, k] = int(r[6])
            info["jobs"] += len(jobs)
            info["errors"] += len(bad)
            info["done"] += len(idx)
            if bad and len(info["error_examples"]) < 5:
                info["error_examples"].append(bad[0][:300])


def branch_targets(b: dict, sel: dict, res: dict, scale: float) -> dict:
    """推演结果 → 批上的推演项（ppo.ppo_loss 读取），返回统计量。

    - roll_mask [n]：这个决策点用推演项；roll_cand / roll_adv / roll_w / roll_logp_old [n, C]：候选、优势（除以 scale）、
      π_old(c)（T=1，未归一）、log π_old(c)；无效候选的 roll_w = 0。
    - 一个候选的 k 次推演有任何一次失败就丢掉这个候选；有效候选少于 2 个的局面不用推演项。
    - scale：GAE 原始优势的标准差（PPO 项按它标准化）。两种优势估计的是同一个量（这一手相对于策略平均的价值），
      用同一个尺度，两项就是同一个目标的两种估计。
    """
    device = b["action"].device
    n = b["action"].shape[0]
    rows, cand, u = sel["rows"], sel["cand"], res["u"]
    C = cand.shape[1] if cand.ndim == 2 else 1
    roll_mask = torch.zeros(n, dtype=torch.bool, device=device)
    roll_cand = torch.zeros(n, C, dtype=torch.long, device=device)
    roll_adv = torch.zeros(n, C, device=device)
    roll_w = torch.zeros(n, C, device=device)
    roll_lp = torch.zeros(n, C, device=device)
    stats = {"positions": 0}
    if len(rows):
        q = u.mean(2)  # 任何一次失败（NaN）都让这个候选变成 NaN
        valid = np.isfinite(q) & (cand >= 0)
        use = (valid.sum(1) >= 2) & ~np.asarray(sel.get("audit", False))
        top_a = b["top_a"][rows].cpu().numpy()
        top_p = b["top_p"][rows].cpu().numpy()
        # 探索动作可来自任意合法位置，按动作 ID 对齐旧策略概率。
        match = top_a[:, None, :] == cand[:, :, None]
        assert np.all(match.sum(2)[valid] == 1), "candidate mapping failed"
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
        assert np.isfinite(adv[valid]).all()
        stats = {"positions": int(use.sum())}
        # 监控只看首选（候选第 0 个）推演成功的局面
        s0 = use & valid[:, 0]
        if s0.any():
            a_u, q_u, v_u, uu = adv[s0], q[s0], valid[s0], u[s0]
            best = np.where(v_u, q_u, -np.inf).argmax(1)
            # 拆半选优的遗憾：一半推演选出最好的候选、另一半评它比首选好多少（没有选择偏差）
            h = uu.shape[2] // 2
            regret = []
            for x, y in (((slice(0, h), slice(h, None)), (slice(h, None), slice(0, h))) if h >= 1 else ()):
                qa = np.where(v_u, uu[:, :, x].mean(2), -np.inf)
                qb = np.where(v_u, uu[:, :, y].mean(2), 0.0)
                pick = qa.argmax(1)
                regret.append(qb[np.arange(len(pick)), pick] - qb[:, 0])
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
    """推演过的局面上，同一个动作（学习者实际打出、且在候选里）的两种优势估计：GAE 的原始优势 vs 推演优势（原始效用单位）。

    两者估计的是同一个量（这一手相对于策略平均的价值）。推演不经过 critic；GAE 的局内信号来自 V_g。按动作类别累计充分统计量
    （n、两者的和、平方和、乘积和、差的和与平方和），跨迭代直接相加就能算均值差、标准误和相关：某类动作上均值差显著不为零，
    说明两种信号在这类动作上系统性地不一致（GAE 的 critic 偏差，或推演里贪心续打与实战的差别）。
    → {类别: {n, g, r, gg, rr, gr, d, dd}}，没有样本的类别不列。
    """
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
