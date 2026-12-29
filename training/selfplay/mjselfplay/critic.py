"""场况模型在线重训：critic 跟着学习者一起更新，否则优势会一直按"人类这样打下去"的价值来分配。

每次迭代 PPO 之后，把这一批自对弈轨迹（已经编码好、带对手手牌）交给后台线程，在第二张卡上：

1. V_g：与离线训练相同的 TD(λ)（mjvalue.td）。局边界用冻结 GRP 的下一局 Φ，最后一局用真实名次；目标网络是 EMA。
2. V_h：回归当前 V_g 的 EMA（mjvalue.selfview.sv_loss，含猜手牌头），保持 E[V_g | h] 的关系，运气/实力分解继续成立。

自对弈数据每个样本只用一次；按 human_fraction 混入磁盘缓存的人类轨迹（mjselfplay.human_replay），
防止 critic 只记住最近几轮的牌局，也防止它忘掉人类数据上学到的局面价值。
自对弈不需要额外的 CPU 编码：用的就是 PPO 那一批的观测，所以重训只吃 GPU。

主线程在下一次迭代给优势打分之前 `sync()`：等后台线程结束，把 V_g 的 EMA 与 V_h 的权重拷进对局卡上的推理副本。
"""

from __future__ import annotations

import copy
import threading
import time
from pathlib import Path

import numpy as np
import torch

from . import import_deps
from .engines import CUDA_GRAPH_LOCK, cuda_work
from .settlement import SYM_RANK, TABLE_SETTLEMENT_DIM

import_deps()
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402
from mjvalue.selfview import DEFAULT_SV_WEIGHTS, forward_sv, sv_loss, teacher_targets  # noqa: E402
from mjvalue.td import DEFAULT_TD_WEIGHTS, forward_td, lambda_targets, td_loss  # noqa: E402
from mjvalue.common import param_groups  # noqa: E402

from .human_replay import HumanReplay, KEYS, trajectory_spans  # noqa: E402

DEFAULT_CRITIC = {
    "refresh": True,
    "device": "cuda:1",  # 没有第二张卡时退回对局卡
    "lr": 3e-5,
    "weight_decay": 0.05,
    "betas": [0.9, 0.98],
    "grad_clip": 1.0,
    "lam": 0.8,  # V_g 的 TD(λ)，与离线训练相同
    "ema_decay": 0.999,
    "batch": 448,  # 与离线训练 V_g / V_h 相同（3090 Ti 上实测放得下）
    "human_dir": "runs/human_replay",
    "human_fraction": 0.25,  # 每步样本里人类数据的比例（按步数交替）
    # 每次迭代随机取多少比例的自对弈轨迹（一局 × 一个座位）重训：同一场相邻几局高度相关，取三成左右信息损失不大，
    # 又能让重训比"对局 + 编码"快，不拖住迭代；日志里"主线程空等"持续大于 0 时再调小
    "selfplay_fraction": 0.35,
    "pool_shards": 4,  # 内存里同时保留的人类分片数：每片约 32768 个样本、2.4 GB
    # 只用编号最小的前几个分片（0 = 全部）。rl_v5 两台对比：4080 只拷了前 8 个分片，3090 也只用这 8 个，两边的人类数据相同
    "human_max_shards": 0,
    "td_weights": dict(DEFAULT_TD_WEIGHTS),
    "sv_weights": dict(DEFAULT_SV_WEIGHTS),
    # rl_v6：V_g / V_h 的分数头 TD(λ) 权重（仅当模型 score_head=True 且批内有 score_end 时生效）
    "score_weight": 0.25,
    # rl_v6：ppo.critic="vg" 时可关掉 V_h 在线重训省下 GPU1 算力
    "train_vh": True,
}


def _load_value(path: Path, kind: str, device) -> tuple[ValueModel, dict]:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != kind:
        raise ValueError(f"{path} 不是 {kind}（kind={ck.get('kind')}）")
    model = ValueModel(ValueConfig(**ck["config"])).to(device)
    model.load_state_dict(ck["model"])
    return model, ck


def _pick_trajectories(step: torch.Tensor, keep_fraction: float, rng: np.random.Generator) -> torch.Tensor:
    """随机保留 keep_fraction 的整条轨迹，返回保留样本的下标（轨迹内顺序不变）。"""
    spans = trajectory_spans(step)
    if keep_fraction < 1.0:
        spans = spans[rng.random(len(spans)) < keep_fraction]
    if not len(spans):
        return torch.zeros(0, dtype=torch.long)
    return torch.from_numpy(np.concatenate([np.arange(s, s + n) for s, n in spans]))


def _chunks_by_trajectory(step: torch.Tensor, size: int):
    """按整条轨迹切块，每块约 size 个样本（lambda_targets 要求轨迹在块内完整、连续）。返回每块的下标张量。"""
    spans = trajectory_spans(step)
    idx, n = [], 0
    for s, length in spans:
        if n and n + length > size:
            yield torch.from_numpy(np.concatenate(idx))
            idx, n = [], 0
        idx.append(np.arange(s, s + length))
        n += int(length)
    if n:
        yield torch.from_numpy(np.concatenate(idx))


class OnlineCritics:
    def __init__(self, vg_path: Path, vh_path: Path, cfg: dict, seed: int, base: Path, fallback_device):
        self.cfg = cfg
        dev = torch.device(cfg["device"])
        if dev.type == "cuda" and dev.index is not None and dev.index >= torch.cuda.device_count():
            dev = fallback_device
        self.device = dev
        self.vg, ck_g = _load_value(vg_path, "global_vg", dev)
        self.vh, ck_h = (_load_value(vh_path, "selfview_vh", dev)
                         if vh_path is not None and cfg.get("train_vh", True) else (None, {}))
        self.meta = {"vg": {k: ck_g.get(k) for k in ("config", "labels", "data_schema_version")},
                     "vh": {k: ck_h.get(k) for k in ("config", "labels", "data_schema_version")}}
        self.vg_ema = copy.deepcopy(self.vg).eval()
        for p in self.vg_ema.parameters():
            p.requires_grad_(False)
        fused = dev.type == "cuda"
        self.opt_g = torch.optim.AdamW(param_groups(self.vg, cfg["weight_decay"]), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                       fused=fused)
        self.opt_h = (torch.optim.AdamW(param_groups(self.vh, cfg["weight_decay"]), lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                        fused=fused) if self.vh is not None else None)
        self.autocast = torch.bfloat16 if dev.type == "cuda" and torch.cuda.is_bf16_supported() else None
        human_dir = Path(cfg["human_dir"])
        human_dir = human_dir if human_dir.is_absolute() else (base / human_dir).resolve()
        self.human = HumanReplay(human_dir, int(cfg["pool_shards"]), seed,
                                 max_shards=int(cfg["human_max_shards"])) if cfg["human_fraction"] > 0 else None
        self.thread: threading.Thread | None = None
        self.error: BaseException | None = None
        self.last_stats: dict = {}
        self.updates = 0
        self.oom = {"retried": 0, "skipped": 0}  # 本批重训里显存不足后重试成功 / 跳过的步数
        self.rng = np.random.default_rng(seed)
        self.wait_seconds = 0.0

    # ---------- 后台训练 ----------
    def submit(self, b: dict):
        """把一批自对弈轨迹交给后台线程。先按 selfplay_fraction 抽轨迹、复制成一份紧凑的小批（约原来的三分之一），
        这样主线程可以立刻释放整批数据，内存里不会同时压着两次迭代的观测。"""
        self.sync_wait()
        sel = _pick_trajectories(b["step"].cpu(), float(self.cfg["selfplay_fraction"]), self.rng)
        extra_keys = ("vg_v_logits", "vg_q_logits", "vg_v_score", "vg_q_score", "w_table", "w_self", "score_end")
        part = {k: b[k].index_select(0, sel.to(b[k].device)) for k in KEYS + extra_keys if k in b}
        self.error = None
        self.thread = threading.Thread(target=self._run, args=(part,), daemon=True)
        self.thread.start()

    def _to(self, c: dict) -> dict:
        return {k: v.to(self.device, non_blocking=True) for k, v in c.items()}

    def _default_w_table(self, n: int, sdim: int) -> torch.Tensor:
        sym = torch.as_tensor(SYM_RANK, dtype=torch.float32, device=self.device)
        if sdim == TABLE_SETTLEMENT_DIM:
            return sym.repeat(4)[None, :].expand(n, -1).contiguous()
        if sdim == 5:
            return sym[None, :].expand(n, -1).contiguous()
        return torch.zeros((n, sdim), dtype=torch.float32, device=self.device)

    def _forward_model(self, model: ValueModel, c: dict, *, is_global: bool) -> dict:
        sdim = int(getattr(model.cfg, "settlement_dim", 0))
        if sdim <= 0:
            return forward_td(model, c, self.autocast) if is_global else forward_sv(model, c, self.autocast)
        w = c.get("w_table")
        if w is None:
            w = self._default_w_table(c["obs"].shape[0], sdim)
        with torch.autocast(self.device.type, dtype=self.autocast, enabled=self.autocast is not None):
            return model(c["obs"], c["action"], c["kan_select"], c.get("tokens"), c.get("n_tokens"),
                         oracle=c.get("oracle") if is_global else None, glob=c.get("glob"),
                         grp_start=c.get("grp_start"), w=w)

    def _step(self, c: dict, acc: dict, tag: str):
        # 对局线程录 CUDA Graph 时会登记本卡的默认随机数发生器，录制期间别的线程再用它（V_g / V_h 训练时的 dropout）
        # 就报 "Offset increment outside graph capture encountered unexpectedly"（rl_v5 3090 第 1 段）。
        # 每一步拿着录制锁，重训的一步与录制错开；对局线程只在第一次遇到某个批大小时录制，平时重放不拿锁
        with CUDA_GRAPH_LOCK, cuda_work(self.device):
            try:
                self._update(c, acc, tag)
                return
            except torch.OutOfMemoryError:
                pass  # 出了 except 再清缓存：异常的回溯还引用着这一步的张量
            # 显存不足（rl_v5 4080：16 GB 的第二张卡上同时有重训、对局与推演引擎、打分，报错时 PyTorch 手里还有约 1 GB
            # 缓存着没用，但凑不出连续的 100 MB）：清掉缓存重试一次，还不够就跳过这一批。V_g 已经走了一步、V_h 才报错时，
            # 重试会让 V_g 在这一批上多走一步，偶尔一次无妨。拿着录制锁，清缓存时没有别的线程在录 CUDA Graph
            self._release()
            try:
                self._update(c, acc, tag)
                self.oom["retried"] += 1
                return
            except torch.OutOfMemoryError:
                pass
            self._release()
            self.oom["skipped"] += 1

    def _release(self):
        for m in (self.vg, self.vh):
            if m is not None:
                m.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

    def _update(self, c: dict, acc: dict, tag: str):
        lam = float(self.cfg["lam"])
        score_w = float(self.cfg.get("score_weight", 0.0))
        train_vh = bool(self.cfg.get("train_vh", True))
        vg_has_score = bool(getattr(self.vg.cfg, "score_head", False))
        out = self._forward_model(self.vg, c, is_global=True)
        with torch.no_grad():
            # 目标网络（V_g 的 EMA）的输出既是 TD 自举目标，也是 V_h 的老师。自对弈批在打分时已经用推理副本
            # （= 上次同步时的 EMA）算过，直接复用；人类批现算一次
            if "vg_v_logits" in c and (not vg_has_score or "vg_v_score" in c):
                teacher = {"v_logits": c["vg_v_logits"].float(), "q_logits": c["vg_q_logits"].float()}
                if "vg_v_score" in c:
                    teacher["v_score"] = c["vg_v_score"].float()
                    teacher["q_score"] = c["vg_q_score"].float()
            else:
                if int(getattr(self.vg_ema.cfg, "settlement_dim", 0)) > 0 or vg_has_score:
                    t_out = self._forward_model(self.vg_ema, c, is_global=True)
                    teacher = {"v_logits": t_out["v_logits"].float(), "q_logits": t_out["q_logits"].float()}
                    if "v_score" in t_out:
                        teacher["v_score"] = t_out["v_score"].float()
                        teacher["q_score"] = t_out["q_score"].float()
                else:
                    teacher = teacher_targets(self.vg_ema, c, self.autocast)
            y = lambda_targets(torch.softmax(teacher["v_logits"], -1), c["end_target"], c["step"], c["traj_len"], lam)
            y_score = None
            if vg_has_score and score_w > 0.0 and "score_end" in c and "v_score" in teacher:
                y_score = lambda_targets(teacher["v_score"], c["score_end"], c["step"], c["traj_len"], lam)
        if y_score is not None:
            try:
                loss_g, st_g = td_loss(out, c, y, self.vg.perm_utility_self, self.cfg["td_weights"],
                                       v_score_target=y_score, score_weight=score_w)
            except TypeError:
                loss_g, st_g = td_loss(out, c, y, self.vg.perm_utility_self, self.cfg["td_weights"])
                v_s_loss = torch.nn.functional.smooth_l1_loss(out["v_score"].float(), y_score)
                q_s_loss = torch.nn.functional.smooth_l1_loss(out["q_score"].float(), y_score)
                loss_g = loss_g + score_w * (v_s_loss + float(self.cfg["td_weights"].get("q", 1.0)) * q_s_loss)
        else:
            loss_g, st_g = td_loss(out, c, y, self.vg.perm_utility_self, self.cfg["td_weights"])
        self.opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        torch.nn.utils.clip_grad_norm_(self.vg.parameters(), self.cfg["grad_clip"])
        self.opt_g.step()
        with torch.no_grad():
            d = float(self.cfg["ema_decay"])
            for pt, po in zip(self.vg_ema.parameters(), self.vg.parameters()):
                pt.lerp_(po, 1.0 - d)
            for bt, bo in zip(self.vg_ema.buffers(), self.vg.buffers()):
                bt.copy_(bo)
        vh_kl_sum = torch.zeros((), device=self.device)
        if train_vh and self.vh is not None:
            out_h = self._forward_model(self.vh, c, is_global=False)
            vh_has_score = bool(getattr(self.vh.cfg, "score_head", False))
            if vh_has_score and score_w > 0.0 and "v_score" in teacher:
                try:
                    loss_h, st_h = sv_loss(out_h, c, teacher, self.vh.perm_utility_self, self.cfg["sv_weights"],
                                           v_score_target=teacher["v_score"],
                                           q_score_target=teacher.get("q_score"),
                                           score_weight=score_w)
                except TypeError:
                    loss_h, st_h = sv_loss(out_h, c, teacher, self.vh.perm_utility_self, self.cfg["sv_weights"])
                    v_sh = torch.nn.functional.smooth_l1_loss(out_h["v_score"].float(), teacher["v_score"])
                    q_sh = torch.nn.functional.smooth_l1_loss(out_h["q_score"].float(), teacher.get("q_score", teacher["v_score"]))
                    loss_h = loss_h + score_w * (v_sh + float(self.cfg["sv_weights"].get("q", 1.0)) * q_sh)
            else:
                loss_h, st_h = sv_loss(out_h, c, teacher, self.vh.perm_utility_self, self.cfg["sv_weights"])
            self.opt_h.zero_grad(set_to_none=True)
            loss_h.backward()
            torch.nn.utils.clip_grad_norm_(self.vh.parameters(), self.cfg["grad_clip"])
            self.opt_h.step()
            vh_kl_sum = st_h[0]
        a = acc.setdefault(tag, torch.zeros(4, device=self.device))
        # [V_g 对 TD 目标的 KL, V_g 效用 MSE, V_h 对 V_g 的 KL, 样本数]
        a += torch.stack([st_g[1], st_g[3], vh_kl_sum, st_g[5]]).detach()

    def _run(self, part: dict):
        try:
            t0 = time.time()
            self.vg.train()
            if self.vh is not None:
                self.vh.train()
            acc: dict = {}
            frac = float(self.cfg["human_fraction"])
            batch = int(self.cfg["batch"])
            if self.human is not None:
                self.human.rotate()
            self.oom = {"retried": 0, "skipped": 0}
            # 先把各个流上缓存着没用的显存还给驱动（录图预热、对局引擎、主线程打分留下的），重训从尽量多的空余显存开始
            with CUDA_GRAPH_LOCK:
                self._release()
            debt = 0.0
            steps = 0
            step_cpu = part["step"].cpu()
            for sel in _chunks_by_trajectory(step_cpu, batch):
                c = {k: v[sel.to(v.device)] for k, v in part.items()}
                self._step(self._to(c), acc, "selfplay")
                steps += 1
                if self.human is not None:
                    debt += frac / max(1e-6, 1.0 - frac)
                    while debt >= 1.0:
                        self._step(self._to(self.human.batch(batch)), acc, "human")
                        steps += 1
                        debt -= 1.0
            if self.oom["skipped"] > max(2, 0.1 * steps):
                raise RuntimeError(f"场况模型重训显存不足：{steps} 批里跳过 {self.oom['skipped']} 批"
                                   f"（重试成功 {self.oom['retried']} 批）。调小 critic.batch 或把 critic.device 换到空一些的卡")
            self.vg.eval()
            if self.vh is not None:
                self.vh.eval()
            stats = {}
            for tag, a in acc.items():
                s = a.tolist()
                n = max(s[3], 1.0)
                stats[tag] = {"vg_td_kl": s[0] / n, "vg_u_mse": s[1] / n, "vh_kl": s[2] / n, "samples": int(s[3])}
            stats["oom_retried"], stats["oom_skipped"] = self.oom["retried"], self.oom["skipped"]
            stats["seconds"] = time.time() - t0
            stats["samples_per_sec"] = sum(v["samples"] for v in stats.values() if isinstance(v, dict)) / stats["seconds"]
            self.last_stats = stats
            self.updates += 1
        except BaseException as error:  # noqa: BLE001 传给主线程
            self.error = error

    def sync_wait(self):
        if self.thread is not None:
            t0 = time.time()
            self.thread.join()
            self.wait_seconds = time.time() - t0  # 主线程为等重训空等的时间：持续大于 0 说明重训拖慢了迭代
            self.thread = None
        if self.error is not None:
            raise RuntimeError("场况模型在线重训出错") from self.error

    @torch.no_grad()
    def sync(self, vg_infer: ValueModel, vh_infer: ValueModel | None) -> dict:
        """等后台线程结束，把最新 critic 拷进推理副本；返回这次重训的统计。"""
        self.sync_wait()
        self.last_stats["main_wait_seconds"] = self.wait_seconds
        if self.updates:
            vg_infer.load_state_dict(self.vg_ema.state_dict())
            if self.vh is not None and vh_infer is not None:
                vh_infer.load_state_dict(self.vh.state_dict())
        return self.last_stats

    # ---------- 存取 ----------
    def state_dict(self) -> dict:
        self.sync_wait()
        out = {"vg": self.vg.state_dict(), "vg_ema": self.vg_ema.state_dict(),
               "opt_g": self.opt_g.state_dict(), "updates": self.updates}
        if self.vh is not None and self.opt_h is not None:
            out["vh"] = self.vh.state_dict()
            out["opt_h"] = self.opt_h.state_dict()
        return out

    def load_state_dict(self, d: dict):
        self.vg.load_state_dict(d["vg"])
        self.vg_ema.load_state_dict(d["vg_ema"])
        self.opt_g.load_state_dict(d["opt_g"])
        if self.vh is not None and "vh" in d:
            self.vh.load_state_dict(d["vh"])
            self.opt_h.load_state_dict(d["opt_h"])
        self.updates = d["updates"]

    def save_snapshot(self, out_dir: Path, iteration: int, save):
        """与离线 checkpoint 相同的格式（kind 不变），可以直接给 BC / 评估 / 软件加载。"""
        self.sync_wait()
        out_dir.mkdir(parents=True, exist_ok=True)
        save({"model": self.vg_ema.state_dict(), "config": self.meta["vg"]["config"], "kind": "global_vg",
              "labels": self.meta["vg"]["labels"], "data_schema_version": self.meta["vg"]["data_schema_version"],
              "rl_iteration": iteration}, out_dir / f"vg_it{iteration:05d}.pt")
        if self.vh is not None:
            save({"model": self.vh.state_dict(), "config": self.meta["vh"]["config"], "kind": "selfview_vh",
                  "labels": self.meta["vh"]["labels"], "data_schema_version": self.meta["vh"]["data_schema_version"],
                  "rl_iteration": iteration}, out_dir / f"vh_it{iteration:05d}.pt")
