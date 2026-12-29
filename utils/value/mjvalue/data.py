"""样本流：Rust 多线程回放 → numpy → 后台线程拷到 GPU → 在 GPU 上查表附加半庄级标签。

每个样本来自某场牌局 g、某个座位 s、第 k 局里的一个决策点。Rust 只给出局内信息
（观测、合法掩码、动作、事件 token、当前窗口放铳、本局结果类别）；下列标签在 GPU 上按 (g, k, s) 查表：

- perm：最终四家名次排列（24 类），座位换成相对座位（0=自己，1=下家，2=对家，3=上家）
- dphi[4]：本局 ΔΦ = Φ(下一局开始) − Φ(本局开始)，相对座位；最后一局用真实效用 U 代替 Φ(下一局)
- dscore[4]：本局点数变化（含立直棒），单位 10000 点，相对座位
- phi_now[4]：本局开始时 GRP 的 Φ（评估时作为基线；不作为模型输入）

v2 全局场况模型（轨迹模式，`attach_td`）另附加：
- grp_start[24]：本局开始时冻结 GRP 的排列对数概率（相对座位排列），作为 V_g 输出的起点
- end_target[24]：TD 的局终标签，下一局开始时 GRP 的排列分布（相对座位）；半庄最后一局为真实排列的 one-hot
- glob[10]：本局开始时的精确局况（局序 /8、本场 /10、供托 /4、四家点数 /10 万（相对座位）、亲家相对座位 one-hot 3 维）
"""

from __future__ import annotations

import json
import queue
import threading
from pathlib import Path

import numpy as np
import torch

from . import DATA_SCHEMA_VERSION, import_mjgrp, load_ext

import_mjgrp()
from mjgrp.model import PERM_UTILITY, ranks_to_perm_index  # noqa: E402

SPLIT_NAMES = ("train", "valid_select", "valid_calib", "test")
UTILITY_BY_RANK = torch.tensor([1.0, 1.0 / 3.0, -1.0 / 3.0, -1.0])


def _relative_perm_table() -> np.ndarray:
    """table[s, k_rel] = k_abs：自己坐在绝对座位 s 时，相对座位排列 k_rel 对应的绝对座位排列。"""
    from mjgrp.model import PERMUTATIONS  # noqa: PLC0415

    index = {p: i for i, p in enumerate(PERMUTATIONS)}
    table = np.zeros((4, 24), dtype=np.int64)
    for s in range(4):
        for k_rel, rel_ranks in enumerate(PERMUTATIONS):
            abs_ranks = [0] * 4
            for j in range(4):
                abs_ranks[(s + j) % 4] = rel_ranks[j]
            table[s, k_rel] = index[tuple(abs_ranks)]
    return table


class LabelTable:
    """GRP 数据（边界、名次、终局点数）+ Φ，整个放到设备上，按 (game_ref, kyoku, seat) gather。"""

    def __init__(self, grp_npz: Path, labels_npz: Path, device: torch.device):
        with np.load(grp_npz) as npz:
            offsets = npz["offsets"].astype(np.int64)
            boundaries = npz["boundaries"].astype(np.int32)
            rank = npz["rank"].astype(np.int64)
            final_scores = npz["final_scores"].astype(np.int64)
            platform = npz["platform"].astype(np.int64)
        with np.load(labels_npz) as npz:
            if int(npz["schema_version"]) != DATA_SCHEMA_VERSION:
                raise ValueError("labels_v1.npz schema 不一致，请重新预处理")
            phi = npz["phi"].astype(np.float32)
            eval_rows = npz["grp_eval_rows"].astype(np.int64)
            eval_logp = npz["grp_eval_logp"]
        if phi.shape[0] != boundaries.shape[0]:
            raise ValueError("labels_v1.npz 与 grp_v1.npz 的边界数不一致：Φ 标签不是由这份 GRP 数据生成的")
        self.device = device
        self.offsets = torch.from_numpy(offsets).to(device)
        self.round_idx = torch.from_numpy(boundaries[:, 0]).to(device)
        self.scores = torch.from_numpy(boundaries[:, 3:7].astype(np.int64) * 100).to(device)
        self.rank = torch.from_numpy(rank).to(device)
        self.final_scores = torch.from_numpy(final_scores).to(device)
        self.platform = torch.from_numpy(platform).to(device)
        self.phi = torch.from_numpy(phi).to(device)
        self.perm_utility = PERM_UTILITY.to(device)
        self.utility_by_rank = UTILITY_BY_RANK.to(device)
        # GRP 基线（只有非 train 划分）：边界行 → eval_logp 行号，-1 表示没有
        pos = np.full(phi.shape[0], -1, dtype=np.int64)
        pos[eval_rows] = np.arange(len(eval_rows))
        self.grp_pos = torch.from_numpy(pos).to(device)
        self.grp_logp = torch.from_numpy(eval_logp).to(device)
        self.rel_perm = torch.from_numpy(_relative_perm_table()).to(device)  # [4 座位, 24 相对排列] → 绝对排列
        self.honba = torch.from_numpy(boundaries[:, 1].astype(np.float32)).to(device)
        self.kyotaku = torch.from_numpy(boundaries[:, 2].astype(np.float32)).to(device)
        self.grp_logp_all = None
        v2 = Path(labels_npz).with_name("labels_v2.npz")
        if v2.exists():
            with np.load(v2) as npz:
                if int(npz["schema_version"]) != DATA_SCHEMA_VERSION or npz["grp_logp"].shape[0] != phi.shape[0]:
                    raise ValueError("labels_v2.npz 与 grp_v1.npz / labels_v1.npz 不一致，请用 --labels-only 重新生成")
                self.grp_logp_all = torch.from_numpy(npz["grp_logp"]).to(device)  # [边界数, 24] f16，绝对座位排列

    @classmethod
    def from_games(cls, boundaries: list[np.ndarray], rank: np.ndarray, final_scores: np.ndarray,
                   grp_logp: list[np.ndarray], device: torch.device, platform: int = 0) -> "LabelTable":
        """不经过预处理文件，直接由若干场牌局构造（自对弈牌谱用）。game_ref 为列表下标。

        boundaries[g] [局数, 7]（mjgrp 格式）、rank [G, 4]、final_scores [G, 4]、
        grp_logp[g] [局数, 24]（冻结 GRP 的校准对数概率，绝对座位排列）。
        """
        self = object.__new__(cls)
        lengths = np.array([len(b) for b in boundaries], dtype=np.int64)
        offsets = np.concatenate([[0], np.cumsum(lengths)])
        bnd = np.concatenate(boundaries).astype(np.int32)
        logp = torch.from_numpy(np.concatenate(grp_logp).astype(np.float32)).to(device)
        self.device = device
        self.offsets = torch.from_numpy(offsets).to(device)
        self.round_idx = torch.from_numpy(bnd[:, 0]).to(device)
        self.scores = torch.from_numpy(bnd[:, 3:7].astype(np.int64) * 100).to(device)
        self.rank = torch.from_numpy(np.asarray(rank, dtype=np.int64)).to(device)
        self.final_scores = torch.from_numpy(np.asarray(final_scores, dtype=np.int64)).to(device)
        self.platform = torch.full((len(boundaries),), platform, dtype=torch.long, device=device)
        self.perm_utility = PERM_UTILITY.to(device)
        self.utility_by_rank = UTILITY_BY_RANK.to(device)
        self.phi = logp.exp() @ self.perm_utility
        self.grp_pos = torch.full((len(bnd),), -1, dtype=torch.long, device=device)  # 没有“评估用 GRP 基线”
        self.grp_logp = None
        self.rel_perm = torch.from_numpy(_relative_perm_table()).to(device)
        self.honba = torch.from_numpy(bnd[:, 1].astype(np.float32)).to(device)
        self.kyotaku = torch.from_numpy(bnd[:, 2].astype(np.float32)).to(device)
        self.grp_logp_all = logp.half()
        return self

    @torch.no_grad()
    def attach(self, b: dict) -> dict:
        g, k, s = b["game_ref"], b["kyoku"], b["seat"]
        rel = (s[:, None] + torch.arange(4, device=self.device)[None, :]) % 4  # 相对座位 j → 绝对座位
        start = self.offsets[g]
        n_rounds = self.offsets[g + 1] - start
        if bool((b["n_kyoku"] != n_rounds).any()):
            raise RuntimeError("Rust 回放的局数与 grp_v1.npz 不一致：数据块与 GRP 数据不匹配")
        row = start + k
        last = (k + 1) == n_rounds
        nxt = torch.clamp(row + 1, max=self.phi.shape[0] - 1)
        rank_rel = self.rank[g].gather(1, rel)
        perm = ranks_to_perm_index(rank_rel)
        u_true_rel = self.perm_utility[perm]  # [B, 4]
        phi_now = self.phi[row].gather(1, rel)
        phi_next = torch.where(last[:, None], u_true_rel, self.phi[nxt].gather(1, rel))
        score_now = self.scores[row].gather(1, rel)
        score_next = torch.where(last[:, None], self.final_scores[g].gather(1, rel), self.scores[nxt].gather(1, rel))
        b["perm"] = perm
        b["u_true"] = u_true_rel[:, 0]
        b["phi_now"] = phi_now
        b["dphi"] = phi_next - phi_now
        b["dscore"] = (score_next - score_now).float() / 10000.0
        gp = self.grp_pos[row]
        if bool((gp >= 0).all()):
            b["grp_logp"] = self.grp_logp[gp].float().gather(1, self.rel_perm[s])  # 相对座位排列
        b["round_idx"] = self.round_idx[row].long()
        b["platform"] = self.platform[g]
        return b


    @torch.no_grad()
    def attach_td(self, b: dict) -> dict:
        """在 attach 的基础上附加 V_g 训练所需的 GRP 先验、局终标签与局况向量（见模块说明）。"""
        if self.grp_logp_all is None:
            raise FileNotFoundError("缺少 labels_v2.npz：python -m mjvalue.preprocess --grp-model ... --labels-only")
        b = self.attach(b)
        g, k, s = b["game_ref"], b["kyoku"], b["seat"]
        start = self.offsets[g]
        row = start + k
        last = (k + 1) == (self.offsets[g + 1] - start)
        nxt = torch.clamp(row + 1, max=self.grp_logp_all.shape[0] - 1)
        rel = self.rel_perm[s]  # [B, 24]：相对排列 → 绝对排列
        b["grp_start"] = self.grp_logp_all[row].float().gather(1, rel)
        end = self.grp_logp_all[nxt].float().gather(1, rel).exp()
        onehot = torch.nn.functional.one_hot(b["perm"], 24).float()
        b["end_target"] = torch.where(last[:, None], onehot, end / end.sum(-1, keepdim=True))
        seats = (s[:, None] + torch.arange(4, device=self.device)[None, :]) % 4
        scores = self.scores[row].gather(1, seats).float() / 100000.0
        oya_rel = (self.round_idx[row].long() % 4 - s) % 4  # 亲家相对座位（0 = 自己）
        b["glob"] = torch.cat([(self.round_idx[row].float() / 8.0)[:, None], (self.honba[row] / 10.0)[:, None],
                               (self.kyotaku[row] / 4.0)[:, None], scores,
                               torch.nn.functional.one_hot(oya_rel, 4)[:, 1:].float()], dim=1)
        b["is_last_kyoku"] = last
        return b


class SplitIndex:
    def __init__(self, data_dir: Path, split: str):
        path = data_dir / f"games_{split}.index.npz"
        with np.load(path) as npz:
            if int(npz["schema_version"]) != DATA_SCHEMA_VERSION:
                raise ValueError(f"{path} schema 不一致，请重新预处理")
            self.offsets = npz["offsets"].astype(np.uint64)
            self.lengths = npz["lengths"].astype(np.uint32)
            self.game_ref = npz["game_ref"].astype(np.uint32)
        self.blob = data_dir / f"games_{split}.bin"
        self.split = split

    def __len__(self):
        return len(self.game_ref)

    def subset(self, idx: np.ndarray) -> "SplitIndex":
        out = object.__new__(SplitIndex)
        out.offsets, out.lengths, out.game_ref = self.offsets[idx], self.lengths[idx], self.game_ref[idx]
        out.blob, out.split = self.blob, self.split
        return out

    def fold(self, fold: int | None, n_folds: int = 2) -> "SplitIndex":
        """交叉拟合：按牌局编号分折。fold=k 时训练集去掉第 k 折（之后用该模型给第 k 折算优势值）。"""
        if fold is None:
            return self
        keep = (self.game_ref.astype(np.int64) % n_folds) != fold
        return self.subset(np.flatnonzero(keep))

    def shard(self, rank: int, world: int) -> "SplitIndex":
        return self.subset(np.arange(rank, len(self), world))


class ValueData:
    def __init__(self, data_dir: Path, grp_npz: Path, device: torch.device):
        self.data_dir = Path(data_dir)
        manifest_path = self.data_dir / "value_v1.manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"缺少 {manifest_path}：先运行 python -m mjvalue.preprocess")
        self.manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.device = device
        self.labels = LabelTable(Path(grp_npz), self.data_dir / "labels_v1.npz", device)

    def split(self, name: str) -> SplitIndex:
        return SplitIndex(self.data_dir, name)


_KEYS_LONG = ("action", "seat", "kyoku", "n_kyoku", "outcome", "game_ref", "event_idx", "step", "traj_len")


def _to_torch(raw: dict) -> dict:
    out = {}
    if "obs_f16_bits" in raw:
        out["obs"] = torch.from_numpy(raw["obs_f16_bits"].view(np.float16))
    out["mask"] = torch.from_numpy(raw["mask"]).bool()
    if "oracle_f16_bits" in raw:
        out["oracle"] = torch.from_numpy(raw["oracle_f16_bits"].view(np.float16))
    if "traj" in raw:
        out["traj"] = torch.from_numpy(raw["traj"])
    if "tokens" in raw:
        out["tokens"] = torch.from_numpy(raw["tokens"])
    out["n_tokens"] = torch.from_numpy(raw["n_tokens"].astype(np.int64))
    for key in _KEYS_LONG:
        out[key] = torch.from_numpy(raw[key])
    out["kan_select"] = torch.from_numpy(raw["kan_select"]).bool()
    out["at_turn"] = torch.from_numpy(raw["at_turn"].astype(np.int64))
    out["shanten"] = torch.from_numpy(raw["shanten"].astype(np.int64))
    out["deal_in"] = torch.from_numpy(raw["deal_in"].astype(np.int64))
    return out


class StreamLoader:
    """Rust Stream 外面套一个预取线程：取批 → 锁页 → 用独立 CUDA 流异步拷到 GPU。"""

    def __init__(self, index: SplitIndex, labels: LabelTable, *, k_per_seat: int, batch_size: int, threads: int,
                 seed: int, train: bool, with_tokens: bool, reuse: int = 1, buffer_samples: int = 16384,
                 prefetch: int = 3, with_oracle: bool = False, trajectory: bool = False, kyoku_per_game: int = 1,
                 seats_per_kyoku: int = 1, td_labels: bool | None = None):
        """td_labels：是否附加 attach_td 的字段（GRP 先验、局况、局终标签）；默认与 trajectory 相同。"""
        ext = load_ext()
        self.labels = labels
        self.device = labels.device
        self.stream = ext.Stream(str(index.blob), index.offsets.tolist(), index.lengths.tolist(), index.game_ref.tolist(),
                                 k_per_seat=k_per_seat, batch_size=batch_size, threads=threads, seed=seed,
                                 shuffle=train, loop_forever=train, with_obs=True, with_tokens=with_tokens,
                                 buffer_samples=buffer_samples if train else batch_size, reuse=reuse if train else 1,
                                 with_oracle=with_oracle, trajectory=trajectory, kyoku_per_game=kyoku_per_game,
                                 seats_per_kyoku=seats_per_kyoku)
        self.trajectory = trajectory
        self.td_labels = trajectory if td_labels is None else td_labels
        self.queue: queue.Queue = queue.Queue(maxsize=prefetch)
        self.cuda = self.device.type == "cuda"
        self.copy_stream = torch.cuda.Stream(self.device) if self.cuda else None
        self.error: BaseException | None = None
        self.closed = False
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        try:
            while not self.closed:
                raw = self.stream.next_batch()
                if raw is None:
                    self.queue.put(None)
                    return
                batch = _to_torch(raw)
                if self.cuda:
                    with torch.cuda.stream(self.copy_stream):
                        batch = {k: v.pin_memory().to(self.device, non_blocking=True) for k, v in batch.items()}
                    self.copy_stream.synchronize()
                self.queue.put(batch)
        except BaseException as error:  # noqa: BLE001 传给主线程
            self.error = error
            self.queue.put(None)

    def __iter__(self):
        return self

    def __next__(self) -> dict:
        batch = self.queue.get()
        if batch is None:
            if self.error is not None:
                raise RuntimeError("样本流线程出错") from self.error
            raise StopIteration
        if self.cuda:
            current = torch.cuda.current_stream(self.device)
            for v in batch.values():
                v.record_stream(current)
        return self.labels.attach_td(batch) if self.td_labels else self.labels.attach(batch)

    def stats(self) -> dict:
        return dict(self.stream.stats())

    def close(self):
        # 预取线程可能正阻塞在 next_batch（持有 Stream 的可变借用），所以先清空队列等它自行退出，再关闭 Stream
        self.closed = True
        while self.thread.is_alive():
            try:
                self.queue.get(timeout=0.1)
            except queue.Empty:
                pass
        self.stream.close()
