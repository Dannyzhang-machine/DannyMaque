"""人类牌谱轨迹缓存：在线重训场况模型时混入人类数据，防止 critic 只记住最近几轮自对弈。

v4 观测编码是整个系统的 CPU 瓶颈（每个决策点约 1.5 ms），所以人类数据只编码一次、存到磁盘：

    python -m mjselfplay.human_replay build --out runs/human_replay --games 100000      # 服务器上执行一次

- 来源是场况模型训练用的同一份预处理数据（utils/value/data 的 train 划分）与同一套标签（attach_td），
  所以缓存里的样本与 V_g / V_h 离线训练时完全相同；valid/test 不进缓存。
- 单位是整条轨迹（一场牌局里随机一局 × 随机一个座位），每场只取一条：V_g 的 TD(λ) 需要同一轨迹的连续决策点，
  一场只取一条是 value_v1 失败（同一场的样本靠分数记住牌局）之后定下的防相关做法。
- 每个分片约 shard_samples 个样本，torch.save 的字典（观测 float16）。每个样本约 75 KB，10 万场约 100 GB。

训练时 `HumanReplay` 在内存里保留 pool_shards 个分片，每次重训换掉最旧的一个，从池中随机抽整条轨迹组成小批。
"""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from . import import_deps

import_deps()
from mjvalue.data import StreamLoader, ValueData  # noqa: E402

# 在线重训需要的字段（forward_td / forward_sv / td_loss / sv_loss / lambda_targets / 监控）
KEYS = ("obs", "oracle", "tokens", "n_tokens", "mask", "action", "kan_select", "glob", "grp_start", "end_target",
        "step", "traj_len", "outcome", "at_turn", "shanten", "deal_in")
HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent


def pad_tokens(parts: list[torch.Tensor]) -> list[torch.Tensor]:
    """事件 token [B, L, 8] 按批补零到同一长度（n_tokens 指出有效长度）。"""
    L = max(int(t.shape[1]) for t in parts)
    return [t if t.shape[1] == L else torch.nn.functional.pad(t, (0, 0, 0, L - t.shape[1])) for t in parts]


def concat(batches: list[dict]) -> dict:
    out = {}
    for k in batches[0]:
        parts = [b[k] for b in batches]
        out[k] = torch.cat(pad_tokens(parts) if k == "tokens" else parts)
    out["traj"] = torch.cumsum((out["step"] == 0).long(), 0) - 1
    return out


def trajectory_spans(step: torch.Tensor) -> np.ndarray:
    """[(起点, 长度)]：step 归零处开始新轨迹。"""
    starts = torch.nonzero(step == 0).squeeze(1).cpu().numpy()
    ends = np.append(starts[1:], int(step.shape[0]))
    return np.stack([starts, ends - starts], 1)


def build(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = ValueData(args.data, args.grp_data, device)
    if data.labels.grp_logp_all is None:
        raise SystemExit("缺少 labels_v2.npz（与 V_g 训练相同的前提）")
    train = data.split("train")
    rng = np.random.default_rng(args.seed)
    n = min(args.games, len(train))
    pick = np.sort(rng.choice(len(train), size=n, replace=False))
    index = train.subset(pick)
    loader = StreamLoader(index, data.labels, k_per_seat=0, batch_size=args.batch, threads=args.threads, seed=args.seed,
                          train=False, with_tokens=True, with_oracle=True, trajectory=True, kyoku_per_game=1,
                          seats_per_kyoku=1)
    args.out.mkdir(parents=True, exist_ok=True)
    pending, n_pending, shard, total, t0 = [], 0, 0, 0, time.time()

    def flush():
        nonlocal pending, n_pending, shard
        if not pending:
            return
        part = concat(pending)
        torch.save(part, args.out / f"shard_{shard:05d}.pt")
        shard += 1
        pending, n_pending = [], 0

    for b in loader:
        keep = {k: b[k].cpu() for k in KEYS}
        pending.append(keep)
        n_pending += int(keep["action"].shape[0])
        total += int(keep["action"].shape[0])
        if n_pending >= args.shard_samples:
            flush()
            dt = time.time() - t0
            print(f"分片 {shard}  样本 {total:,}  {total / dt:,.0f} 样本/秒", flush=True)
    flush()
    loader.close()
    size = sum(p.stat().st_size for p in args.out.glob("shard_*.pt"))
    meta = {"games": int(n), "samples": total, "shards": shard, "bytes": size, "seed": args.seed,
            "data": str(args.data), "split": "train", "kyoku_per_game": 1, "seats_per_kyoku": 1,
            "labels": data.manifest.get("labels_v2"), "keys": list(KEYS), "seconds": time.time() - t0}
    (args.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"完成：{n:,} 场 → {total:,} 个样本、{shard} 个分片、{size / 2**30:.1f} GB，用时 {time.time() - t0:.0f} 秒")


class HumanReplay:
    """磁盘上的轨迹分片 → 内存池 → 随机整条轨迹的小批。"""

    def __init__(self, root: Path, pool_shards: int, seed: int, max_shards: int = 0):
        self.root = Path(root)
        self.files = sorted(self.root.glob("shard_*.pt"))
        if max_shards > 0:
            if len(self.files) < max_shards:
                raise FileNotFoundError(f"{self.root} 只有 {len(self.files)} 个分片，配置要求前 {max_shards} 个")
            self.files = self.files[:max_shards]
        if not self.files:
            raise FileNotFoundError(f"{self.root} 里没有人类轨迹分片：先运行 python -m mjselfplay.human_replay build")
        self.rng = random.Random(seed)
        self.pool: list[tuple[Path, dict, np.ndarray]] = []
        self.pool_shards = max(1, min(pool_shards, len(self.files)))
        for f in self.rng.sample(self.files, self.pool_shards):
            self.pool.append(self._load(f))

    @staticmethod
    def _load(f: Path):
        d = torch.load(f, map_location="cpu", weights_only=True)
        return f, d, trajectory_spans(d["step"])

    def rotate(self):
        """换掉最旧的分片（每次重训一次；分片比池大时才有意义）。"""
        if len(self.files) <= self.pool_shards:
            return
        loaded = {f for f, _, _ in self.pool}
        fresh = [f for f in self.files if f not in loaded]
        self.pool.pop(0)
        self.pool.append(self._load(self.rng.choice(fresh)))

    def batch(self, n_samples: int) -> dict:
        """从池中随机抽整条轨迹，凑满约 n_samples 个样本（CPU 张量）。"""
        _, d, spans = self.pool[self.rng.randrange(len(self.pool))]
        order = np.random.default_rng(self.rng.getrandbits(32)).permutation(len(spans))
        idx, total = [], 0
        for j in order:
            s, length = spans[j]
            idx.append(np.arange(s, s + length))
            total += int(length)
            if total >= n_samples:
                break
        sel = torch.from_numpy(np.concatenate(idx))
        out = {k: d[k][sel] for k in KEYS}
        out["traj"] = torch.cumsum((out["step"] == 0).long(), 0) - 1
        return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="从预处理数据编码人类轨迹到磁盘（只做一次）")
    b.add_argument("--data", type=Path, default=REPO / "utils" / "value" / "data")
    b.add_argument("--grp-data", type=Path, default=REPO / "utils" / "grp" / "data" / "grp_v1.npz")
    b.add_argument("--out", type=Path, default=HERE / "runs" / "human_replay")
    b.add_argument("--games", type=int, default=100000)
    b.add_argument("--shard-samples", type=int, default=32768)
    b.add_argument("--batch", type=int, default=1024)
    b.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    b.add_argument("--seed", type=int, default=20261018)
    args = parser.parse_args(argv)
    if args.cmd == "build":
        build(args)


if __name__ == "__main__":
    main()
