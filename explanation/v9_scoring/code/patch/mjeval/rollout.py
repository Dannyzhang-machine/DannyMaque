"""分歧点推演（系统测试 Q3、Q4、Q5，见 docs/design/system-test-202610.md）。

读 `mjeval.decisions summarize` 选出的局面（rollout_positions.npz）。每个局面、每个候选动作推演 K 次到本局结束
（`libriichi.arena.KyokuSim`：决策点之前按原牌谱回放，决策点执行候选动作，未见牌按种子重洗，之后四个座位由原来那局的
引擎贪心打完本局）。同一局面的各候选用同一组 K 个种子（公共随机数）。

价值 = 本局结束后决策者的期望效用：半庄没结束时是下一局开始时 GRP 的 Φ，结束时是真实名次的效用。
与强化学习每局的信号同一口径。

    python -m mjeval.rollout --probe runs/campaign/probe --config configs/eval/campaign_probe.json --device cuda:0 --shard 0/2

结果按块写 rollout/part_*.npz（续跑跳过已有的块），时间到（--hours）就停。
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from mjselfplay import import_deps, load_libriichi

import_deps()
from mjgrp.extract import extract_text, ranks_from_scores  # noqa: E402
from mjgrp.model import PERMUTATIONS  # noqa: E402
from mjselfplay.labels import grp_log_probs, load_grp  # noqa: E402

from .config import SYMMETRIC, resolve_path, resolve_spec  # noqa: E402

LENGTH = 8  # 半庄


class GameCache:
    def __init__(self, games: list[dict], size: int = 512):
        self.games, self.size = games, size
        self.cache: dict[int, tuple[list[str], np.ndarray]] = {}

    def get(self, g: int) -> tuple[list[str], np.ndarray]:
        if g not in self.cache:
            if len(self.cache) >= self.size:
                self.cache.pop(next(iter(self.cache)))
            with gzip.open(self.games[g]["path"], "rt", encoding="utf-8") as f:
                text = f.read()
            lines = [ln for ln in text.split("\n") if ln.strip()]
            self.cache[g] = (lines, extract_text(text).boundaries.astype(np.int64))
        return self.cache[g]


def kyoku_lines(lines: list[str], event_idx: int) -> list[str]:
    """从决策点所在局的 start_kyoku 到 event_idx（含）的事件行。"""
    start = event_idx
    while start >= 0 and '"start_kyoku"' not in lines[start]:
        start -= 1
    if start < 0:
        raise ValueError("找不到 start_kyoku")
    return lines[start:event_idx + 1]


def next_boundary(row: np.ndarray, out) -> tuple[np.ndarray | None, np.ndarray | None]:
    """本局开始时的边界行 [局序, 本场, 供托, 点数/100 ×4] 与推演结果 → (下一局开始的边界行, None)
    或 (None, 终局点数)。规则与 libriichi arena/game.rs 相同（天凤半庄）。"""
    _, scores, kyotaku, has_hora, can_renchan, abortive, _ = out
    kyoku, honba = int(row[0]), int(row[1])
    scores = np.array(scores, dtype=np.int64)
    in_renchan = False
    ended = bool((scores < 0).any())
    if not ended:
        if abortive:
            honba += 1
        elif not can_renchan:
            kyoku += 1
            honba = 0 if has_hora else honba + 1
        else:
            oya = kyoku % 4
            top = int(np.argmax(scores))  # 同分取座位小的（与 game.rs 的 min_by_key 一致）
            if kyoku >= LENGTH - 1 and scores[oya] >= 30000 and top == oya:
                ended = True
            else:
                in_renchan = True
                honba += 1
        if not ended and (kyoku >= LENGTH + 4 or (kyoku >= LENGTH and not in_renchan and (scores >= 30000).any())):
            ended = True
    if ended:
        final = scores.copy()
        if kyotaku > 0:
            final[int(np.argmax(final))] += kyotaku * 1000
        return None, final
    return np.array([kyoku, honba, kyotaku, *(scores // 100)], dtype=np.int64), None


class Valuer:
    """推演结果 → 决策者的期望效用（GRP 或终局名次）。"""

    def __init__(self, grp_path: str, utility, device):
        self.grp = load_grp(grp_path, device)
        self.device = device
        self.u = np.asarray(utility, dtype=np.float64)
        self.perm = np.asarray(PERMUTATIONS, dtype=np.int64)  # [24, 4]：排列下各座位的名次

    def values(self, items: list[tuple[np.ndarray, int, int, tuple]]) -> np.ndarray:
        """items：(该场的边界 [R,7], 局序号 kyoku（边界下标）, 决策者座位, 推演输出)。"""
        out = np.full(len(items), np.nan)
        seqs, where = [], []
        for i, (bnd, k, seat, res) in enumerate(items):
            if res[0]:
                continue
            nxt, final = next_boundary(bnd[k], res)
            if final is not None:
                out[i] = self.u[ranks_from_scores(final.tolist())[seat]]
            else:
                seqs.append(np.concatenate([bnd[:k + 1], nxt[None]], 0))
                where.append((i, seat))
        batch_size = 512
        for start in range(0, len(seqs), batch_size):
            end = start + batch_size
            lps = grp_log_probs(self.grp, seqs[start:end], self.device)
            for lp, (i, seat) in zip(lps, where[start:end]):
                p = np.exp(lp[-1].astype(np.float64))
                out[i] = float(p @ self.u[self.perm[:, seat]])
        return out

    def values_ranks(self, items: list[tuple[np.ndarray, int, int, tuple]]) -> tuple[np.ndarray, np.ndarray]:
        """v9: same values as values() (same arithmetic), plus the decision maker's rank distribution [n, 4]
        (NaN for failed jobs). Utility is linear in it, so any other scoring vector can be applied afterwards."""
        out = np.full(len(items), np.nan)
        ranks = np.full((len(items), 4), np.nan)
        seqs, where = [], []
        for i, (bnd, k, seat, res) in enumerate(items):
            if res[0]:
                continue
            nxt, final = next_boundary(bnd[k], res)
            if final is not None:
                r = ranks_from_scores(final.tolist())[seat]
                out[i] = self.u[r]
                ranks[i] = 0.0
                ranks[i, r] = 1.0
            else:
                seqs.append(np.concatenate([bnd[:k + 1], nxt[None]], 0))
                where.append((i, seat))
        batch_size = 512
        for start in range(0, len(seqs), batch_size):
            end = start + batch_size
            lps = grp_log_probs(self.grp, seqs[start:end], self.device)
            for lp, (i, seat) in zip(lps, where[start:end]):
                p = np.exp(lp[-1].astype(np.float64))
                out[i] = float(p @ self.u[self.perm[:, seat]])
                ranks[i] = np.bincount(self.perm[:, seat], weights=p, minlength=4)
        return out, ranks


def run(probe: Path, cfg: dict, *, device: str, shard: tuple[int, int], hours: float, max_chunks: int = 0):
    rcfg = cfg["rollout"]
    pos = dict(np.load(probe / "rollout_positions.npz"))
    games = json.loads((probe / "games.json").read_text(encoding="utf-8"))
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    if dev.type == "cuda":
        torch.cuda.set_device(dev)
    from mjselfplay.evaluate import make_engine  # noqa: PLC0415

    lib = load_libriichi()
    if not hasattr(lib.arena, "KyokuSim"):
        raise ImportError("libriichi 没有 arena.KyokuSim：需要仓库里的补丁版（bash scripts/build_libriichi.sh）")
    sim = lib.arena.KyokuSim()
    specs = cfg["engines"]
    engines: dict = {}
    valuer = Valuer(resolve_path(cfg["decisions"]["grp"]), cfg.get("utility_values", SYMMETRIC), dev)
    K, per = int(rcfg["k"]), int(rcfg["chunk_positions"])
    cache = GameCache(games)
    n = len(pos["row"])
    chunks = [c for c in range(0, n, per) if (c // per) % shard[1] == shard[0]]
    out_dir = probe / "rollout"
    out_dir.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + hours * 3600
    done = 0
    for c in chunks:
        path = out_dir / f"part_{c // per:05d}.npz"
        if path.exists():
            continue
        if time.time() > deadline or (max_chunks and done >= max_chunks):
            break
        t0 = time.time()
        idx = np.arange(c, min(n, c + per))
        jobs, meta = [], []
        names: list[str] = []
        for j in idx:
            g = int(pos["game"][j])
            lines, bnd = cache.get(g)
            kl = kyoku_lines(lines, int(pos["event_idx"][j]))
            seats = games[g]["seats"]
            for s in seats:
                if s not in names:
                    names.append(s)
            eidx = [names.index(s) for s in seats]
            for ci, a in enumerate(pos["cand"][j]):
                if a < 0:
                    continue
                for k in range(K):
                    seed = (int(pos["row"][j]) * 1_000_003 + k * 7919 + int(rcfg.get("seed", 0))) % (1 << 63)
                    jobs.append((kl, int(pos["seat"][j]), int(a), seed, eidx))
                    meta.append((j - c, ci, k, bnd, int(pos["kyoku"][j]), int(pos["seat"][j])))
        for s in names:
            if s not in engines:
                engines[s] = make_engine(resolve_spec(specs[s]), dev, s, temperature=0.0)
        res = sim.run([engines[s] for s in names], jobs)
        vals = valuer.values([(m[3], m[4], m[5], r) for m, r in zip(meta, res)])
        u = np.full((len(idx), pos["cand"].shape[1], K), np.nan, dtype=np.float32)
        steps = np.zeros(len(idx), dtype=np.float32)
        errors = []
        for (jj, ci, k, *_), v, r in zip(meta, vals, res):
            u[jj, ci, k] = v
            steps[jj] += r[6]
            if r[0]:
                errors.append(r[0])
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, pos=idx, u=u, steps=steps / np.maximum(1, (pos["cand"][idx] >= 0).sum(1) * K),
                            errors=np.array(errors[:50], dtype="U300"), n_errors=len(errors), n_jobs=len(jobs),
                            sec=time.time() - t0)
        tmp.replace(path)
        done += 1
        print(f"[推演] 块 {c // per}：{len(idx)} 个局面、{len(jobs)} 次推演，失败 {len(errors)}，"
              f"{time.time() - t0:.0f} 秒" + (f"；例：{errors[0]}" if errors else ""), flush=True)


def load_results(probe: Path) -> dict:
    pos = dict(np.load(probe / "rollout_positions.npz"))
    parts = sorted((probe / "rollout").glob("part_*.npz"))
    n, c = pos["cand"].shape
    u = None
    have = np.zeros(n, dtype=bool)
    errors, n_err, n_jobs, sec = [], 0, 0, 0.0
    for p in parts:
        with np.load(p) as z:
            if u is None:
                u = np.full((n, c, z["u"].shape[2]), np.nan, dtype=np.float32)
            u[z["pos"]] = z["u"]
            have[z["pos"]] = True
            errors += list(z["errors"])
            n_err += int(z["n_errors"])
            n_jobs += int(z["n_jobs"])
            sec += float(z["sec"])
    return {"pos": pos, "u": u, "have": have, "errors": errors, "n_errors": n_err, "n_jobs": n_jobs, "sec": sec}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", type=Path, required=True)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--max-chunks", type=int, default=0, help="最多跑这么多块（测试用）")
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    i, k = (int(x) for x in args.shard.split("/"))
    hours = args.hours if args.hours is not None else float(cfg["rollout"].get("hours", 14))
    run(args.probe, cfg, device=args.device, shard=(i, k), hours=hours, max_chunks=args.max_chunks)


if __name__ == "__main__":
    main()
