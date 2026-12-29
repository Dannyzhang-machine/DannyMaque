"""决策层面的对比（系统测试 Q3、Q4、Q6，见 docs/design/system-test-202610.md）。

读一次评估（mjeval.run，keep_logs）保留的牌谱，取挑战者座位的全部决策点（不含杠选牌二段决策），在每个局面上算：

- 各出牌模型（π₀、rl_v1、rl_v2 的快照……）的对数概率，Mortal 的 Q 值；
- 候选动作：各模型的首选 + 牌谱里实际打的 + π₀ 的次选（最多 MAX_CAND 个）；
- 各场况模型（定版 V_g / V_h，rl_v2 在线重训后的 V_g / V_h……）给出的 V 与每个候选动作的 Q（期望效用）。

    python -m mjeval.decisions encode --eval runs/campaign/source --config configs/eval/campaign_probe.json --out runs/campaign/probe
    python -m mjeval.decisions summarize --out runs/campaign/probe

encode 按块写 decisions/chunk_*.npz（续跑跳过已有的块）；summarize 写 decisions.md / decisions.json，
并选出推演用的局面（rollout_positions.npz）：
- 分歧点：`rollout.compare` 里几个模型的首选不全相同；按类别分层，每类最多 `rollout.per_class` 个；
- 对照点：几个模型首选相同、合法动作 ≥ 2 的局面，候选 = 共同首选 + π₀ 的次选，抽 `rollout.control` 个。
"""

from __future__ import annotations

import argparse
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch

from mjselfplay import import_deps

import_deps()
from mjgrp.extract import extract_text  # noqa: E402
from mjselfplay.labels import grp_log_probs, load_grp  # noqa: E402
from mjvalue import load_ext  # noqa: E402
from mjvalue.data import LabelTable, _to_torch  # noqa: E402

from .config import resolve_path, resolve_spec  # noqa: E402
from .luck import load_value  # noqa: E402

MAX_CAND = 6
N_ACT = 46

# 决策类别（按两个候选动作的组合；单个局面的类别按"合法动作的种类"）
CLASSES = ["弃牌选择", "立直 / 默听", "鸣牌 / 不鸣", "鸣法选择", "杠 / 不杠", "和 / 不和", "九种九牌", "其他"]


def action_kind(a: int) -> str:
    if a < 37:
        return "discard"
    return {37: "riichi", 38: "chi", 39: "chi", 40: "chi", 41: "pon", 42: "kan", 43: "agari", 44: "ryukyoku",
            45: "pass"}[a]


def pair_class(a: int, b: int) -> str:
    ka, kb = sorted((action_kind(a), action_kind(b)))
    if ka == kb == "discard":
        return "弃牌选择"
    if "agari" in (ka, kb):
        return "和 / 不和"
    if "riichi" in (ka, kb):
        return "立直 / 默听"
    if "ryukyoku" in (ka, kb):
        return "九种九牌"
    if "kan" in (ka, kb):
        return "杠 / 不杠"
    calls = {"chi", "pon"}
    if ka in calls and kb in calls:
        return "鸣法选择"
    if (ka in calls) != (kb in calls):
        return "鸣牌 / 不鸣"
    return "其他"


def set_class(actions) -> str:
    """一组候选动作的类别：取第一个与其余不同的那一对（候选按首选模型的顺序排列）。"""
    acts = [int(a) for a in actions if a >= 0]
    for b in acts[1:]:
        if b != acts[0]:
            return pair_class(acts[0], b)
    return "其他"


# ---- 牌谱 ----

def list_games(eval_dir: Path, challengers: list[str] | None = None) -> list[dict]:
    """评估目录里保留了牌谱的局：{path, fmt, challenger, seat, seats, seed}。"""
    games = []
    for p in sorted((eval_dir / "parts").glob("*/*/*.json")):
        body = json.loads(p.read_text(encoding="utf-8"))
        if challengers and body["challenger"] not in challengers:
            continue
        for r in body["records"]:
            name = f"{body['fmt']}_{r['game_seed']}_{r['rotation']}_{body['challenger']}.json.gz"
            path = eval_dir / "logs" / body["fmt"] / name
            if path.exists():
                games.append({"path": str(path), "fmt": body["fmt"], "challenger": body["challenger"],
                              "seat": int(r["rotation"]), "seats": list(r["seats"]), "seed": int(r["game_seed"])})
    return games


def read_log(path: str) -> str:
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return f.read()


def riichi_others(lines: list[str], seat: int) -> np.ndarray:
    """每个事件下标处，本局里其他家已经立直成立的人数。"""
    out = np.zeros(len(lines), dtype=np.int8)
    n = 0
    for i, line in enumerate(lines):
        if '"start_kyoku"' in line:
            n = 0
        elif '"reach_accepted"' in line and json.loads(line)["actor"] != seat:
            n += 1
        out[i] = n
    return out


# ---- 模型 ----

class Models:
    def __init__(self, cfg: dict, device):
        from mjselfplay.engines import MortalOpponent, load_policy  # noqa: PLC0415

        self.device = device
        self.policies, self.mortals, self.critics = {}, {}, {}
        for name, spec in cfg["policies"].items():
            kind, path = resolve_spec(spec).split(":", 1)
            if kind == "policy":
                self.policies[name] = load_policy(Path(path), device)
            elif kind == "mortal":
                self.mortals[name] = MortalOpponent(Path(path), device, name=name, temperature=0.0)
            else:
                raise ValueError(f"未知模型类型 {spec}")
        for name, path in cfg["critics"].items():
            p = resolve_path(path)
            if p and Path(p).exists():
                self.critics[name] = load_value(p, device)
            else:
                print(f"[决策] 场况模型 {name} 不存在，跳过：{p}")
        self.grp = load_grp(resolve_path(cfg["grp"]), device)
        self.amp = device.type == "cuda"

    @torch.inference_mode()
    def policy_outputs(self, c: dict) -> dict:
        out = {}
        obs, mask = c["obs"].float(), c["mask"]
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
            for name, m in self.policies.items():
                lg = m(obs, mask, c["kan_select"]).float()
                out[name] = torch.log_softmax(lg.masked_fill(~mask, -torch.inf), -1)
            for name, m in self.mortals.items():
                out[name] = m._logits(obs, mask).float().masked_fill(~mask, -torch.inf)  # Q 值（首选 = 最大）
        return out

    @torch.inference_mode()
    def critic_outputs(self, c: dict, cand: torch.Tensor) -> dict:
        out = {}
        for name, m in self.critics.items():
            with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.amp):
                tiles, h = m.encode(c["obs"], c.get("tokens") if m.cfg.arch == "b1" else None,
                                    c.get("n_tokens") if m.cfg.arch == "b1" else None,
                                    c.get("oracle") if m.cfg.oracle_rows else None,
                                    c.get("glob") if m.cfg.glob_dim else None)
                v = m.v_head(h)[:, :24].float()
                q = m.q_from(tiles, h, cand.clamp(min=0))[..., :24].float()
            if m.cfg.grp_prior:
                v = v + c["grp_start"]
                q = q + c["grp_start"][:, None, :]
            uv = m.utility(m.calibrated(v, "v"))
            uq = m.utility(m.calibrated(q, "q")).masked_fill(cand < 0, float("nan"))
            out[name] = (uv, uq)
        return out


def candidates(logp: dict, compare: list[str], action: torch.Tensor, ref: str) -> torch.Tensor:
    """[B, MAX_CAND]：compare 里各模型的首选、实际动作、ref 的次选，去重，-1 填充。"""
    cols = [logp[n].argmax(-1) for n in compare]
    cols.append(action)
    second = logp[ref].topk(2, -1)
    cols.append(torch.where(torch.isfinite(second.values[:, 1]), second.indices[:, 1], -1))
    raw = torch.stack(cols, 1).cpu().numpy()
    out = np.full((raw.shape[0], MAX_CAND), -1, dtype=np.int64)
    for i, row in enumerate(raw):
        seen = []
        for a in row:
            if a >= 0 and a not in seen:
                seen.append(int(a))
        out[i, :min(len(seen), MAX_CAND)] = seen[:MAX_CAND]
    return torch.from_numpy(out)


# ---- encode ----

def encode(eval_dir: Path, cfg: dict, out_dir: Path, *, device: str, chunk_games: int, threads: int,
           max_games: int = 0, shard: tuple[int, int] = (0, 1)):
    dcfg = cfg["decisions"]
    games = list_games(eval_dir, dcfg.get("challengers"))
    if max_games:
        games = games[:max_games]
    out_dir.mkdir(parents=True, exist_ok=True)
    if shard[0] == 0:
        (out_dir / "games.json").write_text(json.dumps(games, ensure_ascii=False), encoding="utf-8")
    dev = torch.device(device if torch.cuda.is_available() or device == "cpu" else "cpu")
    models = Models(dcfg, dev)
    compare, ref = dcfg["compare"], dcfg["reference"]
    ext = load_ext()
    chunks = list(range(0, len(games), chunk_games))
    print(f"[决策] {len(games)} 局，{len(chunks)} 块；模型 {list(models.policies) + list(models.mortals)}，"
          f"场况模型 {list(models.critics)}", flush=True)
    for ci, start in enumerate(chunks):
        if ci % shard[1] != shard[0]:
            continue
        path = out_dir / "decisions" / f"chunk_{ci:05d}.npz"
        if path.exists():
            continue
        t0 = time.time()
        part = games[start:start + chunk_games]
        texts = [read_log(g["path"]) for g in part]
        recs = [extract_text(t) for t in texts]
        bnd = [r.boundaries for r in recs]
        labels = LabelTable.from_games(bnd, np.array([r.rank_by_player for r in recs]),
                                       np.array([r.final_scores for r in recs]), grp_log_probs(models.grp, bnd, dev), dev)
        d = dict(ext.process_games(texts, [[g["seat"]] for g in part], with_obs=True, with_oracle=True, threads=threads))
        b = _to_torch(d)
        del d
        b = labels.attach_td({k: (v if k in ("obs", "oracle", "tokens") else v.to(dev)) for k, v in b.items()})
        n = int(b["action"].shape[0])
        lines = [t.split("\n") for t in texts]
        ro = [riichi_others(ls, g["seat"]) for ls, g in zip(lines, part)]
        gref = b["game_ref"].cpu().numpy()
        evi = b["event_idx"].cpu().numpy()
        res = {k: [] for k in ("cand",)}
        pol: dict[str, list] = {}
        crit: dict[str, list] = {}
        for s in range(0, n, 512):
            sl = slice(s, min(n, s + 512))
            c = {k: v[sl].to(dev, non_blocking=True) for k, v in b.items() if torch.is_tensor(v) and v.dim() > 0
                 and v.shape[0] == n}
            lp = models.policy_outputs(c)
            cand = candidates(lp, compare, c["action"], ref).to(dev)
            for k, v in lp.items():
                pol.setdefault(k, []).append(v.half().cpu())
            for k, (uv, uq) in models.critic_outputs(c, cand).items():
                crit.setdefault(k, []).append((uv.cpu(), uq.cpu()))
            res["cand"].append(cand.to(torch.int8).cpu())
        arrays = {
            "game": (gref + start).astype(np.int32), "seat": np.array([part[g]["seat"] for g in gref], np.int8),
            "kyoku": b["kyoku"].cpu().numpy().astype(np.int16), "event_idx": evi.astype(np.int32),
            "at_turn": b["at_turn"].cpu().numpy().astype(np.int8), "shanten": b["shanten"].cpu().numpy().astype(np.int8),
            "action": b["action"].cpu().numpy().astype(np.int8), "mask": b["mask"].cpu().numpy(),
            "riichi_others": np.array([ro[g][e] for g, e in zip(gref, evi)], np.int8),
            "cand": torch.cat(res["cand"]).numpy(),
        }
        for k, v in pol.items():
            arrays[f"lp_{k}"] = torch.cat(v).numpy()
        for k, v in crit.items():
            arrays[f"uv_{k}"] = torch.cat([x[0] for x in v]).numpy()
            arrays[f"uq_{k}"] = torch.cat([x[1] for x in v]).numpy()
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        print(f"[决策] 块 {ci + 1}/{len(chunks)}：{len(part)} 局、{n} 个决策点，{time.time() - t0:.0f} 秒", flush=True)


def load_all(out_dir: Path) -> dict:
    parts = sorted((out_dir / "decisions").glob("chunk_*.npz"))
    if not parts:
        raise FileNotFoundError(f"{out_dir}/decisions 里没有结果")
    cols: dict[str, list] = {}
    for p in parts:
        with np.load(p) as z:
            for k in z.files:
                cols.setdefault(k, []).append(z[k])
    return {k: np.concatenate(v) for k, v in cols.items()}


# ---- summarize ----

def _phase(at_turn: np.ndarray) -> np.ndarray:
    return np.select([at_turn < 6, at_turn < 12], ["0–5 巡", "6–11 巡"], "12+ 巡")


def summarize(out_dir: Path, cfg: dict) -> dict:
    d = load_all(out_dir)
    dcfg, rcfg = cfg["decisions"], cfg["rollout"]
    compare, ref = dcfg["compare"], dcfg["reference"]
    models = [k[3:] for k in d if k.startswith("lp_")]
    mask = d["mask"]
    n = len(mask)
    multi = mask.sum(1) >= 2
    top = {m: np.where(np.isfinite(d[f"lp_{m}"].astype(np.float32)), d[f"lp_{m}"].astype(np.float32), -np.inf).argmax(1)
           for m in models}
    lines = [f"# 决策层面对比\n", f"决策点 {n}（合法动作 ≥ 2 的 {int(multi.sum())} 个，下面只统计这些）。\n"]
    summary: dict = {"n": n, "n_multi": int(multi.sum()), "agree": {}, "kl": {}, "classes": {}}

    # 1. 首选一致率矩阵
    lines += ["## 1. 首选一致率\n", "| | " + " | ".join(models) + " |", "|---|" + "---:|" * len(models)]
    for a in models:
        row = []
        for b in models:
            v = float((top[a][multi] == top[b][multi]).mean())
            summary["agree"][f"{a}|{b}"] = v
            row.append(f"{v:.4f}")
        lines.append(f"| {a} | " + " | ".join(row) + " |")
    lines.append(f"\n人类动作与各模型首选的一致率："
                 + "，".join(f"{m} {float((top[m][multi] == d['action'][multi]).mean()):.4f}" for m in models))

    # 2. 分歧点的类别
    cmp_top = np.stack([top[m] for m in compare], 1)
    contested = multi & (cmp_top != cmp_top[:, :1]).any(1)
    cls = np.array([set_class(r) if c else "" for r, c in zip(cmp_top, contested)], dtype=object)
    lines += [f"\n## 2. 分歧点（{', '.join(compare)} 的首选不全相同）\n",
              f"占合法动作 ≥ 2 的决策点 **{float(contested[multi].mean()):.2%}**。\n",
              "| 类别 | 个数 | 占分歧点 | 0–5 巡 | 6–11 巡 | 12+ 巡 | 有他家立直 |", "|---|---:|---:|---:|---:|---:|---:|"]
    ph = _phase(d["at_turn"])
    for c in CLASSES:
        m = contested & (cls == c)
        if not m.any():
            continue
        k = int(m.sum())
        summary["classes"][c] = k
        lines.append(f"| {c} | {k} | {k / contested.sum():.2%} | " + " | ".join(
            f"{float((ph[m] == p).mean()):.0%}" for p in ("0–5 巡", "6–11 巡", "12+ 巡"))
                     + f" | {float((d['riichi_others'][m] > 0).mean()):.0%} |")

    # 3. KL 拆分：首选改变 vs 只是变尖（相对 reference，温度 1）
    lines += [f"\n## 3. KL(π‖{ref}) 的拆分（温度 1，合法动作 ≥ 2 的决策点平均）\n",
              "| 模型 | KL | 首选与参照不同的局面占比 | 其中 KL 占比 | 首选相同局面的 KL 占比 |", "|---|---:|---:|---:|---:|"]
    lr = d[f"lp_{ref}"].astype(np.float32)
    for m in models:
        if m == ref or m in [k for k in models if k.startswith("mortal")]:
            continue
        lm = d[f"lp_{m}"].astype(np.float32)
        p = np.exp(np.where(np.isfinite(lm), lm, -np.inf))
        kl = np.where(p > 0, p * (np.nan_to_num(lm, neginf=0) - np.nan_to_num(lr, neginf=0)), 0).sum(1)
        kl = np.where(multi, kl, 0)
        diff = multi & (top[m] != top[ref])
        tot = kl.sum()
        summary["kl"][m] = {"kl": float(kl[multi].mean()), "diff_frac": float(diff[multi].mean()),
                            "kl_share_diff": float(kl[diff].sum() / max(tot, 1e-12))}
        lines.append(f"| {m} | {kl[multi].mean():.4f} | {diff[multi].mean():.2%} | {kl[diff].sum() / max(tot, 1e-12):.0%} | "
                     f"{kl[multi & ~diff].sum() / max(tot, 1e-12):.0%} |")

    # 4. 推演局面
    rng = np.random.default_rng(int(rcfg.get("seed", 0)))
    picks = []
    for c in CLASSES:
        idx = np.flatnonzero(contested & (cls == c))
        k = min(len(idx), int(rcfg["per_class"]))
        picks += [(int(i), 1) for i in rng.choice(idx, k, replace=False)]
    agreed = np.flatnonzero(multi & ~contested)
    picks += [(int(i), 0) for i in rng.choice(agreed, min(len(agreed), int(rcfg["control"])), replace=False)]
    rng.shuffle(picks)
    rows = np.array([p[0] for p in picks], dtype=np.int64)
    is_contested = np.array([p[1] for p in picks], dtype=bool)
    cand = np.full((len(rows), MAX_CAND), -1, dtype=np.int64)
    for j, (i, c) in enumerate(zip(rows, is_contested)):
        if c:
            acts = []
            for a in cmp_top[i]:
                if int(a) not in acts:
                    acts.append(int(a))
        else:
            acts = [int(top[ref][i]), _second(d[f"lp_{ref}"][i])]
        cand[j, :len(acts)] = acts
    np.savez(out_dir / "rollout_positions.npz", row=rows, contested=is_contested, cand=cand,
             game=d["game"][rows], seat=d["seat"][rows], kyoku=d["kyoku"][rows], event_idx=d["event_idx"][rows],
             cls=np.array([set_class(c) for c in cand], dtype="U16"))
    lines.append(f"\n## 4. 推演局面\n\n分歧点 {int(is_contested.sum())} 个（每类最多 {rcfg['per_class']} 个），"
                 f"对照点 {int((~is_contested).sum())} 个。")
    text = "\n".join(lines) + "\n"
    (out_dir / "decisions.md").write_text(text, encoding="utf-8")
    (out_dir / "decisions.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(text)
    return summary


def _second(lp_row) -> int:
    x = np.where(np.isfinite(lp_row.astype(np.float32)), lp_row.astype(np.float32), -np.inf)
    o = np.argsort(-x)
    return int(o[1]) if np.isfinite(x[o[1]]) else -1


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("encode")
    e.add_argument("--eval", type=Path, required=True)
    e.add_argument("--config", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--device", default="cuda:0")
    e.add_argument("--chunk-games", type=int, default=64)
    e.add_argument("--threads", type=int, default=0)
    e.add_argument("--max-games", type=int, default=0, help="只取前这么多局（测试用）")
    e.add_argument("--shard", default="0/1", help="i/n：只处理第 i 份（多卡各起一个进程）")
    s = sub.add_parser("summarize")
    s.add_argument("--config", type=Path, required=True)
    s.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    if args.cmd == "encode":
        i, k = (int(x) for x in args.shard.split("/"))
        encode(args.eval, cfg, args.out, device=args.device, chunk_games=args.chunk_games, threads=args.threads,
               max_games=args.max_games, shard=(i, k))
    else:
        summarize(args.out, cfg)


if __name__ == "__main__":
    main()
