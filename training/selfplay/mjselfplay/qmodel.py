"""推演 Q（q_v1）：用推演价值回归每个候选动作的期望效用，自身视角输入（与出牌模型相同的 v4 观测，不看他家手牌）。

    python -m mjselfplay.qmodel train --data runs/q_v1/data/train --init ../../models/policy/rl_v1_20261019.pt \\
        --out runs/q_v1/q --hours 3
    python -m mjselfplay.qmodel eval --q runs/q_v1/q/q_best.pt --data runs/q_v1/data/test --out runs/q_v1/q_report.md

**结构**：出牌模型（B0，256×24）的主干与逐动作打分头，打分头输出 A(h, a)，另加一个状态价值头 V(h)；Q(h, a) = V(h) + A(h, a)。
从 rl_v1 的权重初始化（主干已经学过"这一手看什么"），打分头最后一层与价值头置零（开始时 Q = 0）。

**目标**：同一局面各候选的推演均值 y(c)（k 次、公共随机数，价值 = 下一局开始时 GRP 的期望效用）。损失分两部分：
- 候选之间的差：(Q(c) − 平均 Q) 对 (y(c) − 平均 y)。各候选共用的那部分推演噪声（公共随机数下同一副牌）在差里抵消；
- 局面的平均：平均 Q 对平均 y，权重 value_weight（默认 0.1；只用来定 Q 的绝对水平，噪声大）。

推演时四家手牌是真实的，所以单个 y 是"看得见手牌"的价值；但模型只看得到自己的观测，回归的最优解就是对隐藏信息求期望后的
条件均值，这正是决策需要的量。评估也不受影响：模型的选择只依赖观测，用推演给它打分是无偏的。

**可靠性评估**（eval，测试集 k = 16，与训练局面不重叠）——和 V_g / V_h 一样，Q 也可能不可靠，所以全部用推演直接核对：
- 扣噪声相关：候选差的预测与推演的相关，除以推演自身的可靠度（同系统测试 Q4 的口径，V_g 0.44、V_h 0.16）；
  同一批局面上也给出定版 V_g、V_h 的 Q 头与 rl_v1 对数概率差的相关；
- 斜率与符号一致率（只算推演差超过 2 倍标准误的候选）；
- 换手的收益：在 rl_v1 不确定的局面上，Q 认为某个候选比 rl_v1 的首选好超过 τ 时换成它，推演给出的平均收益（效用）与区间，
  按"每半庄有多少个这样的局面"折算成平均顺位（顺位 = 2.5 − 1.5 × 效用）。这是"用 Q 改进 rl_v1"最直接的上限检验。
"""

from __future__ import annotations

import argparse
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from torch import nn

from . import import_deps, trace

import_deps()
from mjpolicy.model import PolicyConfig, PolicyModel  # noqa: E402

TRUNK = ("stem", "tile_pos", "blocks", "trunk_norm", "global_proj")
TARGET_SCALE = 0.05  # 损失按这个尺度归一（候选差的典型大小），避免 bf16 下数值过小
TAUS = (0.0, 0.0025, 0.005, 0.01, 0.02)


class QModel(PolicyModel):
    def __init__(self, cfg: PolicyConfig):
        super().__init__(cfg)
        h = cfg.hidden
        self.v_head = nn.Sequential(nn.RMSNorm(h), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))
        nn.init.normal_(self.v_head[1].weight, std=0.02)
        nn.init.zeros_(self.v_head[1].bias)
        nn.init.zeros_(self.v_head[-1].weight)
        nn.init.zeros_(self.v_head[-1].bias)

    def q(self, obs, mask, kan_select) -> torch.Tensor:
        """→ [B, 46] 每个动作的期望效用（FP32；非法动作的值没有意义，调用方按候选取）。"""
        tiles, h = self.encode(obs)
        feats = tiles.transpose(1, 2)
        tile = self.action_tile
        per_tile = self.act_tile_proj(feats[:, tile.clamp(min=0)]) * (tile >= 0)[None, :, None].to(h.dtype)
        z = h[:, None, :] + self.kan_emb(kan_select.long())[:, None, :] + self.act_emb.weight[None] + per_tile
        return (self.head(z).squeeze(-1) + self.v_head(h)).float()


def init_from_policy(path: Path, dropout: float | None = None) -> QModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = dict(ck["config"])
    if dropout is not None:
        cfg["dropout"] = dropout
    model = QModel(PolicyConfig(**cfg))
    missing, unexpected = model.load_state_dict(ck["model"], strict=False)
    if unexpected or any(not k.startswith("v_head.") for k in missing):
        raise ValueError(f"出牌模型权重与 Q 的结构不一致：缺 {missing}，多 {unexpected}")
    nn.init.zeros_(model.head[-1].weight)  # 打分头输出的是 logits，尺度与效用差不一样：从 0 开始学
    nn.init.zeros_(model.head[-1].bias)
    return model


def load_q(path: Path, device) -> QModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != "q_rollout":
        raise ValueError(f"{path} 不是推演 Q 的 checkpoint（kind={ck.get('kind')}）")
    model = QModel(PolicyConfig(**ck["config"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval()


# ---------------------------------------------------------------- 数据
def targets(u: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """u [P, C, K] → (y = k 次平均 [P, C], 有效 [P, C], 候选差 y − 平均 y 的标准误平方 [P, C])。任何一次失败都丢掉这个候选。"""
    valid = (cand >= 0) & np.isfinite(u).all(2)
    y = np.where(valid, np.nan_to_num(u).mean(2), 0.0)
    n = np.maximum(valid.sum(1, keepdims=True), 1)
    # 按 k 配对的中心化：z[c, k] = u[c, k] − 各候选第 k 次的平均（公共随机数下共有的噪声在这里抵消）
    uz = np.where(valid[:, :, None], np.nan_to_num(u), 0.0)
    z = uz - (uz.sum(1, keepdims=True) / n[:, :, None])
    K = u.shape[2]
    se2 = np.where(valid, z.var(2, ddof=1) / K if K > 1 else np.nan, np.nan)
    return y.astype(np.float32), valid, se2.astype(np.float32)


def load_chunk(path: Path, target: str = "u", *, observations: bool = True) -> dict:
    with np.load(path, allow_pickle=False) as z:
        cand = z["cand"]
        if target == "u":
            y, valid, se2 = targets(z[target], cand)
        else:
            labels = z[target]
            valid = (cand >= 0) & np.isfinite(labels)
            y = np.where(valid, labels, 0.0)
            se2 = np.full_like(y, np.nan)
        use = valid.sum(1) >= 2
        keys = ("cand", "top_p", "control", "u_qg", "u_qh", "at_turn", "shanten")
        if observations:
            keys += ("obs", "mask", "kan_select")
        out = {k: z[k][use] for k in keys if k in z}
        out |= {"y": y[use], "valid": valid[use], "se2": se2[use]}
        out["meta"] = {k: z[k].item() for k in ("n_games", "n_decisions", "n_uncertain", "k") if k in z}
    return out


def split_files(data: Path, valid_every: int = 33) -> tuple[list[Path], list[Path]]:
    files = sorted(data.glob("chunk_*.npz"))
    return ([f for i, f in enumerate(files) if i % valid_every != valid_every - 1],
            [f for i, f in enumerate(files) if i % valid_every == valid_every - 1])


class Stream:
    """按块流式读数据：后台线程池解压后面的块，每 group 个块拼在一起打乱成小批。"""

    def __init__(self, files: list[Path], batch: int, group: int = 4, workers: int = 3, seed: int = 0, shuffle=True,
                 target: str = "u"):
        self.files, self.batch, self.group, self.shuffle = list(files), batch, group, shuffle
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="qload")
        self.rng = np.random.default_rng(seed)
        self.target = target

    def epoch(self):
        files = list(self.files)
        if self.shuffle:
            self.rng.shuffle(files)
        futs = [self.pool.submit(load_chunk, f, self.target) for f in files[:self.group * 2]]
        nxt = len(futs)
        while futs:
            take, futs = futs[:self.group], futs[self.group:]
            for f in files[nxt:nxt + self.group]:
                futs.append(self.pool.submit(load_chunk, f, self.target))
            nxt += self.group
            parts = [f.result() for f in take]
            cat = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "meta"}
            n = len(cat["y"])
            order = self.rng.permutation(n) if self.shuffle else np.arange(n)
            for s in range(0, n, self.batch):
                idx = order[s:s + self.batch]
                yield {k: v[idx] for k, v in cat.items()}


def to_device(bt: dict, device) -> dict:
    out = {}
    for k, v in bt.items():
        t = torch.from_numpy(np.ascontiguousarray(v))
        out[k] = t.to(device, non_blocking=True)
    out["cand"] = out["cand"].long()
    return out


def q_loss(q: torch.Tensor, b: dict, value_weight: float) -> tuple[torch.Tensor, dict]:
    cand, valid, y = b["cand"].clamp(min=0), b["valid"], b["y"].float()
    vf = valid.float()
    n = vf.sum(1).clamp(min=1)
    qc = q.gather(1, cand)
    mq, my = (qc * vf).sum(1) / n, (y * vf).sum(1) / n
    dq, dy = qc - mq[:, None], y - my[:, None]
    la = (((dq - dy) ** 2) * vf).sum(1) / n
    lv = (mq - my) ** 2
    loss = (la + value_weight * lv).mean() / TARGET_SCALE ** 2
    return loss, {"loss_a": float(la.mean()), "loss_v": float(lv.mean())}


# ---------------------------------------------------------------- 指标
def diff_metrics(pred: np.ndarray, y: np.ndarray, valid: np.ndarray, se2: np.ndarray) -> dict:
    """候选差（减去局面内平均）的预测与推演：相关、扣噪声相关、斜率、符号一致率。"""
    n = np.maximum(valid.sum(1, keepdims=True), 1)
    dp = pred - np.where(valid, pred, 0).sum(1, keepdims=True) / n
    dy = y - np.where(valid, y, 0).sum(1, keepdims=True) / n
    m = valid & np.isfinite(dp) & np.isfinite(dy)
    a, b, s = dp[m], dy[m], se2[m]
    if len(a) < 10 or a.std() == 0:
        return {"n": int(len(a))}
    corr = float(np.corrcoef(a, b)[0, 1])
    rel = float(1.0 - np.nanmean(s) / b.var()) if np.isfinite(s).any() else float("nan")
    sig = np.isfinite(s) & (np.abs(b) > 2 * np.sqrt(np.maximum(s, 0)))
    return {"n": int(len(a)), "corr": corr, "reliability": rel,
            "corr_disattenuated": corr / math.sqrt(rel) if rel > 0 else float("nan"),
            "slope": float(np.cov(a, b)[0, 1] / a.var()), "sign_agree": float((np.sign(a[sig]) == np.sign(b[sig])).mean())
            if sig.any() else float("nan"), "n_sig": int(sig.sum())}


def pick_gain(pred: np.ndarray, y: np.ndarray, valid: np.ndarray, tau: float, blocks: np.ndarray | None = None) -> dict:
    """Q 认为最好的候选比首选（候选 0 = rl_v1 的首选）好超过 τ 时换手：推演给出的平均收益（效用 / 局面）与 95% 区间。"""
    p = np.where(valid, pred, -np.inf)
    best = p.argmax(1)
    margin = p[np.arange(len(p)), best] - np.where(valid[:, 0], pred[:, 0], np.nan)
    switch = valid[:, 0] & (margin > tau) & (best != 0)
    gain = np.where(switch, y[np.arange(len(y)), best] - y[:, 0], 0.0)
    g = gain[valid[:, 0]]
    ci = 1.96 * g.std(ddof=1) / math.sqrt(len(g)) if len(g) > 1 else float("nan")
    if blocks is not None and len(g) > 1:
        groups, group_index = np.unique(blocks[valid[:, 0]], return_inverse=True)
        if len(groups) > 1:
            sums = np.bincount(group_index, weights=g - g.mean())
            ci = 1.96 * math.sqrt((sums @ sums) * len(groups) / (len(groups) - 1)) / len(g)
    return {"tau": tau, "switch_rate": float(switch[valid[:, 0]].mean()), "gain_mean": float(g.mean()),
            "gain_ci95": float(ci),
            "gain_when_switched": float(gain[switch].mean()) if switch.any() else float("nan"), "positions": int(len(g))}


@torch.no_grad()
def predict(model: QModel, data: dict, device, batch: int = 1024, autocast=None) -> np.ndarray:
    out = []
    for s in range(0, len(data["y"]), batch):
        b = to_device({k: data[k][s:s + batch] for k in ("obs", "mask", "kan_select", "cand")}, device)
        with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
            q = model.q(b["obs"], b["mask"], b["kan_select"])
        out.append(q.gather(1, b["cand"].clamp(min=0)).float().cpu().numpy())
    return np.concatenate(out)


def evaluate(model: QModel, files: list[Path], device, autocast=None, max_files: int = 0, target: str = "u",
             logp_slope: float = 0.0) -> dict:
    model.eval()
    files = files[:max_files] if max_files else files
    parts, predictions = [], []
    for block, file in enumerate(files):
        part = load_chunk(file, target)
        if len(part["y"]):
            predictions.append(predict(model, part, device, autocast=autocast))
        for key in ("obs", "mask", "kan_select"):
            del part[key]
        part["block"] = np.full(len(part["y"]), block, np.int32)
        parts.append(part)
    if not predictions:
        raise ValueError("没有至少两个有效候选的局面")
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0] if k != "meta"}
    pred = np.concatenate(predictions)
    unc = ~data["control"] if "control" in data else np.ones(len(pred), bool)
    res = {"all": diff_metrics(pred, data["y"], data["valid"], data["se2"]),
           "uncertain": diff_metrics(pred[unc], data["y"][unc], data["valid"][unc], data["se2"][unc]),
           "pick": [pick_gain(pred[unc], data["y"][unc], data["valid"][unc], t) for t in TAUS]}
    if target == "u_qg":
        y, valid = data["y"][unc], data["valid"][unc]
        dy = centered(y, valid)
        scores = {"distilled_q": pred, "vh_q": data["u_qh"],
                  "rl_v1_logp_linear": logp_slope * log_probs(data)}
        res["candidate_diff_r2"] = {}
        for name, score in scores.items():
            dp = centered(score[unc], valid)
            keep = np.isfinite(dp)
            denom = np.square(dy[keep]).sum()
            res["candidate_diff_r2"][name] = float(1 - np.square(dy[keep] - dp[keep]).sum() / denom) if denom else None
    return res | {"_data": data, "_pred": pred, "_metas": [p["meta"] for p in parts]}


def centered(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    mean = np.where(valid, x, 0).sum(1, keepdims=True) / np.maximum(valid.sum(1, keepdims=True), 1)
    return np.where(valid, x - mean, np.nan)


def log_probs(data: dict) -> np.ndarray:
    return np.log(np.clip(data["top_p"], 1e-9, None))


def fit_logp_slope(files: list[Path]) -> float:
    """在训练块的不确定局面拟合对数概率差的系数，验证块只用于打分。"""
    xy = xx = 0.0
    for file in files:
        d = load_chunk(file, "u_qg", observations=False)
        unc = ~d["control"]
        valid = d["valid"][unc]
        x = centered(log_probs(d)[unc], valid)[valid]
        y = centered(d["y"][unc], valid)[valid]
        xy += float(x @ y)
        xx += float(x @ x)
    return xy / xx if xx else 0.0


# ---------------------------------------------------------------- 训练
def train(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    args.out.mkdir(parents=True, exist_ok=True)
    tracer = trace.install(args.out)
    torch.manual_seed(args.seed)
    tr_files, va_files = split_files(args.data, args.valid_every)
    if not tr_files or not va_files:
        raise SystemExit(f"{args.data} 里的数据块太少（训练 {len(tr_files)}，验证 {len(va_files)}）")
    model = init_from_policy(args.init, args.dropout).to(device)
    trunk = [p for n, p in model.named_parameters() if n.split(".")[0] in TRUNK]
    heads = [p for n, p in model.named_parameters() if n.split(".")[0] not in TRUNK]
    opt = torch.optim.AdamW([{"params": trunk, "lr": args.lr_trunk}, {"params": heads, "lr": args.lr_head}],
                            weight_decay=args.weight_decay)
    base = [g["lr"] for g in opt.param_groups]
    print(f"推演 Q：训练 {len(tr_files)} 块、验证 {len(va_files)} 块；从 {args.init} 初始化；{args.hours:g} 小时", flush=True)
    stream = Stream(tr_files, args.batch, seed=args.seed, target=args.target)
    logp_slope = fit_logp_slope(tr_files) if args.target == "u_qg" else 0.0
    deadline = time.time() + args.hours * 3600
    step, best, bad, lr_scale = 0, -float("inf"), 0, 1.0
    hist = []
    t0 = time.time()
    stop = False
    epoch = 0
    while not stop:
        epoch += 1
        model.train()
        for bt in stream.epoch():
            b = to_device(bt, device)
            warm = min(1.0, (step + 1) / args.warmup)
            for g, lr in zip(opt.param_groups, base):
                g["lr"] = lr * warm * lr_scale
            with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
                q = model.q(b["obs"], b["mask"], b["kan_select"])
            loss, st = q_loss(q.float(), b, args.value_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 200 == 0:
                print(f"步 {step}（第 {epoch} 轮）loss {float(loss):.4f} 差 {st['loss_a']:.6f} 均值 {st['loss_v']:.6f} "
                      f"{step * args.batch / (time.time() - t0):.0f} 局面/秒", flush=True)
                tracer.heartbeat()
            if step % args.eval_every == 0 or time.time() > deadline:
                with tracer.span("q.valid"):
                    r = evaluate(model, va_files, device, autocast, max_files=3 if args.target == "u" else 0,
                                 target=args.target, logp_slope=logp_slope)
                model.train()
                m = r["uncertain"]
                score = (r["candidate_diff_r2"]["distilled_q"] if args.target == "u_qg" else m.get("corr", -1.0))
                if score is None or not math.isfinite(score):
                    score = -float("inf")
                rec = {"step": step, "epoch": epoch, "valid": {k: v for k, v in r.items() if not k.startswith("_")},
                       "lr_scale": lr_scale, "sec": time.time() - t0}
                hist.append(rec)
                with (args.out / "train_log.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(f"== 验证 步 {step}：候选差相关 {m.get('corr', float('nan')):.3f}（扣噪声 "
                      f"{m.get('corr_disattenuated', float('nan')):.3f}）斜率 {m.get('slope', float('nan')):.2f}；"
                      f"换手收益(τ=0) {r['pick'][0]['gain_mean']:+.5f} ± {r['pick'][0]['gain_ci95']:.5f}", flush=True)
                if args.target == "u_qg":
                    print(f"   验证候选差 R²：{r['candidate_diff_r2']}；rl_v1 拟合系数 {logp_slope:.6g}", flush=True)
                if score > best:
                    best, bad = score, 0
                    torch.save({"model": model.state_dict(), "config": model.cfg.to_dict(), "kind": "q_rollout",
                                "step": step, "valid": rec["valid"], "init": str(args.init),
                                "target": args.target, "logp_slope": logp_slope}, args.out / "q_best.pt")
                else:
                    bad += 1
                    if bad >= args.patience:
                        lr_scale *= 0.5
                        bad = 0
                        print(f"   验证没有变好：学习率减半（×{lr_scale:g}）", flush=True)
                if time.time() > deadline or lr_scale < 1 / 16:
                    stop = True
                    break
    tracer.close()
    metric = "候选差 R²" if args.target == "u_qg" else "候选差相关"
    print(f"完成：最好的验证{metric} {best:.3f}，{args.out / 'q_best.pt'}", flush=True)


# ---------------------------------------------------------------- 测试集报告
def report(args):
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    model = load_q(args.q, device)
    files = sorted(args.data.glob("chunk_*.npz"))
    if not files:
        raise SystemExit(f"{args.data} 里没有数据块")
    r = evaluate(model, files, device, autocast)
    data, pred, metas = r["_data"], r["_pred"], r["_metas"]
    unc = ~data["control"]
    games = sum(m.get("n_games", 0) for m in metas)
    per_hanchan = sum(m.get("n_uncertain", 0) for m in metas) / max(games, 1)  # 每个学习者半庄的不确定局面数
    base = {}
    lp = log_probs(data)
    for name, x in (("rl_v1 对数概率", lp), ("V_g 的 Q 头", data.get("u_qg")), ("V_h 的 Q 头", data.get("u_qh"))):
        if x is not None:
            base[name] = diff_metrics(np.where(data["valid"], x, np.nan)[unc], data["y"][unc], data["valid"][unc],
                                      data["se2"][unc])
    blocks = np.unique(data["block"][unc])
    rng = np.random.default_rng(20261110)
    if len(blocks) > 1:
        # 一个块里的对局及其 duplicate 牌山只出现在一边。
        select = np.isin(data["block"], rng.permutation(blocks)[:len(blocks) // 2]) & unc
        split_unit = "chunk"
    else:
        # 单块小样本验证用。
        rows = np.flatnonzero(unc)
        if len(rows) < 2:
            raise ValueError("τ 分半至少需要两个不确定局面")
        select = np.zeros(len(pred), bool)
        select[rng.permutation(rows)[:len(rows) // 2]] = True
        split_unit = "row"
    held_out = unc & ~select
    y, valid = data["y"], data["valid"]
    picks = [pick_gain(pred[select], y[select], valid[select], t, data["block"][select]) for t in TAUS]
    best = max(picks, key=lambda p: p["gain_mean"] - p["gain_ci95"])
    held_out_pick = pick_gain(pred[held_out], y[held_out], valid[held_out], best["tau"], data["block"][held_out])
    upper = None
    if "u_qg" in data:
        upper = pick_gain(data["u_qg"][held_out], y[held_out], valid[held_out], 0.0, data["block"][held_out])
    out = {"q": str(args.q), "test_positions": int(len(pred)), "uncertain_positions": int(unc.sum()),
           "uncertain_per_hanchan": per_hanchan, "q_metrics": r["uncertain"], "baselines": base,
           "pick": picks, "chosen_tau": best["tau"], "held_out_pick": held_out_pick, "vg_reference": upper,
           "split_unit": split_unit, "selection_positions": int(select.sum()), "held_out_positions": int(held_out.sum()),
           "selection_blocks": np.unique(data["block"][select]).tolist()}
    for p in [*picks, held_out_pick] + ([upper] if upper is not None else []):
        p["rank_per_hanchan"] = -1.5 * p["gain_mean"] * per_hanchan
        p["rank_ci95"] = 1.5 * p["gain_ci95"] * per_hanchan
    lines = ["# 推演 Q 的可靠性（测试集）", "",
             f"- 模型 `{args.q}`；测试局面 {out['test_positions']}（不确定 {out['uncertain_positions']}），"
             f"每个候选推演 {metas[0].get('k')} 次；每个学习者半庄约 {per_hanchan:.1f} 个不确定局面", "",
             "## 候选差：预测 vs 推演（不确定局面）", "",
             "| 打分 | 候选数 | 相关 | 推演可靠度 | 扣噪声相关 | 斜率 | 符号一致率（推演差 > 2 倍标准误） |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, m in [("**推演 Q**", r["uncertain"]), *base.items()]:
        lines.append(f"| {name} | {m.get('n', 0)} | {m.get('corr', float('nan')):.3f} | {m.get('reliability', float('nan')):.3f} | "
                     f"{m.get('corr_disattenuated', float('nan')):.3f} | {m.get('slope', float('nan')):.2f} | "
                     f"{m.get('sign_agree', float('nan')):.1%}（{m.get('n_sig', 0)}） |")
    lines += ["", "系统测试的同口径参照（另一批局面）：V_g 扣噪声相关 0.44、V_h 0.16。斜率 < 1 表示预测的差偏大。", "",
              f"## 选 τ 的半份测试集（{int(select.sum())} 个局面）", "",
              "| τ | 换手比例 | 平均收益（效用 / 局面） | 换手时的平均收益 | 折合每半庄顺位 |", "|---:|---:|---:|---:|---:|"]
    for p in out["pick"]:
        lines.append(f"| {p['tau']:g} | {p['switch_rate']:.1%} | {p['gain_mean']:+.5f} ± {p['gain_ci95']:.5f} | "
                     f"{p['gain_when_switched']:+.4f} | {p['rank_per_hanchan']:+.4f} ± {p['rank_ci95']:.4f} |")
    lines += ["", f"## 留出半份测试集（{int(held_out.sum())} 个局面）", "",
              f"- 蒸馏或推演 Q，τ = {out['chosen_tau']:g}，换手 {held_out_pick['switch_rate']:.1%}，"
              f"每半庄顺位 {held_out_pick['rank_per_hanchan']:+.4f} ± {held_out_pick['rank_ci95']:.4f}。"]
    if upper is not None:
        lines.append(f"- V_g 的 Q 头，τ = 0，换手 {upper['switch_rate']:.1%}，"
                     f"每半庄顺位 {upper['rank_per_hanchan']:+.4f} ± {upper['rank_ci95']:.4f}。")
    lines += ["", "顺位为负表示变好。95% 区间按数据块聚类估计标准误，只有一块时用局面级标准误。",
              "推演度量单手替换后各家贪心打完本局的收益，实战对局效果需要另行评估。", ""]
    args.out.write_text("\n".join(lines), encoding="utf-8")
    args.out.with_suffix(".json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--data", type=Path, required=True)
    t.add_argument("--init", type=Path, required=True, help="出牌模型权重（主干初始化）")
    t.add_argument("--out", type=Path, required=True)
    t.add_argument("--target", choices=("u", "u_qg"), default="u")
    t.add_argument("--hours", type=float, default=3.0)
    t.add_argument("--batch", type=int, default=512)
    t.add_argument("--lr-trunk", type=float, default=3e-5)
    t.add_argument("--lr-head", type=float, default=3e-4)
    t.add_argument("--weight-decay", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=500)
    t.add_argument("--value-weight", type=float, default=0.1)
    t.add_argument("--dropout", type=float, default=0.1)
    t.add_argument("--eval-every", type=int, default=3000)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--valid-every", type=int, default=33, help="每隔几块取一块做验证")
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default="cuda:0")
    e = sub.add_parser("eval", aliases=["report"])
    e.add_argument("--q", type=Path, required=True)
    e.add_argument("--data", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    e.add_argument("--device", default="cuda:0")
    args = ap.parse_args(argv)
    if args.cmd == "train":
        train(args)
    else:
        report(args)


if __name__ == "__main__":
    main()
