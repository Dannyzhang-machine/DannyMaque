"""场况模型的优势校准诊断（人类验证集，开训前跑一次）。

问题：critic 说"这一手好 / 不好"（预测优势 A = U(Q) − U(V)），实际结果是否同意？
对每个决策点比较三种量（都对 V_g 与 V_h 各算一遍）：

- 预测 A      U(Q(h, a)) − U(V(h))，a 为人类实际动作
- 实际 mc     u_end − U(V(h))：本局真实结果减基线。按动作分组取平均，就是这类动作相对 V 的真实优势（人类继续打的前提下）
- 实际 gae    以该 V 为 critic、λ = --lam 的 GAE，即强化学习里这一手会拿到的分

在同一组里，预测 A 的均值应当接近实际 mc 的均值；预测 A 分档越高，实际 mc 也应越高。三张表：
1. 按动作类别：弃牌 / 立直 / 鸣牌 / 鸣牌机会时跳过 / 和了。awbc_gh 鸣牌、立直偏多，看这里是否高估
2. 攻守：弃牌按 V_h 猜手牌头给出的"这张牌放铳概率"分档：预测放铳率与实际放铳率，预测 A 与实际 mc
3. 开局牌效等：按巡目分组、组内按预测 A 五等分，看实际 mc 是否随预测单调上升（第 0–5 巡分不清就说明开局主要靠 critic 不可靠）

    python -m mjselfplay.calibrate --games 20000 --out runs/calibrate
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import import_deps
from .advantage import gae

import_deps()
from mjpolicy.model import A_AGARI, A_PASS, A_RIICHI, CALL_ACTIONS  # noqa: E402
from mjvalue.data import StreamLoader, ValueData  # noqa: E402
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402
from mjvalue.selfview import forward_sv  # noqa: E402
from mjvalue.td import forward_td  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parent
CATS = ("discard", "riichi", "call", "pass_on_call", "agari", "other")
AKA_TO_TILE = {34: 4, 35: 13, 36: 22}
DANGER_BINS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0001)
TURN_GROUPS = (("turn0-5", 0, 5), ("turn6-11", 6, 11), ("turn12+", 12, 99))


def load(path: Path, kind: str, device) -> ValueModel:
    ck = torch.load(path, map_location="cpu", weights_only=False)
    if ck.get("kind") != kind:
        raise SystemExit(f"{path} 不是 {kind}")
    m = ValueModel(ValueConfig(**ck["config"])).to(device).eval()
    m.load_state_dict(ck["model"])
    return m


def action_category(b: dict) -> torch.Tensor:
    act, mask = b["action"], b["mask"]
    can_call = mask[:, list(CALL_ACTIONS)].any(-1) & mask[:, A_PASS]
    cat = torch.full_like(act, CATS.index("other"))
    cat[act <= 36] = CATS.index("discard")
    cat[act == A_RIICHI] = CATS.index("riichi")
    cat[torch.isin(act, torch.as_tensor(CALL_ACTIONS, device=act.device)) & can_call] = CATS.index("call")
    cat[(act == A_PASS) & can_call] = CATS.index("pass_on_call")
    cat[act == A_AGARI] = CATS.index("agari")
    return cat


def discard_danger(out_h: dict, action: torch.Tensor) -> torch.Tensor:
    """V_h 猜手牌头：打出这张牌被三家任意一家荣和的概率 1 − Π(1 − P(听这张))；非弃牌为 NaN。"""
    tile = action.clone()
    for aka, t in AKA_TO_TILE.items():
        tile[action == aka] = t
    is_discard = action <= 36
    tile = tile.clamp(max=33)
    p = torch.sigmoid(out_h["belief_wait"].float())  # [B, 3, 34]
    p_tile = p.gather(2, tile[:, None, None].expand(-1, 3, 1)).squeeze(2)
    danger = 1.0 - (1.0 - p_tile).prod(1)
    return torch.where(is_discard, danger, torch.full_like(danger, float("nan")))


@torch.no_grad()
def collect(args) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None
    data = ValueData(args.data, args.grp_data, device)
    split = data.split(args.split)
    n = min(args.games, len(split))
    index = split.subset(np.linspace(0, len(split) - 1, num=n).round().astype(np.int64))
    vg, vh = load(args.vg, "global_vg", device), load(args.vh, "selfview_vh", device)
    u = vg.perm_utility_self
    loader = StreamLoader(index, data.labels, k_per_seat=0, batch_size=args.batch, threads=args.threads, seed=1,
                          train=False, with_tokens=True, with_oracle=True, trajectory=True, kyoku_per_game=0,
                          seats_per_kyoku=4)
    cols = {k: [] for k in ("cat", "turn", "a_g", "a_h", "mc_g", "mc_h", "gae_g", "gae_h", "danger", "deal_in")}
    t0, total = time.time(), 0
    for b in loader:
        og, oh = forward_td(vg, b, autocast), forward_sv(vh, b, autocast)
        u_end = b["end_target"] @ u
        res = {}
        for tag, o in (("g", og), ("h", oh)):
            uv = torch.softmax(o["v_logits"].float(), -1) @ u
            uq = torch.softmax(o["q_logits"].float(), -1) @ u
            res[f"a_{tag}"] = uq - uv
            res[f"mc_{tag}"] = u_end - uv
            res[f"gae_{tag}"] = gae(uv, u_end, b["step"], b["traj_len"], args.lam)
        res["danger"] = discard_danger(oh, b["action"]) if "belief_wait" in oh else torch.full_like(u_end, float("nan"))
        res["cat"] = action_category(b).float()
        res["turn"] = b["at_turn"].float()
        res["deal_in"] = b["deal_in"].float()
        keep = b["mask"].sum(-1) > 1  # 只有一个合法动作的决策点没有选择
        for k in cols:
            cols[k].append(res[k][keep].float().cpu().numpy())
        total += int(keep.sum())
        if len(cols["cat"]) % 50 == 0:
            print(f"  {total:,} 个决策点  {total / (time.time() - t0):,.0f}/秒", flush=True)
    loader.close()
    return {k: np.concatenate(v) for k, v in cols.items()}


def mean_ci(x: np.ndarray) -> tuple[float, float]:
    if len(x) < 2:
        return float("nan"), float("nan")
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))


def row(d: dict, sel: np.ndarray) -> dict:
    r = {"n": int(sel.sum())}
    for tag in ("g", "h"):
        for k in ("a", "mc", "gae"):
            m, ci = mean_ci(d[f"{k}_{tag}"][sel])
            r[f"{k}_{tag}"], r[f"{k}_{tag}_ci"] = m, ci
    return r


def analyse(d: dict) -> dict:
    out = {"by_action": {}, "danger": [], "by_turn_quintile": {}}
    for i, name in enumerate(CATS):
        sel = d["cat"] == i
        if sel.any():
            out["by_action"][name] = row(d, sel)
    disc = (d["cat"] == CATS.index("discard")) & np.isfinite(d["danger"]) & (d["deal_in"] >= 0)
    for lo, hi in zip(DANGER_BINS[:-1], DANGER_BINS[1:]):
        sel = disc & (d["danger"] >= lo) & (d["danger"] < hi)
        if sel.any():
            r = row(d, sel)
            r |= {"bin": [lo, min(hi, 1.0)], "danger_pred": float(d["danger"][sel].mean()),
                  "deal_in_actual": float(d["deal_in"][sel].mean())}
            out["danger"].append(r)
    for gname, lo, hi in TURN_GROUPS:
        g = (d["cat"] == CATS.index("discard")) & (d["turn"] >= lo) & (d["turn"] <= hi)
        out["by_turn_quintile"][gname] = {}
        for tag in ("g", "h"):
            a = d[f"a_{tag}"][g]
            if len(a) < 10:
                continue
            q = np.quantile(a, [0.2, 0.4, 0.6, 0.8])
            k = np.digitize(a, q)
            mc = d[f"mc_{tag}"][g]
            rows = []
            for j in range(5):
                m, ci = mean_ci(mc[k == j])
                rows.append({"quintile": j + 1, "n": int((k == j).sum()), "a_pred": float(a[k == j].mean()),
                             "mc": m, "mc_ci": ci})
            corr = float(np.corrcoef(a, mc)[0, 1]) if len(a) > 2 else float("nan")
            out["by_turn_quintile"][gname][tag] = {"rows": rows, "corr_pred_mc": corr}
    return out


def fmt(x, ci=None, p=4):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{x:+.{p}f}" + (f" ± {ci:.{p}f}" if ci is not None and np.isfinite(ci) else "")


def markdown(res: dict, meta: dict) -> str:
    L = [f"# 场况模型优势校准（{meta['split']}，{meta['games']:,} 场，{meta['samples']:,} 个有选择的决策点，GAE λ={meta['lam']}）", "",
         "预测 A = U(Q) − U(V)；实际 mc = u_end − U(V)。同一行里两者应当接近；± 为 95% 区间。", "",
         "## 1. 按动作类别", "",
         "| 动作 | 样本 | V_g 预测 A | V_g 实际 mc | V_g gae | V_h 预测 A | V_h 实际 mc | V_h gae |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, r in res["by_action"].items():
        L.append(f"| {name} | {r['n']:,} | {fmt(r['a_g'])} | {fmt(r['mc_g'], r['mc_g_ci'])} | {fmt(r['gae_g'])} "
                 f"| {fmt(r['a_h'])} | {fmt(r['mc_h'], r['mc_h_ci'])} | {fmt(r['gae_h'])} |")
    L += ["", "## 2. 攻守：弃牌按 V_h 预测的放铳概率分档", "",
          "| 预测放铳概率 | 样本 | 预测放铳率 | 实际放铳率 | V_h 预测 A | V_h 实际 mc | V_g 预测 A | V_g 实际 mc |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in res["danger"]:
        lo, hi = r["bin"]
        L.append(f"| {lo:.0%}–{hi:.0%} | {r['n']:,} | {r['danger_pred']:.4f} | {r['deal_in_actual']:.4f} | {fmt(r['a_h'])} "
                 f"| {fmt(r['mc_h'], r['mc_h_ci'])} | {fmt(r['a_g'])} | {fmt(r['mc_g'], r['mc_g_ci'])} |")
    L += ["", "## 3. 弃牌按巡目分组、组内按预测 A 五等分：实际 mc 应随预测单调上升", ""]
    for gname, by in res["by_turn_quintile"].items():
        for tag, t in by.items():
            L.append(f"**{gname}，V_{tag}**（预测 A 与实际 mc 的相关系数 {t['corr_pred_mc']:+.3f}）")
            L.append("")
            L.append("| 五分位 | 样本 | 预测 A | 实际 mc |")
            L.append("|---:|---:|---:|---:|")
            for r in t["rows"]:
                L.append(f"| {r['quintile']} | {r['n']:,} | {fmt(r['a_pred'])} | {fmt(r['mc'], r['mc_ci'])} |")
            L.append("")
    return "\n".join(L) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=REPO / "utils" / "value" / "data")
    parser.add_argument("--grp-data", type=Path, default=REPO / "utils" / "grp" / "data" / "grp_v1.npz")
    parser.add_argument("--vg", type=Path, default=REPO / "models" / "value" / "vg_v2_20261015.pt")
    parser.add_argument("--vh", type=Path, default=REPO / "models" / "value" / "vh_v2_20261016.pt")
    parser.add_argument("--split", default="valid_select")
    parser.add_argument("--games", type=int, default=20000)
    parser.add_argument("--lam", type=float, default=0.8)
    parser.add_argument("--batch", type=int, default=1024)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "runs" / "calibrate")
    args = parser.parse_args(argv)
    t0 = time.time()
    d = collect(args)
    res = analyse(d)
    meta = {"split": args.split, "games": args.games, "samples": int(len(d["cat"])), "lam": args.lam,
            "vg": str(args.vg), "vh": str(args.vh), "seconds": time.time() - t0}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "calibrate.json").write_text(json.dumps({"meta": meta, **res}, ensure_ascii=False, indent=2) + "\n",
                                             encoding="utf-8")
    md = markdown(res, meta)
    (args.out / "calibrate.md").write_text(md, encoding="utf-8")
    print(md)
    print(f"用时 {time.time() - t0:.0f} 秒，结果在 {args.out}")


if __name__ == "__main__":
    main()
