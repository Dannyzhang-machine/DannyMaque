"""从 mjai 牌谱统计某个座位的打法：每局的和了、放铳、立直、副露，以及副露局 / 门清局各自的和了率、放铳率和得失点。

评估里用它看"副露变多、副露局变差"这种漂移（rl_v1 的问题：副露 33.0% 对 Mortal 28.5%，副露局平均 +221 对 +386）。
点数变化取 hora / ryukyoku 事件的 deltas（含立直棒与本场）；一炮双响时两次和了各算一次。
"""

from __future__ import annotations

import gzip
import json
from collections import Counter
from pathlib import Path

CALLS = ("chi", "pon", "daiminkan")


def seat_style(path: Path, seat: int) -> Counter:
    """一份牌谱（.json.gz，每行一个 mjai 事件）里 seat 这个座位的计数。"""
    c: Counter = Counter()
    opened = riichi = False
    delta = 0
    won = dealt_in = False
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            t = e["type"]
            if t == "start_kyoku":
                opened = riichi = won = dealt_in = False
                delta = 0
            elif t in CALLS and e["actor"] == seat:
                opened = True
            elif t == "reach_accepted" and e["actor"] == seat:
                riichi = True
            elif t in ("hora", "ryukyoku"):
                delta += e.get("deltas", [0] * 4)[seat]
                if t == "hora":
                    won |= e["actor"] == seat
                    dealt_in |= e["target"] == seat and e["actor"] != seat
            elif t == "end_kyoku":
                kind = "open" if opened else "closed"
                c["rounds"] += 1
                c[f"{kind}_rounds"] += 1
                c["win"] += won
                c["deal_in"] += dealt_in
                c["riichi"] += riichi
                c[f"{kind}_win"] += won
                c[f"{kind}_deal_in"] += dealt_in
                c[f"{kind}_delta"] += delta
                c["delta"] += delta
    return c


def summarize_style(c: Counter | dict) -> dict:
    """计数 → 比率。每局：win / deal_in / riichi / call；副露局与门清局：和了率、放铳率、平均得失点。"""
    r = max(c.get("rounds", 0), 1)
    out = {"rounds": int(c.get("rounds", 0)), "win": c.get("win", 0) / r, "deal_in": c.get("deal_in", 0) / r,
           "riichi": c.get("riichi", 0) / r, "call": c.get("open_rounds", 0) / r, "delta": c.get("delta", 0) / r}
    for kind in ("open", "closed"):
        n = max(c.get(f"{kind}_rounds", 0), 1)
        out[kind] = {"win": c.get(f"{kind}_win", 0) / n, "deal_in": c.get(f"{kind}_deal_in", 0) / n,
                     "delta": c.get(f"{kind}_delta", 0) / n}
    return out
