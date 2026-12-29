"""运气修正档位的试跑对比：同一批已保存的牌谱，用几种档位分别做运气修正，比较方差缩小倍数与成本，选默认档。

    python -m mjeval.pilot --out runs/eval/pilot --modes f1k4d16,f0k4d8,f-1k8d16,f8k0d16,f0k0d16c --games 400

档位写法 f<枚举的最大向听>k<其余摸牌抽几张>d<配牌重洗几次>[c]：
- f1k4d16：摸牌前 ≤1 向听时枚举全部牌种，其余抽 4 张，配牌重洗 16 次（四家的摸牌都修正）
- f-1k8d16：从不枚举，每次摸牌都抽 8 张
- 末尾加 c：只修正挑战者自己的摸牌

判断标准是"同样的时间下区间最窄"。时间几乎都花在 CPU 上（对局模拟 + 替换配牌或摸牌后的局面的 v4 观测编码，其中的
单人期望值表很贵）；GPU 的 V_g 打分通常不是瓶颈。设一局对局要 p 核·秒，运气修正的编码要 e 核·秒，方差缩小 r 倍，
则单位时间内的有效局数 ∝ r / (p + e)。p 由同一目录里关闭运气修正跑出来的对局速度估计（run_config 旁的 summary.json），
也可以用 --play-core-sec 直接给。
"""

from __future__ import annotations

import argparse
import gzip
import itertools
import json
import os
import re
import threading
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import DEFAULT_LUCK, SYMMETRIC, resolve_path
from .luck import LuckScorer, encode

MODE_RE = re.compile(r"^f(-?\d+)k(\d+)d(\d+)(c?)$")


def parse_mode(s: str) -> dict:
    m = MODE_RE.match(s)
    if not m:
        raise ValueError(f"档位写法不对：{s}（例：f1k4d16）")
    return {"full_max_shanten": int(m[1]), "k_other": int(m[2]), "k_deal": int(m[3]),
            "draw_seats": "challenger" if m[4] else "all"}


def find_logs(out: Path, games: int) -> list[tuple[Path, dict]]:
    """logs/<格式>/<格式>_<种子>_<座位>_<挑战者>.json.gz，每个（格式, 挑战者）按种子顺序取前 games 局。"""
    rows: dict = {}
    for p in sorted((out / "logs").glob("*/*.json.gz")):
        m = re.match(r"^(.*)_(\d+)_(\d)_(.+)\.json\.gz$", p.name)
        if not m:
            continue
        meta = {"fmt": m[1], "game_seed": int(m[2]), "rotation": int(m[3]), "challenger": m[4]}
        rows.setdefault((meta["fmt"], meta["challenger"]), []).append((p, meta))
    out_rows = []
    for k in sorted(rows):
        out_rows += sorted(rows[k], key=lambda r: (r[1]["game_seed"], r[1]["rotation"]))[:games]
    return out_rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="一次评估的输出目录（需要 logs/）")
    ap.add_argument("--modes", default="f1k4d16,f0k4d8,f-1k8d16,f8k0d16,f0k0d16c")
    ap.add_argument("--games", type=int, default=400, help="每个（格式, 挑战者）取多少局")
    ap.add_argument("--threads", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--reference", default=None, help="配对比较的参照挑战者（默认 run_config 里第一个）")
    ap.add_argument("--play-core-sec", type=float, default=None, help="一局对局的 CPU 核·秒；默认由 summary.json 估计")
    ap.add_argument("--value-model", default=DEFAULT_LUCK["value_model"])
    ap.add_argument("--grp", default=DEFAULT_LUCK["grp"])
    args = ap.parse_args(argv)

    import torch  # noqa: PLC0415

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    logs = find_logs(args.out, args.games)
    if not logs:
        raise SystemExit(f"{args.out}/logs 里没有牌谱（评估配置里 resources.keep_logs 要为 true）")
    texts = []
    for p, meta in logs:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            texts.append((f.read(), meta))
    challengers = sorted({m["challenger"] for _, m in texts})
    ref = args.reference or challengers[0]
    play = args.play_core_sec
    summ = args.out / "summary.json"
    if play is None and summ.exists():
        run = json.loads(summ.read_text(encoding="utf-8")).get("run", {})
        if run.get("games_played") and run.get("elapsed_h"):
            play = (os.cpu_count() or 1) * run["elapsed_h"] * 3600 / run["games_played"]
    print(f"{len(texts)} 局，挑战者 {challengers}，参照 {ref}；对局成本 "
          + (f"{play:.2f} 核·秒/局" if play else "未知（效率列不计算）"), flush=True)

    # 已有的档位结果保留（每个档位单独起一个进程跑，崩了不影响别的档位，见 scripts/eval_pilot.sh）
    pj = args.out / "pilot.json"
    results = json.loads(pj.read_text(encoding="utf-8")) if pj.exists() else {}
    for mode_name in args.modes.split(","):
        luck_cfg = DEFAULT_LUCK | parse_mode(mode_name) | {
            "value_model": resolve_path(args.value_model), "grp": resolve_path(args.grp), "diag_value_models": {}}
        scorer = LuckScorer(luck_cfg, SYMMETRIC, device)
        enc_sec = [0.0]
        lock = threading.Lock()

        def enc(item, luck_cfg=luck_cfg, enc_sec=enc_sec, lock=lock):
            text, meta = item
            t0 = time.thread_time()
            g = encode(text, dict(meta), meta["rotation"], luck_cfg, meta["game_seed"] * 4 + meta["rotation"])
            with lock:
                enc_sec[0] += time.thread_time() - t0
            return g

        t0 = time.time()
        gpu_sec = 0.0
        recs = []
        # 有界提交：编码好的局面（每局几百 MB）不能整批排队等打分，否则内存被撑爆（2026-10-23 在 4080 上被 OOM 杀掉）
        with ThreadPoolExecutor(args.threads) as ex:
            todo = iter(texts)
            pending = deque(ex.submit(enc, item) for item in itertools.islice(todo, args.threads + 2))
            while pending:
                g = pending.popleft().result()
                nxt = next(todo, None)
                if nxt is not None:
                    pending.append(ex.submit(enc, nxt))
                t1 = time.time()
                recs.append(scorer.score(g)["record"])
                gpu_sec += time.time() - t1
                del g
        n = len(recs)
        u = np.array([r["u"] for r in recs])
        uc = np.array([r["u_corr"] for r in recs])
        row = {"games": n, "samples_per_game": float(np.mean([r["n_samples"] for r in recs])),
               "encode_core_sec": enc_sec[0] / n, "score_sec": gpu_sec / n, "wall_sec": (time.time() - t0) / n,
               "var_ratio": float(u.var() / max(uc.var(), 1e-12)), "mean_u": float(u.mean()), "mean_u_corr": float(uc.mean())}
        # 配对：同一（格式, 种子, 座位）上 挑战者 − 参照
        by = {(r["fmt"], r["game_seed"], r["rotation"], r["challenger"]): r for r in recs}
        pairs = [(r, by[(r["fmt"], r["game_seed"], r["rotation"], ref)]) for r in recs
                 if r["challenger"] != ref and (r["fmt"], r["game_seed"], r["rotation"], ref) in by]
        if len(pairs) > 10:
            d = np.array([a["u"] - b["u"] for a, b in pairs])
            dc = np.array([a["u_corr"] - b["u_corr"] for a, b in pairs])
            row["paired_var_ratio"] = float(d.var() / max(dc.var(), 1e-12))
            row["pairs"] = len(pairs)
        r_eff = row.get("paired_var_ratio", row["var_ratio"])
        if play:
            row["efficiency"] = r_eff * play / (play + row["encode_core_sec"])
        results[mode_name] = row
        print(f"{mode_name}: {json.dumps(row, ensure_ascii=False)}", flush=True)
        del scorer

    lines = ["# 运气修正档位试跑\n", f"牌谱 {len(texts)} 局（{args.out}），参照 {ref}。"
             "效率 = 方差缩小倍数 × p / (p + e)：与不做修正相比，同样时间内的有效局数倍数（> 1 才值得）。\n",
             "| 档位 | 局面/局 | 编码 核·秒/局 | 打分 秒/局 | 方差缩小（单局） | 方差缩小（配对差） | 效率 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for k, r in results.items():
        lines.append(f"| {k} | {r['samples_per_game']:.0f} | {r['encode_core_sec']:.2f} | {r['score_sec']:.2f} | "
                     f"{r['var_ratio']:.2f}× | {r.get('paired_var_ratio', float('nan')):.2f}× | "
                     f"{r.get('efficiency', float('nan')):.2f} |")
    text = "\n".join(lines) + "\n"
    (args.out / "pilot.md").write_text(text, encoding="utf-8")
    (args.out / "pilot.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
