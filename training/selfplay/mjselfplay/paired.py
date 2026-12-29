"""同一组牌山上评估几个挑战者，并与基线配对比较（rl_v3 每段训练之后用）。

    python -m mjselfplay.paired --champion mortal:../../models/baselines/mortal_community/mortal_582500.pth \\
        --challenger rl_v1=policy:../../models/policy/rl_v1_20261019.pt --challenger seg1=policy:runs/rl_v3/ema_last.pt \\
        --baseline rl_v1 --seeds 8000 --out runs/rl_v3/eval

- 每个挑战者 duplicate 1v3 对同一个对手（evaluate.duplicate_eval），种子块相同，可以逐块配对；
- 结果按名字存成 <out>/<名字>.json；同名、同一组种子的结果已经有了就直接用（基线只评一次，之后每段只评新的）；
- 对局线程：每张卡 threads_per_device 个，每个线程一对引擎实例（挑战者贪心）；
- 汇总写 <out>/summary.md：平均顺位、名次分布、打法、与基线的配对差（负数 = 比基线好）。
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from .evaluate import duplicate_eval, make_engine, paired_difference


def _devices(text: str) -> list[torch.device]:
    if not torch.cuda.is_available():
        return [torch.device("cpu")]
    out = [torch.device(d.strip()) for d in text.split(",") if d.strip()]
    return [d for d in out if d.index is None or d.index < torch.cuda.device_count()] or [torch.device("cuda:0")]


def evaluate_one(spec: str, champion: str, devices, threads_per_device: int, seed_start: int, seeds: int, block: int,
                 log_root: Path) -> dict:
    slots = [devices[k % len(devices)] for k in range(len(devices) * max(1, threads_per_device))]
    ch = [make_engine(spec, d, f"challenger{k}") for k, d in enumerate(slots)]
    op = [make_engine(champion, d, f"champion{k}") for k, d in enumerate(slots)]
    try:
        return duplicate_eval(ch, op, seed_start=seed_start, n_seeds=seeds, block=block, log_root=log_root)
    finally:
        del ch, op  # 下一个挑战者之前释放显存（每个引擎有自己的 CUDA Graph 与锁页缓冲区）
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def summary_md(results: dict, baseline: str | None, champion: str) -> str:
    lines = [f"# 配对评估（duplicate 1v3 对 `{champion}`）\n",
             "平均顺位 2.5 = 与对手持平，越低越好；区间为 95%，按种子块间方差算。配对差为 挑战者 − 基线，负数表示挑战者更好。\n",
             "| 挑战者 | 局数 | 平均顺位 | 一 / 二 / 三 / 四位 | 和了 | 放铳 | 立直 | 副露 | 与基线的配对差 |",
             "|---|---:|---:|---|---:|---:|---:|---:|---:|"]
    for name, r in results.items():
        st = r["style"]
        if baseline and name != baseline and baseline in results:
            d = paired_difference(r, results[baseline])
            diff = f"{d['diff']:+.4f} ± {d['ci95']:.4f}"
        else:
            diff = "—"
        lines.append(f"| {name} | {r['games']} | {r['avg_rank']:.4f} ± {r['ci95']:.4f} | "
                     f"{' / '.join(f'{x:.3f}' for x in r['rank_rate'])} | {st['win']:.3f} | {st['deal_in']:.3f} | "
                     f"{st['riichi']:.3f} | {st['call']:.3f} | {diff} |")
    if baseline in results:
        lines.append("")
        for name, r in results.items():
            if name == baseline:
                continue
            d = paired_difference(r, results[baseline])
            verdict = ("显著好于基线" if d["diff"] + d["ci95"] < 0 else "显著差于基线" if d["diff"] - d["ci95"] > 0
                       else "与基线的差在区间内")
            lines.append(f"- {name}：{verdict}（{d['diff']:+.4f} ± {d['ci95']:.4f}）")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--champion", required=True, help="对手，'mortal:<路径>' 或 'policy:<路径>'")
    ap.add_argument("--challenger", action="append", required=True, help="名字=规格，可重复")
    ap.add_argument("--baseline", default=None, help="配对比较的基线（挑战者名字之一）")
    ap.add_argument("--seeds", type=int, default=8000, help="种子数（局数 = 4 × 种子数）")
    ap.add_argument("--seed-start", type=int, default=5_000_000, help="与训练、训练内评估的牌山都不重叠")
    ap.add_argument("--block", type=int, default=25)
    ap.add_argument("--devices", default="cuda:0,cuda:1")
    ap.add_argument("--threads-per-device", type=int, default=2)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    devices = _devices(args.devices)
    key = {"champion": args.champion, "seed_start": args.seed_start, "n_seeds": args.seeds, "block": args.block}
    results = {}
    for item in args.challenger:
        name, spec = item.split("=", 1)
        path = args.out / f"{name}.json"
        if path.exists():
            old = json.loads(path.read_text(encoding="utf-8"))
            if all(old.get(k) == v for k, v in key.items()) and old.get("spec") == spec:
                print(f"[评估] {name}：已有结果，直接用", flush=True)
                results[name] = old
                continue
        t0 = time.time()
        print(f"[评估] {name} = {spec}：{4 * args.seeds} 局", flush=True)
        r = evaluate_one(spec, args.champion, devices, args.threads_per_device, args.seed_start, args.seeds, args.block,
                         args.out)
        r |= key | {"spec": spec, "seconds": time.time() - t0}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(r, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        tmp.replace(path)
        results[name] = r
        print(f"[评估] {name}：平均顺位 {r['avg_rank']:.4f} ± {r['ci95']:.4f}，{r['seconds'] / 60:.0f} 分钟", flush=True)
    text = summary_md(results, args.baseline, args.champion)
    (args.out / "summary.md").write_text(text, encoding="utf-8")
    print(text, flush=True)


if __name__ == "__main__":
    main()
