"""评估入口。在 training/selfplay 目录执行：

    python -m mjeval.run --config configs/eval/default.json --out runs/eval/<名字>
    python -m mjeval.run --config configs/eval/default.json --out runs/eval/<名字> \\
        --challenger rl_v2_it500=policy:runs/rl_v2/snapshots/it500.pt          # 加挑战者（与已有结果同一组牌山）
    python -m mjeval.run --config ... --out ... --summary-only                 # 只重写汇总

- 按时间预算跑（budget.hours，--hours 覆盖）：评估单元按格式比例交错排队，时间到就停止派发，等进行中的单元做完再退出。
  任何时刻停下各格式的样本都按比例，所以不需要先标定速度。
- 续跑：重跑同一命令。已写出的 parts 跳过；后加的挑战者只补打它缺的块（对手安排与种子相同）。
- 每张卡一个进程（mjeval.worker）；汇总每分钟更新到 <out>/summary.md。序贯检验开启时，所有挑战者都有结论就提前结束。
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import queue
import time
from pathlib import Path

from .config import iter_units, load
from .stats import summarize, write_summary
from .worker import part_path, worker_main


def parse_challenger(s: str) -> tuple[str, str]:
    name, spec = s.split("=", 1)
    if not name or "/" in name or ":" not in spec:
        raise argparse.ArgumentTypeError(f"挑战者格式是 名字=policy:<路径> 或 名字=mortal:<路径>，收到 {s}")
    return name, spec


def check_run_config(cfg, out: Path):
    """同一个输出目录里种子安排必须一致（否则配对没有意义）；挑战者可以增加。"""
    fp = {"seed_start": cfg.seed_start, "block": cfg.block, "utility": list(cfg.utility),
          "formats": {f.name: {"kind": f.kind, "opponent": f.opponent, "pool": f.pool, "seed_offset": f.seed_offset}
                      for f in cfg.formats},
          "luck": {k: cfg.luck[k] for k in ("enabled", "value_model", "full_max_shanten", "k_other", "k_deal", "draw_seats")}}
    path = out / "run_config.json"
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        for k in ("seed_start", "block", "utility", "luck"):
            if old.get(k) != fp[k]:
                raise SystemExit(f"{out} 里已有的结果用的 {k} 与当前配置不同：{old.get(k)} vs {fp[k]}。换一个输出目录")
        for name, f in fp["formats"].items():
            if name in old["formats"] and old["formats"][name] != f:
                raise SystemExit(f"格式 {name} 的定义与 {out} 里已有的结果不同。改格式名或换输出目录")
        fp["formats"] = old["formats"] | fp["formats"]
    fp["challengers"] = cfg.challengers | (json.loads(path.read_text(encoding="utf-8")).get("challengers", {})
                                           if path.exists() else {})
    path.write_text(json.dumps(fp, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--challenger", type=parse_challenger, action="append", default=[])
    ap.add_argument("--reference", default=None)
    ap.add_argument("--hours", type=float, default=None)
    ap.add_argument("--gpus", default=None, help="逗号分隔的 GPU 编号；cpu = 只用 CPU（测试）；默认读配置（auto = 全部）")
    ap.add_argument("--max-units", type=int, default=0, help="最多派发这么多个单元（测试用，0 = 只看时间）")
    ap.add_argument("--summary-only", action="store_true")
    args = ap.parse_args(argv)

    kwargs = {"path": args.config.resolve(), "challengers": dict(args.challenger) or None, "reference": args.reference,
              "hours": args.hours}
    cfg = load(**kwargs)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.summary_only:
        print(write_summary(cfg, out))
        return
    check_run_config(cfg, out)

    gpus = args.gpus or str(cfg.resources["gpus"])
    if gpus == "auto":
        import torch  # noqa: PLC0415

        gpus = ",".join(str(i) for i in range(torch.cuda.device_count())) or "cpu"
    gpus = gpus.split(",")
    res = cfg.resources
    print(f"挑战者 {list(cfg.challengers)}，参照 {cfg.reference}；格式 "
          + "、".join(f"{f.name}({f.share:g})" for f in cfg.formats)
          + f"；每块 {cfg.block} 个种子 × 4 局；预算 {cfg.hours:g} 小时；GPU {gpus}；运气修正 {'开' if cfg.luck['enabled'] else '关'}",
          flush=True)

    ctx = mp.get_context("spawn")
    tasks, events, stop_flag = ctx.Queue(), ctx.Queue(), ctx.Event()
    procs = [ctx.Process(target=worker_main, args=(g, kwargs, str(out), tasks, events, stop_flag), name=f"eval-gpu{g}")
             for g in gpus]
    for p in procs:
        p.start()

    target_inflight = len(gpus) * (int(res["play_threads"]) + 1)
    units = iter_units(cfg)
    sent = played = parts_done = games_played = 0
    t0 = time.time()
    last_summary = 0.0
    mem: dict = {}
    stopping = False
    errors = []
    alive = len(procs)
    while alive:
        # 派发
        while not stopping and sent - played < target_inflight:
            if args.max_units and sent >= args.max_units:
                stopping = True
                break
            u = next(units)
            if all(part_path(out, u.fmt, c, u.index).exists() for c in cfg.challengers):
                continue
            tasks.put(u)
            sent += 1
        if not stopping and time.time() - t0 > cfg.hours * 3600:
            print("[预算] 时间到，停止派发，等进行中的单元做完", flush=True)
            stopping = True
        if stopping and not stop_flag.is_set():
            stop_flag.set()
            for _ in range(len(gpus) * int(res["play_threads"])):
                tasks.put(None)
        try:
            ev = events.get(timeout=5.0)
        except queue.Empty:
            ev = None
        if ev is not None:
            t = ev["type"]
            if t == "played":
                played += 1
                games_played += ev["games"]
            elif t == "unit" and ev.get("skipped"):
                played += 1
            elif t == "part":
                parts_done += 1
            elif t == "mem":
                mem[ev["gpu"]] = (ev["rss_gb"], ev["queue_gb"])
            elif t == "ready":
                print(f"[进程] GPU {ev['gpu']} 就绪（{ev['device']}）", flush=True)
            elif t == "error":
                errors.append(ev)
                print(f"[错误] GPU {ev['gpu']}: {ev['error']}\n{ev['trace']}", flush=True)
                stopping = True
            elif t == "done":
                alive -= 1
        alive = min(alive, sum(p.is_alive() for p in procs))
        now = time.time()
        if now - last_summary > 60 or alive == 0:
            last_summary = now
            el = (now - t0) / 3600
            extra = {"elapsed_h": el, "units_done": played, "units_inflight": sent - played, "games_played": games_played}
            try:
                write_summary(cfg, out, extra)
            except Exception as e:  # noqa: BLE001  汇总失败不影响评估
                print(f"[汇总] 失败：{e}", flush=True)
            memtxt = "，".join(f"GPU{g} 内存 {r:.1f} GB 队列 {q:.1f} GB" for g, (r, q) in sorted(mem.items()))
            print(f"[{time.strftime('%H:%M:%S')}] {el:.2f} h：对局 {games_played} 局（{games_played / max(now - t0, 1):.2f} 局/秒），"
                  f"单元 {played}/{sent}，结果 {parts_done} 份；{memtxt}", flush=True)
            if cfg.sprt.get("enabled") and not stopping:
                s = summarize(cfg, out)["sprt"]
                if s and all(not r["decision"].startswith("继续") for r in s.values()):
                    print("[序贯检验] 所有挑战者都有结论，提前结束：" + "；".join(f"{c} {r['decision']}" for c, r in s.items()),
                          flush=True)
                    stopping = True
    for p in procs:
        p.join(timeout=60)
    print(write_summary(cfg, out, {"elapsed_h": (time.time() - t0) / 3600, "units_done": played, "units_inflight": 0,
                                   "games_played": games_played}))
    if errors:
        raise SystemExit(f"{len(errors)} 个错误，见上面的日志；修好后重跑同一命令即可续跑")


if __name__ == "__main__":
    main()
