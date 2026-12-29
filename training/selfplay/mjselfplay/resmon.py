"""资源采样与按训练阶段汇总（Linux 服务器用；只读 /proc 与 nvidia-smi，不需要额外的包）。

    python -m mjselfplay.resmon sample --pid <训练进程> --out res.jsonl            # 每秒一行，进程结束即停
    python -m mjselfplay.resmon summary --metrics metrics.jsonl --res res.jsonl --out summary.md \\
        --threads <out>/trace/threads.json                                             # 可选：逐线程 CPU 对上 Python 线程名

采样内容：整机 CPU 利用率与逐核利用率、训练进程（含子进程）占用的 CPU 核数与各线程的忙碌程度、
内存（进程常驻、系统可用、swap）、磁盘读写、每张 GPU 的利用率 / 显存 / 功耗 / 频率。
汇总按 train_rl 每次迭代记录的阶段时间点（metrics.jsonl 的 phases）把采样分到各阶段，
回答"每个阶段谁在忙、谁在等"：例如对局阶段 CPU 只用了几个核、GPU 空着，就是对局模拟没有并行起来。
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
from collections import defaultdict
from pathlib import Path

PROC = Path("/proc")
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100
GPU_FIELDS = ["index", "utilization.gpu", "utilization.memory", "memory.used", "memory.total", "power.draw",
              "clocks.sm", "temperature.gpu"]
# train_rl 记录的阶段（按时间先后）；snapshot_eval 只在存快照 / 评估的迭代里有实际耗时
PHASE_ORDER = ["play", "encode", "critic_sync", "attach", "advantage", "branch", "ppo", "submit", "record", "snapshot_eval"]
PHASE_NAMES = {"play": "对局", "encode": "牌谱编码", "critic_sync": "等重训并同步", "attach": "模型打分",
               "advantage": "优势与监控", "branch": "分叉推演", "ppo": "PPO", "submit": "交给重训", "record": "清理",
               "snapshot_eval": "快照与评估"}


# ---------------------------------------------------------------- /proc 解析
def parse_cpu_times(text: str) -> dict[str, tuple[int, int]]:
    """/proc/stat → {"cpu": (忙, 总), "cpu0": ...}，单位 jiffies（累计值）。"""
    out = {}
    for line in text.splitlines():
        if not line.startswith("cpu"):
            continue
        name, *vals = line.split()
        v = [int(x) for x in vals]
        idle = v[3] + (v[4] if len(v) > 4 else 0)  # idle + iowait
        total = sum(v[:8])  # 不含 guest（已算在 user 里）
        out[name] = (total - idle, total)
    return out


def parse_meminfo(text: str) -> dict[str, float]:
    """/proc/meminfo → GB。"""
    kv = {}
    for line in text.splitlines():
        k, _, rest = line.partition(":")
        parts = rest.split()
        if parts:
            kv[k] = int(parts[0]) / 2**20
    return {"mem_total_gb": kv.get("MemTotal", 0.0), "mem_available_gb": kv.get("MemAvailable", 0.0),
            "swap_used_gb": kv.get("SwapTotal", 0.0) - kv.get("SwapFree", 0.0)}


def parse_task_stat(text: str) -> tuple[int, int, int]:
    """/proc/<pid>/stat → (ppid, utime + stime jiffies, rss 页数)。进程名里可能有空格和括号，所以从最后一个 ')' 后切。"""
    rest = text[text.rindex(")") + 2:].split()
    # rest[0] = state，rest[1] = ppid，utime / stime 是第 14 / 15 个字段 → rest[11] / rest[12]，rss 是第 24 个 → rest[21]
    return int(rest[1]), int(rest[11]) + int(rest[12]), int(rest[21])


def parse_diskstats(text: str) -> tuple[int, int]:
    """/proc/diskstats → 整盘（不含分区、loop、ram）累计读 / 写扇区数。"""
    rd = wr = 0
    for line in text.splitlines():
        f = line.split()
        if len(f) < 10:
            continue
        name = f[2]
        if name.startswith(("loop", "ram", "dm-", "md")):
            continue
        if name[-1].isdigit() and not name.startswith("nvme"):  # sda1 这类分区
            continue
        if name.startswith("nvme") and "p" in name[4:]:  # nvme0n1p1 这类分区
            continue
        rd += int(f[5])
        wr += int(f[9])
    return rd, wr


def parse_gpu_csv(text: str) -> list[dict]:
    gpus = []
    for line in text.strip().splitlines():
        vals = [x.strip() for x in line.split(",")]
        if len(vals) != len(GPU_FIELDS):
            continue
        g = {}
        for k, v in zip(GPU_FIELDS, vals):
            try:
                g[k] = float(v)
            except ValueError:
                g[k] = None
        gpus.append(g)
    return gpus


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def process_tree(root: int) -> list[int]:
    """root 及其所有后代进程。"""
    children = defaultdict(list)
    for d in PROC.iterdir():
        if d.name.isdigit():
            text = _read(d / "stat")
            if text:
                try:
                    children[parse_task_stat(text)[0]].append(int(d.name))
                except (ValueError, IndexError):
                    pass
    tree, stack = [], [root]
    while stack:
        p = stack.pop()
        tree.append(p)
        stack.extend(children.get(p, []))
    return tree


def thread_times(pids: list[int]) -> tuple[dict[tuple[int, int], int], int]:
    """各线程累计 CPU jiffies，以及整棵进程树的常驻页数。"""
    times, rss = {}, 0
    for pid in pids:
        text = _read(PROC / str(pid) / "stat")
        if text:
            try:
                rss += parse_task_stat(text)[2]
            except (ValueError, IndexError):
                pass
        task = PROC / str(pid) / "task"
        try:
            tids = list(task.iterdir())
        except OSError:
            continue
        for t in tids:
            text = _read(t / "stat")
            if text:
                try:
                    times[(pid, int(t.name))] = parse_task_stat(text)[1]
                except (ValueError, IndexError):
                    pass
    return times, rss


def query_gpus() -> list[dict]:
    if not shutil.which("nvidia-smi"):
        return []
    try:
        r = subprocess.run(["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        return parse_gpu_csv(r.stdout)
    except (OSError, subprocess.TimeoutExpired):
        return []


# ---------------------------------------------------------------- 采样
def sample(pid: int, out: Path, interval: float = 1.0):
    page_gb = os.sysconf("SC_PAGE_SIZE") / 2**30
    prev_cpu = parse_cpu_times(_read(PROC / "stat"))
    prev_disk = parse_diskstats(_read(PROC / "diskstats"))
    prev_thr, _ = thread_times(process_tree(pid))
    prev_t = time.time()
    with out.open("a", encoding="utf-8") as f:
        while (PROC / str(pid)).exists():
            time.sleep(interval)
            now = time.time()
            dt = now - prev_t
            cpu = parse_cpu_times(_read(PROC / "stat"))
            per_core = []
            for name in sorted((k for k in cpu if k != "cpu"), key=lambda k: int(k[3:])):
                b0, t0 = prev_cpu.get(name, cpu[name])
                b1, t1 = cpu[name]
                per_core.append(round(100 * (b1 - b0) / max(1, t1 - t0), 1))
            b0, t0 = prev_cpu["cpu"]
            b1, t1 = cpu["cpu"]
            disk = parse_diskstats(_read(PROC / "diskstats"))
            thr, rss_pages = thread_times(process_tree(pid))
            # 每个线程这一秒用了多少个核（1.0 = 一个核跑满）
            per_tid = {k: (thr[k] - prev_thr.get(k, thr[k])) / CLK_TCK / dt for k in thr}
            busy = sorted(per_tid.values(), reverse=True)
            row = {
                "t": now,
                "cpu_pct": round(100 * (b1 - b0) / max(1, t1 - t0), 1),
                "cpu_cores": per_core,
                "proc_cores": round(sum(busy), 2),  # 训练进程树一共用了多少个核
                "threads_busy50": sum(1 for x in busy if x > 0.5),  # 忙碌（> 半个核）的线程数
                "top_threads": [round(x, 2) for x in busy[:8]],
                # 用了超过 0.05 个核的线程：系统线程号 → 核数（汇总时用 trace/threads.json 对上 Python 线程名）
                "tids": {str(tid): round(x, 2) for (_, tid), x in per_tid.items() if x > 0.05},
                "proc_rss_gb": round(rss_pages * page_gb, 2),
                **{k: round(v, 2) for k, v in parse_meminfo(_read(PROC / "meminfo")).items()},
                "disk_read_mbs": round((disk[0] - prev_disk[0]) * 512 / 2**20 / dt, 1),
                "disk_write_mbs": round((disk[1] - prev_disk[1]) * 512 / 2**20 / dt, 1),
                "loadavg": float(_read(PROC / "loadavg").split()[0] or 0),
                "gpus": query_gpus(),
            }
            f.write(json.dumps(row) + "\n")
            f.flush()
            prev_cpu, prev_disk, prev_thr, prev_t = cpu, disk, thr, now


# ---------------------------------------------------------------- 汇总
def phase_windows(record: dict) -> list[tuple[str, float, float]]:
    """一次迭代的 phases（各阶段开始时间）→ [(阶段, 开始, 结束)]。"""
    ph = record.get("phases") or {}
    marks = [(k, ph[k]) for k in PHASE_ORDER if k in ph]
    end = ph.get("end")
    out = []
    for i, (k, t) in enumerate(marks):
        t_next = marks[i + 1][1] if i + 1 < len(marks) else end
        if t_next is not None and t_next > t:
            out.append((k, t, t_next))
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else float("nan")


def thread_group(name: str) -> str:
    """Python 线程名 → 组名：去掉结尾的编号（play0、play1 → play）。"""
    return name.rstrip("0123456789_") or name


def thread_table(by_phase: dict, threads: dict[str, int]) -> list[str]:
    """各阶段里每组线程平均用了几个核。没有 Python 名字的线程（Rust 的 rayon 线程、CUDA 驱动线程等）归为"原生"。"""
    names = {str(tid): thread_group(n) for n, tid in threads.items()}
    groups: set[str] = set()
    table = {}
    for k, ss in by_phase.items():
        tot: dict[str, float] = defaultdict(float)
        for smp in ss:
            for tid, cores in smp.get("tids", {}).items():
                tot[names.get(tid, "原生（无 Python 名字）")] += cores
        if ss:
            table[k] = {g: v / len(ss) for g, v in tot.items()}
            groups |= set(table[k])
    if not groups:
        return []
    cols = sorted(groups, key=lambda g: -sum(t.get(g, 0.0) for t in table.values()))[:10]
    lines = ["## 各阶段逐线程用核（resmon 的线程 CPU × trace/threads.json 的线程名）", "",
             "| 阶段 | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for k in [*PHASE_ORDER, "全程"]:
        if k in table:
            lines.append(f"| {PHASE_NAMES.get(k, k)} | " + " | ".join(f"{table[k].get(g, 0.0):.2f}" for g in cols) + " |")
    return lines + ["", "数字是这一阶段平均用了几个核；MainThread 是训练主循环，原生线程多为 libriichi / mjvalue_rs 的 rayon 编码线程。", ""]


def summarize(metrics: list[dict], res: list[dict], n_cores: int | None = None, threads: dict | None = None) -> str:
    recs = [r for r in metrics if r.get("phases")]
    if not recs:
        return "metrics.jsonl 里没有 phases（训练代码太旧，或一次迭代都没跑完）\n"
    n_cores = n_cores or (len(res[0]["cpu_cores"]) if res else 0)
    n_gpu = max((len(s["gpus"]) for s in res), default=0)
    by_phase = defaultdict(list)  # 阶段 → 采样
    dur = defaultdict(list)
    for r in recs:
        for k, a, b in phase_windows(r):
            dur[k].append(b - a)
            by_phase[k] += [s for s in res if a <= s["t"] < b]
    first = min(r["phases"]["play"] for r in recs)
    last = max(r["phases"].get("end", r["phases"]["play"]) for r in recs)
    by_phase["全程"] = [s for s in res if first <= s["t"] < last]
    total_time = sum(sum(v) for v in dur.values())

    lines = [f"# 资源与阶段汇总（{len(recs)} 次迭代，{len(res)} 个采样点，{n_cores} 个逻辑核，{n_gpu} 张 GPU）", ""]
    games = sum(r.get("games", 0) for r in recs)
    samples = sum(r.get("samples", 0) for r in recs)
    lines += [f"- 每次迭代平均 {total_time / len(recs):.0f} 秒；共 {games} 局、{samples} 个学习者样本；"
              f"折合每小时 {games / max(total_time, 1e-9) * 3600:,.0f} 局", ""]

    head = "| 阶段 | 平均秒数 | 占比 | 整机 CPU% | 进程用核 | 忙线程数 | " + " | ".join(
        f"GPU{i} 利用率% | GPU{i} 显存 GB" for i in range(n_gpu)) + " | 进程内存 GB | 可用内存 GB | 磁盘读 MB/s |"
    lines += [head, "|" + "---|" * (head.count("|") - 1)]
    for k in [*PHASE_ORDER, "全程"]:
        ss = by_phase.get(k, [])
        if k != "全程" and not dur.get(k):
            continue
        d = _mean(dur[k]) if k != "全程" else total_time / len(recs)
        share = (sum(dur[k]) / total_time * 100) if k != "全程" and total_time else 100.0
        gcols = []
        for i in range(n_gpu):
            gcols += [f"{_mean([s['gpus'][i]['utilization.gpu'] for s in ss if len(s['gpus']) > i]):.0f}",
                      f"{_mean([s['gpus'][i]['memory.used'] for s in ss if len(s['gpus']) > i]) / 1024:.1f}"]
        lines.append(f"| {PHASE_NAMES.get(k, k)} | {d:.1f} | {share:.0f}% | {_mean([s['cpu_pct'] for s in ss]):.0f} | "
                     f"{_mean([s['proc_cores'] for s in ss]):.1f} | {_mean([s['threads_busy50'] for s in ss]):.1f} | "
                     + " | ".join(gcols) + f" | {max((s['proc_rss_gb'] for s in ss), default=float('nan')):.1f} | "
                     f"{min((s['mem_available_gb'] for s in ss), default=float('nan')):.1f} | "
                     f"{_mean([s['disk_read_mbs'] for s in ss]):.0f} |")
    lines += ["", "进程用核 = 训练进程（含子进程）这段时间平均用了几个核；忙线程数 = 平均有几个线程用了超过半个核。"
              "进程内存取该阶段最大值，可用内存取最小值。", ""]

    # 对局：按对手类型的吞吐
    per_opp = defaultdict(lambda: [0, 0.0])
    for r in recs:
        for p in r.get("plays", []):
            key = "self（四席都是学习者）" if p["opponent"] == "self" else (
                "snapshot" if p["opponent"].startswith("snapshot") else p["opponent"])
            per_opp[key][0] += p["games"]
            per_opp[key][1] += p["sec"]
    slots = {p.get("slot", 0) for r in recs for p in r.get("plays", [])}
    if per_opp:
        if len(slots) > 1:
            lines += [f"{len(slots)} 个对局线程同时跑，下表的秒数与局/秒是单个线程的；整体吞吐看上面的每小时局数", ""]
        lines += ["| 对局对手 | 局数 | 秒数 | 局/秒 |", "|---|---:|---:|---:|"]
        for k, (g, s) in sorted(per_opp.items()):
            lines.append(f"| {k} | {g} | {s:.0f} | {g / max(s, 1e-9):.2f} |")
        lines.append("")

    # 第二张卡（在线重训）与主线程的重叠
    waits = [r.get("critic", {}).get("main_wait_seconds") for r in recs]
    secs = [r.get("critic", {}).get("seconds") for r in recs]
    if any(x is not None for x in secs):
        lines += [f"- 在线重训：每批平均 {_mean(secs):.0f} 秒，主线程平均空等 {_mean(waits):.1f} 秒", ""]
    if threads:
        lines += thread_table(by_phase, threads)
    peak = max(res, key=lambda s: s["proc_rss_gb"]) if res else None
    if peak:
        lines += [f"- 内存峰值：进程 {peak['proc_rss_gb']:.1f} GB，此时系统可用 {peak['mem_available_gb']:.1f} GB，"
                  f"swap 已用 {peak['swap_used_gb']:.1f} GB", ""]
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("sample")
    a.add_argument("--pid", type=int, required=True)
    a.add_argument("--out", type=Path, required=True)
    a.add_argument("--interval", type=float, default=1.0)
    b = sub.add_parser("summary")
    b.add_argument("--metrics", type=Path, required=True)
    b.add_argument("--res", type=Path, required=True)
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--threads", type=Path, default=None, help="trace/threads.json（线程名 → 系统线程号）")
    args = ap.parse_args(argv)
    if args.cmd == "sample":
        sample(args.pid, args.out, args.interval)
    else:
        load = lambda p: [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]  # noqa: E731
        threads = (json.loads(args.threads.read_text(encoding="utf-8"))
                   if args.threads is not None and args.threads.exists() else None)
        text = summarize(load(args.metrics), load(args.res), threads=threads)
        args.out.write_text(text, encoding="utf-8")
        print(text)


if __name__ == "__main__":
    main()
