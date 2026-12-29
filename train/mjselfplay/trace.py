"""运行时诊断：函数耗时、线程栈采样、内存增长、崩溃与卡死时的 Python 栈（服务器长跑用；只用标准库与 /proc）。

和 resmon 分工：resmon 是另一个进程，每隔几秒从外面看 CPU / 内存 / GPU；本模块在训练进程里面，回答"时间花在哪个函数、
哪个线程在算、哪个线程在等、内存涨在哪"。两者都按时间戳记录，汇总时可以对齐。

    tracer = Tracer(out_dir)          # 打开 faulthandler（段错误、abort 时把所有线程的 Python 栈写进 faulthandler.log）
    tracer.start()                    # 开栈采样线程
    with tracer.span("play"): ...     # 记一段的墙钟时间与本线程 CPU 时间
    tracer.heartbeat()                # 每次迭代调用：超过 hang_minutes 没有心跳就把所有线程的栈写进 faulthandler.log
    tracer.memory(iteration)          # 内存快照（进程常驻、匿名页、CUDA 显存、Python 对象按类型计数）
    tracer.dump()                     # 写 trace/ 下的汇总（也会定期自动写）

输出（out_dir/trace/）：
- faulthandler.log：崩溃（SIGSEGV / SIGABRT / SIGBUS / SIGFPE）或卡死时所有线程的 Python 栈。原生代码（Rust / CUDA）里崩溃时，
  崩溃线程如果是 Rust 的 rayon 线程就没有 Python 帧，但其他线程的栈会显示 Python 当时在调用哪个原生函数
- spans.jsonl / spans_summary.json：每段的开始、墙钟秒数、本线程 CPU 秒数。CPU / 墙钟 ≈ 1 是本线程在算；≈ 0 是在等
  （GPU、锁、其他线程，或者原生代码释放了 GIL、用自己的线程在算——这时看 resmon 里进程整体用了几个核）
- stacks.json：每个线程按函数统计的采样次数（默认每秒 5 次），以及采样时这个线程在不在用 CPU（读 /proc 的线程 CPU 时间）
- memory.jsonl：内存快照；"Python 对象没涨、常驻内存在涨"说明泄漏在原生代码里
- threads.json：Python 线程名 → 系统线程号（resmon 的逐线程 CPU 用它对上名字）

环境变量 MJ_TRACEMALLOC=<帧数> 打开 tracemalloc（Python 层分配按调用栈统计增长，有一定开销，默认关）。
"""

from __future__ import annotations

import ctypes
import faulthandler
import gc
import json
import os
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path

OWN_PACKAGES = ("mjselfplay", "mjeval", "mjvalue", "mjpolicy", "mjgrp")
CLK_TCK = os.sysconf("SC_CLK_TCK") if hasattr(os, "sysconf") else 100


def _thread_cpu_jiffies(native_id: int) -> int | None:
    """/proc/self/task/<tid>/stat 的 utime + stime（Linux）；其他平台返回 None。"""
    try:
        text = Path(f"/proc/self/task/{native_id}/stat").read_text()
        rest = text[text.rindex(")") + 2:].split()
        return int(rest[11]) + int(rest[12])
    except (OSError, ValueError, IndexError):
        return None


def _frame_key(frame) -> tuple[str, str]:
    """(最内层帧, 最内层的本项目帧)，形如 "函数 (文件:行)"。本项目帧找不到时用最内层帧。"""
    leaf = f"{frame.f_code.co_name} ({Path(frame.f_code.co_filename).name}:{frame.f_lineno})"
    f = frame
    while f is not None:
        fn = f.f_code.co_filename.replace("\\", "/")
        if any(f"/{p}/" in fn for p in OWN_PACKAGES):
            parts = fn.split("/")
            return leaf, f"{f.f_code.co_name} ({'/'.join(parts[-2:])}:{f.f_lineno})"
        f = f.f_back
    return leaf, leaf


def memory_snapshot() -> dict:
    """进程常驻内存、匿名页、swap（/proc/self/smaps_rollup 与 status），GB。"""
    out = {}
    for name, fields in (("/proc/self/smaps_rollup", ("Rss", "Anonymous", "Swap")),
                         ("/proc/self/status", ("VmRSS", "VmHWM", "Threads"))):
        try:
            for line in Path(name).read_text().splitlines():
                k, _, v = line.partition(":")
                if k in fields:
                    parts = v.split()
                    out[k] = int(parts[0]) / 2**20 if len(parts) > 1 else int(parts[0])
        except (OSError, ValueError):
            pass
    return out


class _Mallinfo2(ctypes.Structure):
    _fields_ = [(k, ctypes.c_size_t) for k in ("arena", "ordblks", "smblks", "hblks", "hblkhd", "usmblks", "fsmblks",
                                                "uordblks", "fordblks", "keepcost")]


def malloc_stats() -> dict:
    """glibc 堆（mallinfo2，GB）：in_use 是还在用的，free 是堆里已释放但没还给系统的（碎片），mmap 是大块直接映射的。
    Rust 扩展改用系统分配器后，它们的内存也在这里；不是 glibc（Windows 本机）时返回空。"""
    try:
        libc = ctypes.CDLL("libc.so.6")
        libc.mallinfo2.restype = _Mallinfo2
        m = libc.mallinfo2()
    except (OSError, AttributeError):
        return {}
    gb = 2 ** 30
    return {"in_use_gb": m.uordblks / gb, "free_gb": m.fordblks / gb, "mmap_gb": m.hblkhd / gb, "arena_gb": m.arena / gb}


def python_objects(top: int = 15) -> dict:
    """Python 对象按类型计数，以及 numpy 数组与 CPU 上的 torch 张量占的字节数（GB）。只在快照时调用（要遍历所有对象）。"""
    counts: Counter = Counter()
    np_bytes = torch_bytes = 0
    n_np = n_torch = 0
    try:
        import numpy as np  # noqa: PLC0415
    except ImportError:
        np = None
    torch = sys.modules.get("torch")
    for o in gc.get_objects():
        t = type(o)
        counts[t.__name__] += 1
        if np is not None and t is np.ndarray and o.base is None:
            np_bytes += o.nbytes
            n_np += 1
        elif torch is not None and issubclass(t, torch.Tensor):  # 用类型判断：isinstance 会碰到已弃用对象的属性告警
            try:
                if o.device.type == "cpu" and o._base is None:
                    torch_bytes += o.untyped_storage().nbytes()
                    n_torch += 1
            except (RuntimeError, AttributeError):
                pass
    return {"types": dict(counts.most_common(top)), "numpy_arrays": n_np, "numpy_gb": np_bytes / 2**30,
            "torch_cpu_tensors": n_torch, "torch_cpu_gb": torch_bytes / 2**30, "gc_objects": sum(counts.values())}


class Tracer:
    def __init__(self, out_dir: Path, *, stack_hz: float = 5.0, hang_minutes: float = 30.0, dump_every: float = 300.0,
                 hang_exit: bool = False):
        self.dir = Path(out_dir) / "trace"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.stack_hz, self.hang_seconds, self.dump_every = stack_hz, hang_minutes * 60, dump_every
        # hang_exit：超时写完栈后直接退出进程（退出码 1），交给外面的脚本续训。faulthandler 的计时线程是原生线程，
        # Python 线程卡在 CUDA 调用里（rl_v5 3090 整卡卡死）也能退出；不退出的话进程会一直挂着，白白占掉剩下的训练时间
        self.hang_exit = hang_exit
        self._fh = open(self.dir / "faulthandler.log", "a", encoding="utf-8")  # noqa: SIM115  进程结束前一直开着
        self._fh.write(f"\n==== pid {os.getpid()} 启动 {time.strftime('%F %T')} ====\n")
        self._fh.flush()
        faulthandler.enable(file=self._fh, all_threads=True)
        if hasattr(signal, "SIGUSR1"):  # kill -USR1 <pid>：随时把所有线程的栈写进 faulthandler.log
            faulthandler.register(signal.SIGUSR1, file=self._fh, all_threads=True)
        self._spans = open(self.dir / "spans.jsonl", "a", encoding="utf-8")  # noqa: SIM115
        self._agg: dict[str, list[float]] = defaultdict(lambda: [0, 0.0, 0.0, 0.0])  # 次数, 墙钟, CPU, 最长
        self._stacks: dict[str, Counter] = defaultdict(Counter)
        self._running: dict[str, Counter] = defaultdict(Counter)
        self._threads: dict[str, int] = {}
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._sampler: threading.Thread | None = None
        self._last_dump = time.time()
        self._mem0: dict | None = None
        nframes = int(os.environ.get("MJ_TRACEMALLOC", "0") or 0)
        self._tm0 = None
        if nframes > 0:
            import tracemalloc  # noqa: PLC0415

            tracemalloc.start(nframes)
            self._tm0 = tracemalloc.take_snapshot()

    # ------------------------------------------------------------ 段计时
    @contextmanager
    def span(self, name: str, **info):
        t0, c0 = time.time(), time.thread_time()
        try:
            yield
        finally:
            wall, cpu = time.time() - t0, time.thread_time() - c0
            th = threading.current_thread().name
            with self._lock:
                a = self._agg[name]
                a[0] += 1
                a[1] += wall
                a[2] += cpu
                a[3] = max(a[3], wall)
                self._spans.write(json.dumps({"name": name, "thread": th, "t": t0, "wall": round(wall, 4),
                                              "cpu": round(cpu, 4), **info}, ensure_ascii=False) + "\n")

    def heartbeat(self):
        """卡死看门狗：重新计时，hang_minutes 内没有下一次心跳就把所有线程的栈写进 faulthandler.log
        （之后每隔同样时间再写；hang_exit 时写完就退出进程）。"""
        faulthandler.dump_traceback_later(self.hang_seconds, repeat=not self.hang_exit, file=self._fh,
                                          exit=self.hang_exit)
        if time.time() - self._last_dump > self.dump_every:
            self.dump()

    # ------------------------------------------------------------ 栈采样
    def start(self):
        if self._sampler is None and self.stack_hz > 0:
            self._sampler = threading.Thread(target=self._sample_loop, name="trace_sampler", daemon=True)
            self._sampler.start()
        return self

    def _sample_loop(self):
        period = 1.0 / self.stack_hz
        prev_cpu: dict[int, int] = {}
        prev_t = time.time()
        me = threading.get_ident()
        while not self._stop.wait(period):
            now = time.time()
            frames = sys._current_frames()  # noqa: SLF001
            threads = {t.ident: t for t in threading.enumerate()}
            with self._lock:
                for ident, frame in frames.items():
                    if ident == me:
                        continue
                    t = threads.get(ident)
                    name = t.name if t is not None else f"thread-{ident}"
                    nid = getattr(t, "native_id", None)
                    if nid is not None:
                        self._threads[name] = nid
                    _, own = _frame_key(frame)
                    self._stacks[name][own] += 1
                    cpu = _thread_cpu_jiffies(nid) if nid is not None else None
                    if cpu is not None:
                        busy = (cpu - prev_cpu.get(nid, cpu)) / CLK_TCK / max(now - prev_t, 1e-6)
                        prev_cpu[nid] = cpu
                        if busy > 0.5:
                            self._running[name][own] += 1
            prev_t = now

    # ------------------------------------------------------------ 内存
    def memory(self, iteration: int | None = None, objects: bool = True) -> dict:
        rec = {"t": time.time(), "iteration": iteration, **memory_snapshot()}
        torch = sys.modules.get("torch")
        if torch is not None and torch.cuda.is_available():
            rec["cuda"] = {f"cuda:{i}": {"allocated_gb": torch.cuda.memory_allocated(i) / 2**30,
                                         "reserved_gb": torch.cuda.memory_reserved(i) / 2**30,
                                         "max_allocated_gb": torch.cuda.max_memory_allocated(i) / 2**30}
                           for i in range(torch.cuda.device_count())}
            try:  # CUDA 锁页内存缓存（只增不减；算在匿名页里）
                hs = torch.cuda.host_memory_stats()
                rec["cuda_host_gb"] = {k: v / 2**30 for k, v in hs.items() if "bytes" in k and k.endswith(".current")}
            except (AttributeError, RuntimeError):
                pass
        rec["malloc"] = malloc_stats()
        if objects:
            rec["python"] = python_objects()
            if self._mem0 is None:
                self._mem0 = rec["python"]
            else:
                base = self._mem0["types"]
                rec["python"]["type_growth"] = dict(Counter({k: v - base.get(k, 0) for k, v in rec["python"]["types"].items()
                                                             if v - base.get(k, 0) > 0}).most_common(10))
        if self._tm0 is not None:
            import tracemalloc  # noqa: PLC0415

            snap = tracemalloc.take_snapshot()
            rec["tracemalloc_growth"] = [
                {"size_mb": s.size_diff / 2**20, "count": s.count_diff,
                 "where": [f"{fr.filename.replace(chr(92), '/').split('/')[-1]}:{fr.lineno}" for fr in s.traceback]}
                for s in snap.compare_to(self._tm0, "traceback")[:15]]
        with (self.dir / "memory.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    # ------------------------------------------------------------ 汇总
    def dump(self):
        with self._lock:
            self._spans.flush()
            spans = {k: {"count": int(v[0]), "wall_s": round(v[1], 2), "cpu_s": round(v[2], 2),
                         "cpu_per_wall": round(v[2] / v[1], 3) if v[1] > 0 else None, "max_s": round(v[3], 2)}
                     for k, v in sorted(self._agg.items(), key=lambda kv: -kv[1][1])}
            stacks = {}
            for th, c in self._stacks.items():
                total = sum(c.values())
                run = self._running.get(th, Counter())
                stacks[th] = {"samples": total, "top": [
                    {"where": k, "share": round(n / total, 4), "running_share": round(run.get(k, 0) / n, 3)}
                    for k, n in c.most_common(25)]}
            threads = dict(self._threads)
        for name, obj in (("spans_summary.json", spans), ("stacks.json", stacks), ("threads.json", threads)):
            tmp = self.dir / (name + ".tmp")
            tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
            tmp.replace(self.dir / name)
        self._last_dump = time.time()

    def close(self):
        """停采样、写汇总、关文件；faulthandler 改回写 stderr（进程还会继续运行时，例如测试里连续训练几次）。"""
        global _current  # noqa: PLW0603
        self._stop.set()
        if self._sampler is not None:
            self._sampler.join(timeout=5)
        faulthandler.cancel_dump_traceback_later()
        self.dump()
        if hasattr(signal, "SIGUSR1"):
            faulthandler.unregister(signal.SIGUSR1)
        if sys.__stderr__ is not None:
            faulthandler.enable(file=sys.__stderr__, all_threads=True)
        else:
            faulthandler.disable()
        self._spans.close()
        self._fh.close()
        if _current is self:
            _current = NULL


class _NullTracer:
    """不需要诊断时（单元测试、本机）的替身：接口相同，什么都不做。"""

    @contextmanager
    def span(self, name: str, **info):
        yield

    def heartbeat(self):
        pass

    def start(self):
        return self

    def memory(self, iteration=None, objects=True):
        return {}

    def dump(self):
        pass

    def close(self):
        pass


NULL = _NullTracer()
_current = NULL


def install(out_dir: Path | None, **kw):
    """进程级的诊断器：out_dir 为 None 或环境变量 MJ_TRACE=0 时返回空实现。其他模块用 current() 取。"""
    global _current  # noqa: PLW0603
    if out_dir is None or os.environ.get("MJ_TRACE", "1") == "0":
        _current = NULL
    else:
        _current = Tracer(out_dir, **kw).start()
    return _current


def current():
    return _current
