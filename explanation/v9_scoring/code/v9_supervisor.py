"""v9 scoring sweep: run the training lines of one machine to completion, unattended (spec 3.4).

    nohup python v9_supervisor.py --root <v9 tree> --python <python> --lines L-3,L0,L-1,L+1 &

- every line = one train_rl process on one GPU (CUDA_VISIBLE_DEVICES), started under nice 19 / ionice idle,
  always with --resume, so any restart continues from the last finished iteration;
- yields: when another user's process holds memory on a GPU (not in our process tree), the lines on that GPU
  are asked to stop after their current iteration (--stop-file, exit 76) and restarted once the GPU has been
  free of foreign processes for RESUME_QUIET seconds. CPU yielding is automatic through nice 19;
- concurrency: starts with 2 lines (one per GPU). After a baseline window it tries a 3rd line and keeps it only if
  the summed iterations/hour rose by at least 5 % (spec 3.4 smoke test); CUDA OOM also drops back to 2;
- control files in runs/v9/: PAUSE (stop all after the current iteration, keep paused), MAX_LINES (fixed count);
- status.json / supervisor.log / resources.jsonl in runs/v9/.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time

TARGET = 200
POLL = 30
FOREIGN_MIB = 300
RESUME_QUIET = 600
BASE_WINDOW = 90 * 60
TRIAL_WARMUP = 20 * 60
TRIAL_WINDOW = 100 * 60
RAMP_GAIN = 1.05
NEED_FREE_MIB = 9000
MAX_TRY = 4
ROTATE_GAP = 10

ENV = dict(CUDA_DEVICE_ORDER="PCI_BUS_ID", OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", RAYON_NUM_THREADS="6", MALLOC_ARENA_MAX="4", PYTHONUNBUFFERED="1",
           MJ_TOURNAMENT_BLOCKS="4", MJ_GRAPH_FIXED_BATCH="64", MJ_GRAPH_MAX_BATCH="256",
           MJ_INFERENCE_TRANSFER_DTYPE="bf16", MJ_HAND_ANALYSIS_CACHE="65536", MJ_GPU_SP_LIBRARY="auto",
           MJ_RESULT_DEVICE_LOCKS="1", MJ_OVERLAP_GRAPH_INPUT="1", MJ_SHANTEN_CACHE_ENTRIES="0",
           MJ_POLICY_FP32_GUARD_MARGIN="0")


def now():
    return time.time()


class Sup:
    def __init__(self, a):
        self.root, self.py = Path(a.root).resolve(), a.python
        self.state = self.root / "runs/v9"
        self.state.mkdir(parents=True, exist_ok=True)
        self.lines = {n: dict(name=n, state="queued", gpu=None, proc=None, fails=0, last_progress=0, started=None,
                              resume_at=0.0) for n in a.lines.split(",")}
        self.order = a.lines.split(",")
        self.max_lines = 2
        self.ramp = dict(stage="baseline", since=None, base=None, trial_line=None, trial_since=None, result=None)
        self.foreign_since: dict[int, float] = {}
        self.quiet_since: dict[int, float] = {}
        self.yield_gpu: set[int] = set()
        self.ionice = shutil.which("ionice")
        self.gpus = self.gpu_info()
        self.log(f"start root={self.root} gpus={self.gpus} lines={self.order}")

    # ---------- utilities
    def log(self, msg):
        line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + msg
        with open(self.state / "supervisor.log", "a") as f:
            f.write(line + "\n")

    def out(self, n):
        return self.state / n

    def iteration(self, n):
        m = self.out(n) / "metrics.jsonl"
        if not m.exists():
            return 0
        last = 0
        with open(m) as f:
            for row in f:
                try:
                    last = max(last, int(json.loads(row)["iteration"]))
                except (ValueError, KeyError):
                    pass
        return last

    def ends(self, n):
        """Unix end times of finished iterations (metrics phases.end)."""
        m = self.out(n) / "metrics.jsonl"
        out = []
        if m.exists():
            with open(m) as f:
                for row in f:
                    try:
                        out.append(float(json.loads(row)["phases"]["end"]))
                    except (ValueError, KeyError, TypeError):
                        pass
        return out

    def rate(self, t0, t1):
        if t1 <= t0:
            return 0.0
        k = sum(1 for n in self.lines for e in self.ends(n) if t0 <= e <= t1)
        return k * 3600.0 / (t1 - t0)

    @staticmethod
    def smi(query):
        r = subprocess.run(["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60)
        return [[x.strip() for x in ln.split(",")] for ln in r.stdout.strip().splitlines() if ln.strip()]

    def gpu_info(self):
        return {int(i): u for i, u in self.smi("gpu=index,uuid")}

    def tree(self):
        """pids of this supervisor's descendants."""
        children: dict[int, list[int]] = {}
        for d in Path("/proc").iterdir():
            if d.name.isdigit():
                try:
                    ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
                except (OSError, IndexError, ValueError):
                    continue
                children.setdefault(ppid, []).append(int(d.name))
        mine, todo = set(), [os.getpid()]
        while todo:
            p = todo.pop()
            for c in children.get(p, []):
                if c not in mine:
                    mine.add(c)
                    todo.append(c)
        return mine

    # ---------- line control
    def running(self):
        return [l for l in self.lines.values() if l["state"] == "running"]

    def start(self, l, gpu):
        out = self.out(l["name"])
        out.mkdir(parents=True, exist_ok=True)
        (out / "STOP").unlink(missing_ok=True)
        cmd = ["nice", "-n", "19"] + (["ionice", "-c", "3"] if self.ionice else []) + [
            self.py, "-m", "mjselfplay.train_rl", "--config", str(self.root / "configs/v9" / f"{l['name']}.json"),
            "--out-dir", str(out), "--resume", "--stop-file", str(out / "STOP")]
        env = {**os.environ, **ENV, "CUDA_VISIBLE_DEVICES": str(gpu)}
        env.pop("MJ_NO_CUDA_GRAPH", None)
        log = open(out / "train.log", "a")
        log.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} start on GPU {gpu}: {' '.join(cmd)}\n")
        log.flush()
        l["proc"] = subprocess.Popen(cmd, cwd=self.root, env=env, stdout=log, stderr=subprocess.STDOUT)
        log.close()
        l.update(state="running", gpu=gpu, started=now(), last_progress=self.iteration(l["name"]))
        self.log(f"{l['name']} started on GPU {gpu} at iteration {l['last_progress']} pid {l['proc'].pid}")

    def request_stop(self, l, why):
        p = self.out(l["name"]) / "STOP"
        if not p.exists():
            p.write_text(why)
            self.log(f"{l['name']} stop requested ({why})")

    def reap(self):
        for l in self.lines.values():
            if l["state"] != "running" or l["proc"].poll() is None:
                continue
            code, n = l["proc"].returncode, l["name"]
            it = self.iteration(n)
            stop = self.out(n) / "STOP"
            why = stop.read_text() if stop.exists() else ""
            stop.unlink(missing_ok=True)
            tail = ""
            try:
                with open(self.out(n) / "train.log", "rb") as f:
                    f.seek(0, 2)
                    f.seek(max(0, f.tell() - 20000))
                    tail = f.read().decode("utf-8", "replace")
            except OSError:
                pass
            l["proc"] = None
            if it >= TARGET and code == 0:
                l["state"] = "done"
                self.log(f"{n} DONE (iteration {it})")
                continue
            if code == 76:
                l["state"] = "queued" if why in ("", "rotation") else "paused"
                self.log(f"{n} stopped at iteration {it} ({why or 'stop file'})")
                continue
            if code == 75:
                l.update(state="queued", resume_at=now() + 60)
                self.log(f"{n} RAM guard exit at iteration {it}; requeued")
                continue
            if it > l["last_progress"]:
                l["fails"] = 0
            l["fails"] += 1
            oom = "out of memory" in tail.lower()
            self.log(f"{n} exited {code} at iteration {it} (fail {l['fails']}{', CUDA OOM' if oom else ''})")
            if oom and self.max_lines > 2:
                self.set_max(2, "CUDA OOM with a shared GPU")
            if l["fails"] >= 4:
                l["state"] = "failed"
                self.log(f"{n} FAILED 4 times without progress; left stopped. Tail:\n{tail[-3000:]}")
            else:
                l.update(state="queued", resume_at=now() + 120 * l["fails"])

    def set_max(self, k, why):
        if k == self.max_lines:
            return
        self.log(f"max lines {self.max_lines} -> {k} ({why})")
        self.max_lines = k
        run = sorted(self.running(), key=lambda l: self.order.index(l["name"]))
        for l in run[k:]:
            self.request_stop(l, f"concurrency reduced: {why}")

    # ---------- yielding to other users
    def check_foreign(self):
        mine = self.tree()
        uuid_to_idx = {u: i for i, u in self.gpus.items()}
        busy = {}
        for row in self.smi("compute-apps=gpu_uuid,pid,used_memory"):
            try:
                g, pid, mem = uuid_to_idx.get(row[0]), int(row[1]), float(row[2])
            except (ValueError, IndexError):
                continue
            if g is not None and pid not in mine and mem >= FOREIGN_MIB:
                busy[g] = busy.get(g, 0) + mem
        t = now()
        for g in self.gpus:
            if g in busy:
                self.quiet_since.pop(g, None)
                self.foreign_since.setdefault(g, t)
                if t - self.foreign_since[g] >= 2 * POLL and g not in self.yield_gpu:
                    self.yield_gpu.add(g)
                    self.log(f"GPU {g}: foreign process ({busy[g]:.0f} MiB); yielding")
                    for l in self.running():
                        if l["gpu"] == g:
                            self.request_stop(l, f"yield GPU {g}")
            else:
                self.foreign_since.pop(g, None)
                self.quiet_since.setdefault(g, t)
                if g in self.yield_gpu and t - self.quiet_since[g] >= RESUME_QUIET:
                    self.yield_gpu.discard(g)
                    self.log(f"GPU {g}: free again; resuming")
                    for l in self.lines.values():
                        if l["state"] == "paused" and l["gpu"] == g:
                            l["state"] = "queued"

    # ---------- concurrency ramp (2 -> 3, keep only if faster)
    def ramp_step(self):
        r, t = self.ramp, now()
        forced = self.state / "MAX_LINES"
        if forced.exists():
            try:
                self.set_max(int(forced.read_text().strip()), "MAX_LINES file")
            except ValueError:
                pass
            return
        if r["stage"] == "baseline":
            run = self.running()
            if len(run) < 2 or any(self.iteration(l["name"]) < l["last_progress"] + 2 for l in run):
                r["since"] = None
                return
            if r["since"] is None:
                r["since"] = t
                self.log("ramp: baseline window starts (2 lines)")
            if t - r["since"] >= BASE_WINDOW:
                r["base"] = self.rate(r["since"], t)
                r["rates"] = {"2": r["base"]}
                r.update(stage="trial", trial_k=3, trial_since=t)
                self.set_max(3, f"trial; 2 lines {r['base']:.2f} it/h")
        elif r["stage"] == "trial":
            k = r["trial_k"]
            if self.max_lines < k:  # dropped by OOM
                r.update(stage="decided", result=self.max_lines)
                self.log(f"ramp: trial of {k} lines ended by OOM; keep {self.max_lines}")
                return
            if t - r["trial_since"] >= TRIAL_WARMUP + TRIAL_WINDOW:
                rate = self.rate(r["trial_since"] + TRIAL_WARMUP, t)
                r["rates"][str(k)] = rate
                keep = len(self.running()) >= k and rate >= RAMP_GAIN * r["base"]
                self.log(f"ramp: {k} lines {rate:.2f} it/h vs {k - 1} lines {r['base']:.2f} -> {'keep' if keep else 'revert'}")
                if not keep:
                    r.update(stage="decided", result=k - 1)
                    self.set_max(k - 1, f"{k} lines not faster")
                elif k < MAX_TRY:
                    r.update(base=rate, trial_k=k + 1, trial_since=t)
                    self.set_max(k + 1, f"trial; {k} lines {rate:.2f} it/h")
                else:
                    r.update(stage="decided", result=k)

    # ---------- scheduling
    def free_mib(self):
        out = {}
        for row in self.smi("gpu=index,memory.free"):
            out[int(row[0])] = float(row[1])
        return out

    def schedule(self):
        if (self.state / "PAUSE").exists():
            for l in self.running():
                self.request_stop(l, "PAUSE file")
            return
        t = now()
        while len(self.running()) < self.max_lines:
            cand = [l for n in self.order for l in [self.lines[n]]
                    if l["state"] in ("queued", "paused") and l["resume_at"] <= t
                    and not (l["state"] == "paused" and l["gpu"] in self.yield_gpu)]
            if not cand:
                return
            if self.rotating():
                cand.sort(key=lambda l: self.iteration(l["name"]))
            load = {g: 0 for g in self.gpus if g not in self.yield_gpu}
            if not load:
                return
            for l in self.running():
                load[l["gpu"]] = load.get(l["gpu"], 0) + 1
            free = self.free_mib()
            g = min(load, key=lambda g: (load[g], -free.get(g, 0)))
            if load[g] >= 1 and free.get(g, 0) < NEED_FREE_MIB:
                return
            self.start(cand[0], g)
            time.sleep(20)

    def rotating(self):
        """Fair rotation only when the line count is not a multiple of the concurrency (avoids a long tail
        with one line alone); with 2 or 4 concurrent lines the spec's round order is kept."""
        left = sum(1 for l in self.lines.values() if l["state"] not in ("done", "failed"))
        return self.max_lines >= 2 and left > self.max_lines and left % self.max_lines != 0

    def rotate(self):
        if not self.rotating() or len(self.running()) < self.max_lines:
            return
        waiting = [l for l in self.lines.values() if l["state"] in ("queued", "paused")
                   and not (l["state"] == "paused" and l["gpu"] in self.yield_gpu)]
        if not waiting:
            return
        low = min(self.iteration(l["name"]) for l in waiting)
        run = max(self.running(), key=lambda l: self.iteration(l["name"]))
        if self.iteration(run["name"]) >= low + ROTATE_GAP and not (self.out(run["name"]) / "STOP").exists():
            self.request_stop(run, "rotation")

    def resources(self):
        try:
            gpu = self.smi("gpu=index,utilization.gpu,memory.used,memory.free")
            load = os.getloadavg()
            mem = {k: int(v.split()[0]) for k, v in (ln.split(":", 1) for ln in Path("/proc/meminfo").read_text().splitlines())
                   if k in ("MemAvailable", "MemTotal")}
            with open(self.state / "resources.jsonl", "a") as f:
                f.write(json.dumps(dict(t=now(), gpu=gpu, load=load, mem_avail_gb=mem["MemAvailable"] / 2**20,
                                        lines={l["name"]: l["gpu"] for l in self.running()})) + "\n")
        except Exception as e:  # noqa: BLE001
            self.log(f"resources: {e!r}")

    def status(self):
        s = dict(t=time.strftime("%Y-%m-%d %H:%M:%S"), max_lines=self.max_lines, ramp=self.ramp,
                 yield_gpu=sorted(self.yield_gpu),
                 lines={n: dict(state=l["state"], gpu=l["gpu"], iteration=self.iteration(n), fails=l["fails"])
                        for n, l in self.lines.items()})
        tmp = self.state / "status.tmp"
        tmp.write_text(json.dumps(s, indent=1))
        tmp.replace(self.state / "status.json")

    def loop(self):
        last_res = 0.0
        while True:
            self.reap()
            try:
                self.check_foreign()
            except Exception as e:  # noqa: BLE001
                self.log(f"foreign check failed: {e!r}")
            self.ramp_step()
            self.schedule()
            self.rotate()
            if now() - last_res >= 60:
                self.resources()
                last_res = now()
            self.status()
            if all(l["state"] in ("done", "failed") for l in self.lines.values()):
                self.log("all lines finished: " + ", ".join(f"{n}={l['state']}" for n, l in self.lines.items()))
                return
            time.sleep(POLL)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True)
    p.add_argument("--python", required=True)
    p.add_argument("--lines", required=True)
    a = p.parse_args()
    sup = Sup(a)
    for d in Path("/proc").iterdir():  # never run two copies of a line on the same output directory
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\0", b" ").decode("utf-8", "replace")
        except OSError:
            continue
        if d.name.isdigit() and int(d.name) != os.getpid() and "mjselfplay.train_rl" in cmd and str(sup.state) in cmd:
            raise SystemExit(f"a v9 line is still running (pid {d.name}); stop it before restarting the supervisor")
    (sup.state / "supervisor.pid").write_text(str(os.getpid()))

    def term(*_):
        sup.log("supervisor terminated; asking lines to stop after their iteration")
        for l in sup.running():
            sup.request_stop(l, "supervisor terminated")
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, term)
    sup.loop()


if __name__ == "__main__":
    main()
