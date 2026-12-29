"""Run the v2 experiment process group only while both GPUs are available."""
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "results"
POLL_SECONDS = 15
QUIET_SECONDS = 180


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def smi(fields, group):
    return subprocess.check_output(
        ["nvidia-smi", "--query-" + group + "=" + fields, "--format=csv,noheader,nounits"],
        text=True, stderr=subprocess.STDOUT, timeout=9).strip().splitlines()


def occupants(worker_session=None):
    cards = [line.split(",")[0].strip() for line in smi("uuid,name", "gpu")]
    if len(cards) != 2 or len(set(cards)) != 2:
        raise RuntimeError("Expected both GPUs on the 4080 host")
    foreign = []
    for line in smi("gpu_uuid,pid", "compute-apps"):
        uuid, pid = (v.strip() for v in line.split(","))
        if uuid not in cards:
            raise RuntimeError("Unrecognized GPU " + uuid)
        pid = int(pid)
        try:
            session = os.getsid(pid)
        except ProcessLookupError:
            continue
        if session != worker_session:
            foreign.append(pid)
    return sorted(set(foreign))


def process(pid):
    try:
        home = Path("/proc") / str(pid)
        raw = (home / "stat").read_text()
        tail = raw[raw.rfind(")") + 2:].split()
        if tail[0] == "Z":
            return None
        return int(tail[1]), int(tail[19]), home.stat().st_uid, (home/"comm").read_text().strip()
    except (FileNotFoundError, ProcessLookupError):
        return None


def launcher(pid):
    # Batched training often changes worker PIDs between GPUs. Follow its
    # compute parents, stopping before the user's terminal or session manager.
    node = process(pid)
    if node is None:
        return None
    uid = node[2]
    while True:
        parent_pid = node[0]
        parent = process(parent_pid)
        if parent is None or parent[2] != uid or not parent[3].lower().startswith(
                ("python", "torchrun", "accelerate", "deepspeed", "mpirun")):
            break
        try:
            args=(Path("/proc")/str(parent_pid)/"cmdline").read_bytes().lower()
        except (OSError,PermissionError):
            break
        if any(s in args for s in (b"jupyter",b"ipykernel",b"debugpy",b"multiprocessing.resource_tracker")):
            break
        pid,node=parent_pid,parent
    return pid,node[1]


def active_launchers(held, foreign):
    roots = {p:b for p,b in held.items() if (proc:=process(p)) is not None and proc[1]==b}
    for pid in foreign:
        info=launcher(pid)
        if info:
            roots[info[0]]=info[1]
    return roots


def stop_group(child):
    if child is None:
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(child.pid, sig)
        except ProcessLookupError:
            break
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            child.poll()
            try:
                os.killpg(child.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        else:
            continue
        break
    child.wait()


def run():
    OUT.mkdir(parents=True, exist_ok=True)
    lock = (OUT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    child = None
    quiet_since = None
    previous = None
    failures = 0
    retry_at = 0
    held = {}
    def status(state, **detail):
        nonlocal previous
        row = dict(state=state, checked_utc=timestamp(), guard_pid=os.getpid(),
                   experiment_pid=child.pid if child else None, **detail)
        tmp = OUT / "queue_status.tmp"
        tmp.write_text(json.dumps(row, indent=2) + "\n")
        tmp.replace(OUT / "queue_status.json")
        key = (state, str(detail.get("foreign_pids", "")), detail.get("error"))
        if key != previous:
            with (OUT / "queue_history.log").open("a") as stream:
                print(json.dumps(row), file=stream, flush=True)
        previous = key
    for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: sys.exit(0))
    try:
        while True:
            if child is not None and child.poll() is not None:
                code = child.returncode
                stop_group(child)
                child = None
                if code == 0 and (OUT / "complete.json").is_file():
                    status("complete")
                    return
                failures += 1
                retry_at = time.monotonic() + min(1800, 30 * 2 ** min(failures, 6))
                status("retry_pending", exit_code=code, attempts=failures)
                quiet_since = None
            try:
                foreign = occupants(child.pid if child else None)
                held = active_launchers(held,foreign)
            except Exception as error:
                stop_group(child)
                child = None
                quiet_since = None
                status("waiting_for_gpu_probe", error=str(error))
            else:
                if foreign or held:
                    stop_group(child)
                    child = None
                    quiet_since = None
                    status("waiting_for_other_jobs", foreign_pids=foreign, launcher_pids=sorted(held))
                elif child is not None:
                    status("running")
                elif not (HERE / "READY").is_file():
                    quiet_since = None
                    status("waiting_for_payload")
                else:
                    now = time.monotonic()
                    if quiet_since is None:
                        quiet_since = now
                    if now - quiet_since >= QUIET_SECONDS and now >= retry_at:
                        env = {**os.environ, "PYTHONUNBUFFERED": "1", "MPLBACKEND": "Agg",
                               "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
                               "OPENBLAS_NUM_THREADS": "1", "NUMEXPR_NUM_THREADS": "1",
                               "MALLOC_ARENA_MAX": "2"}
                        with (OUT / "experiment.log").open("a") as log:
                            child = subprocess.Popen(
                                ["nice", "-n", "10", sys.executable, str(HERE / "run.py")],
                                cwd=HERE.parents[1], stdout=log, stderr=subprocess.STDOUT,
                                env=env, start_new_session=True)
                        status("running")
                    else:
                        status("waiting_for_idle_window", quiet_seconds=int(now - quiet_since),
                               required_seconds=QUIET_SECONDS, retry_in_seconds=max(0, int(retry_at-now)))
            time.sleep(POLL_SECONDS)
    finally:
        stop_group(child)


if __name__ == "__main__":
    run()
