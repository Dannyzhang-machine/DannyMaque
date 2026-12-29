"""Run in the isolated, patched Saint III checkout on the dual 3090 Ti server."""
import fcntl
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
TRAIN = ROOT / "training"
GRP = TRAIN / "grp"
VALUE = TRAIN / "value"
RL = TRAIN / "selfplay_v2_20261119"
OUT = ROOT / "artifacts"
PY = sys.executable
MID = RL / "runs/saint3_mid"
POST = RL / "runs/saint3_branch"
MID_CHECKS = (30, 40, 50, 60, 70, 80)


def write(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2))
    tmp.replace(path)


def stage(name, cwd, args, required):
    marker = OUT / (name + ".done")
    if marker.exists() and all(p.is_file() for p in required):
        return
    write(OUT / "status.json", dict(stage=name, state="running", started=time.time()))
    with (OUT / (name + ".log")).open("a", buffering=1) as log:
        print(args, file=log, flush=True)
        for attempt in range(3):
            code = subprocess.call([PY, *map(str, args)], cwd=cwd, stdout=log, stderr=subprocess.STDOUT)
            if code != 75:
                break
            time.sleep(30)
    if code or not all(p.is_file() for p in required):
        raise RuntimeError(f"{name} exit={code}; inspect {name}.log")
    if name == "branch":
        import torch
        checkpoint = torch.load(required[0], map_location="cpu", weights_only=False)
        target = 200
        if checkpoint["iteration"] != target or not checkpoint.get("optimizer"):
            raise RuntimeError(f"{name} did not save iteration {target}")
    marker.touch()


def middle_decision(scores):
    best = max(scores, key=scores.get)
    reference = -math.inf
    stalls = 0
    for value in scores.values():
        if value >= reference + 1.0:
            reference, stalls = value, 0
        else:
            stalls += 1
    last = max(scores)
    return best, last == 80 or (last >= 50 and stalls >= 2)


def train_middle(config):
    import torch
    scores = {}
    archive = MID / "early_stop"
    archive.mkdir(parents=True, exist_ok=True)
    for iteration in MID_CHECKS:
        saved = archive / f"it{iteration:05d}.pt"
        audit = saved.with_suffix(".json")
        vg = MID / f"critics/vg_it{iteration:05d}.pt"
        vh = MID / f"critics/vh_it{iteration:05d}.pt"
        if not audit.exists():
            config["schedule"] = dict(iterations=iteration, eval_every=1000000,
                eval_seeds=1000, eval_seed_start=893000000, eval_block=25)
            write(OUT / "mid.json", config)
            stage(f"mid_{iteration}", RL, ["-m", "mjselfplay.train_rl", "--config", OUT / "mid.json",
                  "--out-dir", MID, "--resume"], [MID / "last.pt", vg, vh])
            ck = torch.load(MID / "last.pt", map_location="cpu", weights_only=False)
            if ck["iteration"] != iteration or not ck.get("optimizer"):
                raise RuntimeError(f"Missing middle checkpoint {iteration}")
            del ck
            rows = [json.loads(line) for line in (MID / "metrics.jsonl").read_text().splitlines()]
            record = next(row for row in reversed(rows) if row["iteration"] == iteration)
            evaluation = record["eval"]["mortal_582500"]
            score = float(evaluation["pt"])
            if not math.isfinite(score) or evaluation["games"] != 4000:
                raise RuntimeError(f"Incomplete Saint III evaluation at {iteration}")
            if not saved.exists():
                saved.hardlink_to(MID / "last.pt")
            write(audit, dict(iteration=iteration, mean_pt=score, games=4000))
        if not all(p.is_file() for p in (saved, vg, vh)):
            raise RuntimeError(f"Incomplete middle checkpoint archive at {iteration}")
        scores[iteration] = json.loads(audit.read_text())["mean_pt"]
        best, stop = middle_decision(scores)
        write(OUT / "mid_selection.json", dict(scores=scores, selected=best, last=iteration, stop=stop))
        if stop:
            tmp = MID / "selected.tmp"
            tmp.unlink(missing_ok=True)
            tmp.hardlink_to(archive / f"it{best:05d}.pt")
            tmp.replace(MID / "selected.pt")
            (OUT / "mid.done").touch()
            return best


def main():
    grp = GRP / "runs/saint3/best.pt"
    vg = VALUE / "runs/saint3_vg/best.pt"
    vh = VALUE / "runs/saint3_vh/best.pt"
    ddp = ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", "--module"]
    stage("grp", GRP, ddp + ["mjgrp.train", "--config", "configs/grp_transformer.json",
          "--out-dir", grp.parent, "--resume"], [grp])
    stage("calibrate", GRP, ["-m", "mjgrp.evaluate", "--ckpt", grp, "--split", "valid_calib",
          "--fit-temperature", "--out", OUT / "calibration.json"], [OUT / "calibration.json"])
    stage("labels", VALUE, ["-m", "mjvalue.preprocess", "--grp-model", grp, "--labels-only"],
          [VALUE / "data/labels_v1.npz", VALUE / "data/labels_v2.npz"])
    stage("vg", VALUE, ddp + ["mjvalue.train_vg", "--config", "configs/vg_b1.json", "--out-dir",
          vg.parent, "--resume", "--set", "train.lam=0.8", "train.epochs=6"], [vg])
    stage("vh", VALUE, ddp + ["mjvalue.train_sv", "--config", "configs/sv_b1.json", "--teacher",
          vg, "--out-dir", vh.parent, "--resume", "--set", "train.epochs=4"], [vh])
    replay = RL / "runs/human_replay"
    stage("human", RL, ["-m", "mjselfplay.human_replay", "build", "--out", replay,
          "--games", "100000", "--threads", "10"], [replay / "meta.json"])

    mid = json.loads((RL / "configs/rl_default.json").read_text())
    mid["models"].update(grp=str(grp), vg=str(vg), vh=str(vh))
    for opponent in mid["league"]["opponents"]:
        if opponent["name"] == "mortal_local":
            opponent["path"] = "../../models/baselines/danny_bestpoint/model_bestpoint_danny.pth"
    mid["critic"] = {"refresh": True}
    mid["branch"] = {"enabled": False}
    selected = train_middle(mid)
    post = json.loads((RL / "configs/resume4080.json").read_text())
    post["models"].update(
        policy_init=str(MID / "selected.pt"),
        reference=str(MID / "selected.pt"),
        grp=str(grp),
        vg=str(MID / f"critics/vg_it{selected:05d}.pt"),
        vh=str(MID / f"critics/vh_it{selected:05d}.pt"),
    )
    post["schedule"]["iterations"] = 200
    write(OUT / "branch.json", post)
    stage("branch", RL, ["-m", "mjselfplay.train_rl", "--config", OUT / "branch.json",
          "--out-dir", POST, "--resume"], [POST / "last.pt"])
    ev = OUT / "tournament"
    stage("evaluation", RL, ["-m", "mjselfplay.tournament", "--candidate", POST / "last.pt",
          "--out", ev, "--seeds", "200", "--seed-start", "991000000"], [ev / "results.json", ev / "summary.md"])
    write(OUT / "status.json", dict(state="completed", selected_iteration=selected, results=str(ev / "results.json")))


def adopt_vg(lock, parent_pid, trainer_pid):
    """Replace only the waiting campaign process; the distributed trainer keeps its GPUs."""
    import psutil
    parent = psutil.Process(parent_pid)
    trainer = psutil.Process(trainer_pid)
    run = VALUE / "runs/saint3_vg"
    if (parent_pid != int((OUT / "campaign.pid").read_text())
            or Path(parent.cwd()) != ROOT or "campaign.py" not in parent.cmdline()
            or trainer.ppid() not in (parent_pid, 1) or "mjvalue.train_vg" not in trainer.cmdline()
            or str(run) not in trainer.cmdline() or (OUT / "vg.done").exists()):
        raise RuntimeError("Live trainer does not match this campaign")
    parent.terminate()
    fcntl.flock(lock, fcntl.LOCK_EX)
    (OUT / "campaign.pid").write_text(str(os.getpid()))
    print(f"Continuing with active V_g trainer {trainer_pid}", flush=True)
    # psutil checks process creation time as well as the numerical PID.
    while trainer.is_running():
        try:
            if trainer.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(5)
    if all((run / name).is_file() for name in ("DONE", "best.pt", "last.pt")):
        (OUT / "vg.done").touch()


def adopt_vh(lock, parent_pid, trainer_pid):
    """Replace only the waiting campaign process; the distributed V_h trainer keeps its GPUs."""
    import psutil
    parent = psutil.Process(parent_pid)
    trainer = psutil.Process(trainer_pid)
    run = VALUE / "runs/saint3_vh"
    if (parent_pid != int((OUT / "campaign.pid").read_text())
            or Path(parent.cwd()) != ROOT or "campaign.py" not in parent.cmdline()
            or trainer.ppid() not in (parent_pid, 1) or "mjvalue.train_sv" not in trainer.cmdline()
            or str(run) not in trainer.cmdline() or (OUT / "vh.done").exists()):
        raise RuntimeError("Live V_h trainer does not match this campaign")
    parent.terminate()
    fcntl.flock(lock, fcntl.LOCK_EX)
    (OUT / "campaign.pid").write_text(str(os.getpid()))
    print(f"Continuing with active V_h trainer {trainer_pid}", flush=True)
    while trainer.is_running():
        try:
            if trainer.status() == psutil.STATUS_ZOMBIE:
                break
        except psutil.NoSuchProcess:
            break
        time.sleep(5)
    if all((run / name).is_file() for name in ("DONE", "best.pt", "last.pt")):
        (OUT / "vh.done").touch()


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    lock = (OUT / "campaign.lock").open("a")
    if len(sys.argv) == 4 and sys.argv[1] == "--adopt-vg":
        adopt_vg(lock, int(sys.argv[2]), int(sys.argv[3]))
    elif len(sys.argv) == 4 and sys.argv[1] == "--adopt-vh":
        adopt_vh(lock, int(sys.argv[2]), int(sys.argv[3]))
    else:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    os.environ.update(CUDA_VISIBLE_DEVICES="0,1", MJ_TOURNAMENT_BLOCKS="4", MJ_GRAPH_FIXED_BATCH="64", MJ_GRAPH_MAX_BATCH="256",
        MJ_INFERENCE_TRANSFER_DTYPE="bf16", MJ_HAND_ANALYSIS_CACHE="65536", MJ_GPU_SP_LIBRARY="auto",
        MJ_RESULT_DEVICE_LOCKS="1", MJ_OVERLAP_GRAPH_INPUT="1", MJ_SHANTEN_CACHE_ENTRIES="0",
        MJ_POLICY_FP32_GUARD_MARGIN="0", RAYON_NUM_THREADS="12", OMP_NUM_THREADS="3",
        MKL_NUM_THREADS="3", MALLOC_ARENA_MAX="4", PYTHONUNBUFFERED="1")
    try:
        main()
    except Exception as error:
        status = OUT / "status.json"
        state = json.loads(status.read_text()) if status.exists() else {}
        write(status, dict(state, state="failed", error=str(error)))
        raise
