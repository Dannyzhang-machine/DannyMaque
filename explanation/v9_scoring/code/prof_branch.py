"""Single-process branch benchmark on a frozen real workload, sampled by gdb (v9 profiling).

usage: python prof_branch.py ROOT FIXTURE_DIR OUT REPEATS THREADS
ROOT = selfplay_v2_20261119 checkout; FIXTURE_DIR has fixture_current.pt + policy_current.pt.
"""
import ctypes, json, os, sys, time
from pathlib import Path

ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)  # PR_SET_PTRACER_ANY: allow gdb sampling
root, fix, out, repeats, threads = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
sys.path.insert(0, str(root))
import numpy as np, torch  # noqa: E402
torch.set_num_threads(1)
from mjselfplay import load_libriichi  # noqa: E402
lib = load_libriichi()
from mjselfplay.engines import load_policy  # noqa: E402
from mjselfplay.league import League  # noqa: E402
from mjselfplay.branch import Brancher  # noqa: E402
from mjeval.config import SYMMETRIC  # noqa: E402


class FrozenLog:
    def __init__(self, text, seats):
        self._text, self.learner_seats = text, seats

    def text(self):
        return self._text


f = torch.load(fix / "fixture_current.pt", map_location="cpu", weights_only=False)
config = json.loads((root / "configs/resume4080.json").read_text())
league = League.from_config(config["league"], root)
dev = torch.device("cuda:0")
policy = load_policy(fix / "policy_current.pt", dev)
specs = []
for s in f["specs"]:
    if s.kind not in ("self", "mortal"):  # snapshots of the old run are gone: play them with the current policy
        s = type(s)(**{**s.__dict__, "kind": "self"}) if hasattr(s, "__dict__") else s
    specs.append(s)
logs = [None] * (max(f["logs"]) + 1)
for i, (text, seats) in f["logs"].items():
    logs[i] = FrozenLog(text, seats)
bc = dict(f["branch_config"], group_by_opponent=True, process_per_device=False, threads_per_device=threads,
          jobs_per_call=1024, fp32_guard_margin=0.0)
branch = Brancher(bc, (root / config["models"]["grp"]).resolve(), {dev: policy}, league, SYMMETRIC)
print("pid", os.getpid(), "kinds", sorted({s.kind for s in specs}), flush=True)
rec = []
for r in range(repeats):
    cpu, t = time.process_time(), time.time()
    res = branch.run(logs, specs, f["batch"], f["selected"], f["iteration"], max_seconds=900)
    rec.append(dict(seconds=time.time() - t, cpu=time.process_time() - cpu, jobs=res["jobs"], errors=res["errors"]))
    print(json.dumps(rec[-1]), flush=True)
    np.save(str(out) + f".u{r}.npy", res["u"])
Path(str(out) + ".json").write_text(json.dumps(rec))
