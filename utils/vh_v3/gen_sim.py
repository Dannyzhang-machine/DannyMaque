"""模拟对局打成与真人牌谱相同的数据块。在 rule_pool_20261224 目录下运行：python ../vh_v3_20261225/gen_sim.py 输出目录 场数
pi0：四家都是 π₀。pool：四席各从 it240、L±1、L±2 里随机取。都按概率（T=1）出牌。"""
import json, random, shutil, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, ".")
from mjselfplay import import_deps
from mjselfplay.engines import PolicyEngine, load_policy
from mjselfplay.labels import grp_log_probs, load_grp
from mjselfplay.rollout import run_slots
from mjselfplay.train_league import play
import_deps()
from mjgrp.extract import extract_text
import zstandard
out, N = Path(sys.argv[1]).resolve(), int(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
dev = [torch.device("cuda", i) for i in range(torch.cuda.device_count())]
M = Path("../../models"); grp = load_grp(M / "grp/grp_v1_20261013.pt", dev[0])
SETS = dict(pi0=[("pi0", M / "policy/pi0_bc_20261016.pt")], pool=[(n, Path(f"runs/init/{n}.pt")) for n in ("it240", "L+1", "L+2", "L-1", "L-2")])
rng = random.Random(20261225)
for si, (name, models) in enumerate(SETS.items()):
    if (out / f"{name}.npz").exists(): continue
    eng = {d: [PolicyEngine(load_policy(p, d), d, name=n, temperature=1.0) for n, p in models] for d in dev}
    zs, off, ln, bnd, rank, fin = zstandard.ZstdCompressor(level=3), [], [], [], [], []
    with (out / f"{name}.bin").open("wb") as f:
        pos = done = 0
        while done < N:
            t = time.time(); n = min(500, N - done); q = [[rng.randrange(len(models)) for _ in range(4)] for _ in range(n)]
            w0 = 930000000 + si * 1000000 + done; cut = [n * i // len(dev) for i in range(len(dev) + 1)]
            shutil.rmtree(out / "logs", ignore_errors=True)
            parts = run_slots([(i, q[a:b], list(range(w0 + a, w0 + b))) for i, (a, b) in enumerate(zip(cut, cut[1:]))], len(dev),
                              lambda x, _: play(eng[dev[x[0]]], x[1], x[2], out / "logs" / str(x[0]), [m[0] for m in models], (si + 1) * 1000 + done + x[0]))
            for g in (g for p, _ in parts for g in p):
                text = g.text(); r = extract_text(text); c = zs.compress(text.encode())
                f.write(c); off.append(pos); ln.append(len(c)); pos += len(c)
                bnd.append(r.boundaries); rank.append(r.rank_by_player); fin.append(r.final_scores)
            done += n; print(name, done, f"{time.time() - t:.0f}s", flush=True)
    lp = grp_log_probs(grp, bnd, dev[0])
    np.savez(out / f"{name}.npz", offsets=np.array(off, np.uint64), lengths=np.array(ln, np.uint32), n=[len(b) for b in bnd], boundaries=np.concatenate(bnd),
             rank=np.array(rank), final=np.array(fin), logp=np.concatenate(lp).astype(np.float32))
    del eng; torch.cuda.empty_cache()
shutil.rmtree(out / "logs", ignore_errors=True)
