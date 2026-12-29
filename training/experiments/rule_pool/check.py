"""服务器上核对续打服务：python check.py --stage new|old|compare --out DIR

new：装载 it240 与四个替补 → 把学习者换成 L+1（refresh）→ 核对 logits 与直接装载 L+1 一致 → 打混合桌、续打并保存。
old：同一批局面、动作、种子，用训练原来的 KyokuSim 续打。compare：逐个比较局末点数。两步在不同进程，因为两份 libriichi 不能共存。
"""
import argparse, os, pickle, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True); ap.add_argument("--out", type=Path, required=True)
ap.add_argument("--positions", type=int, default=200); ap.add_argument("--k", type=int, default=4)
a = ap.parse_args()
sys.path.insert(0, str(HERE))
I = [HERE / "runs/init" / f"{n}.pt" for n in ("it240", "L+2", "L+1", "it240", "L-1", "L-2")]
a.out.mkdir(parents=True, exist_ok=True)

if a.stage == "new":
    from mjselfplay.branch_service import child_environment, refresh
    from mjselfplay.table_pool import DEFAULT_POOL, table_for, triples
    child_environment(DEFAULT_POOL, HERE)
    sys.path.insert(0, str((HERE / DEFAULT_POOL["service"]).resolve()))
    import random, torch
    from arena import FrozenArena
    ar = FrozenArena([f"policy:{p}" for p in I] + [f"policy:{I[2]}"], 0)   # 最后一个：直接装载的 L+1
    ar.start_service(workers=4)
    state = torch.load(I[2], map_location="cpu", weights_only=False)["model"]
    tri = triples(5, 125, random.Random(3))[:16]
    seats = [list(table_for(r, t)) for t in tri for r in range(4)]
    seeds = [(990_000_000 + i, 7) for i in range(16) for _ in range(4)]
    logs = a.out / "logs"
    table = ar.native.arena.Table(log_dir=str(logs))
    names = [f"{i}.json.gz" for i in range(64)]
    table.play(ar.engines, seats, seeds, names)
    import gzip
    rng = np.random.default_rng(5); hands, pos = [], []
    for g in rng.permutation(64):
        lines = [x for x in gzip.open(logs / names[g], "rt", encoding="utf-8").read().split("\n") if x.strip()]
        st = ar.native.state.PlayerState(int(g) % 4)
        at = [i for i, x in enumerate(lines) if st.update(x).can_act]
        for e in rng.choice(at, min(len(at), a.positions // 64 + 1), False):
            s = int(e)
            while '"start_kyoku"' not in lines[s]: s -= 1
            pos.append((len(hands), int(e) - s, int(g) % 4)); hands.append((int(g), lines[s:int(e) + 1]))
    cache = ar.prepare_branches([h for _, h in hands], pos)
    before = ar.root_policy(cache, 0)[1]
    refresh(ar.engines[0], state)
    _, after, mask = ar.root_policy(cache, 0); ref = ar.root_policy(cache, 6)[1]
    ok = mask.astype(bool)
    print("换权重前后不同:", bool((before[ok] != after[ok]).any()), " 换后与直接装载一致:", np.array_equal(after[ok], ref[ok]),
          " 最大差:", float(np.abs(after[ok] - ref[ok]).max()))
    jobs = []
    for n in range(len(pos)):
        acts = np.argsort(-np.where(ok[n], after[n], -np.inf))[:min(2, ok[n].sum())]
        jobs += [(n, int(x), 10_000 * n + v, seats[hands[n][0]]) for x in acts for v in range(a.k)]
    ar.run_branches(cache, jobs[:256])
    t = time.time(); res = ar.run_branches(cache, jobs); dt = time.time() - t
    print(f"新：{len(jobs)} 次，{dt:.1f} 秒，失败 {sum(bool(r[0]) for r in res)}")
    pickle.dump((hands, pos, jobs, res), open(a.out / "new.pkl", "wb"))
    ar.close()
elif a.stage == "old":
    os.environ.update(MJ_GRAPH_FIXED_BATCH="64", MJ_GRAPH_MAX_BATCH="256")
    import torch
    from mjselfplay import load_libriichi
    from mjselfplay.engines import PolicyEngine, load_policy
    hands, pos, jobs, _ = pickle.load(open(a.out / "new.pkl", "rb"))
    d = torch.device("cuda:0")
    eng = [PolicyEngine(load_policy(p, d), d, name=str(i), temperature=0.0) for i, p in enumerate([I[2], *I[1:]])]
    for e in eng: e.branch_actions_only = True
    t = time.time()
    res = load_libriichi().arena.KyokuSim().run(eng, [(hands[n][1], pos[n][2], x, s, seat) for n, x, s, seat in jobs])
    print(f"旧：{len(jobs)} 次，{time.time() - t:.1f} 秒，失败 {sum(bool(r[0]) for r in res)}")
    pickle.dump(res, open(a.out / "old.pkl", "wb"))
else:
    _, _, jobs, new = pickle.load(open(a.out / "new.pkl", "rb")); old = pickle.load(open(a.out / "old.pkl", "rb"))
    same = np.array([tuple(x[1]) == tuple(y[1]) and x[2:6] == y[2:6] for x, y in zip(new, old)])
    print(f"局末结果相同 {same.sum()}/{len(same)} = {same.mean():.4%}")
