"""换对手后训练信号变不变，第一步只存原始续打。沿用优化版 space.py 的调度、推理服务和保存格式，只换取样。
SPB_FOCAL=L0 python sig_run.py run LO HI 0,1 OUT --walls 8 --pre 48 --keep 8 --k 8 --origin ...
焦点模型坐一席，另三家同为 L-3、L0、L+3、副露型、门清型，按块号除 5 的余数轮换。L0 的首批（signal_L0）只有前三种。候选动作与 v9 训练相同，概率不低于 .05 的前三个，少于两个的局面不取。
默认同一局面分别接五种对手，共用牌山，可直接比较。SPB_OWN=1 时只接本桌的对手（2026-12-23 停掉的第一批）。未打的动作为 NaN。weight 为每场决策数的逆概率权重。"""
import os, sys, hashlib, inspect
from pathlib import Path
SP = Path(os.getenv("SPB_DIR", Path.home() / "DannyMaque/training/sp_service_20261223")); sys.path.insert(0, str(SP))
import numpy as np
import space
FOCAL = os.environ["SPB_FOCAL"]; OPP = (("A", "L-3"), ("Z", "L0"), ("C", "L+3"), ("F", "Clone_Furo"), ("M", "Clone_Menzen")); space.LINES = tuple(dict.fromkeys((FOCAL, *(l for _, l in OPP)))); space.TABLES = {t: space.LINES.index(l) for t, l in OPP}; space.KEY = 0x53494731
_model = space.model; space.model = lambda l: space.ROOT / f"explanation/runs/paper_3090/clones/{l}.pt" if l.startswith("Clone_") else _model(l)
_src = inspect.getsource(space.save_block); assert _src.count(".max(initial=0)), 3, a.k)") == 1; exec(_src.replace(".max(initial=0)), 3, a.k)", ".max(initial=0)), len(TABLES), a.k)"), space.__dict__)      # 原版把对手数写死为 3
_worker = space.worker
def prepare(ar, a, b):
    from mjgrp.extract import extract_text
    import gzip
    rng = np.random.default_rng([space.KEY, b]); hands, positions, meta, bounds = [], [], [], []
    for w, r in space.games(a, b):
        with gzip.open(a.out / f"logs_{b:05d}/{w}_{r}", "rt", encoding="utf-8") as f: lines = [l.rstrip("\n") for l in f if l.strip()]
        state = ar.native.state.PlayerState(r); at = [i for i, l in enumerate(lines) if state.update(l).can_act]; pick = sorted(rng.choice(at, min(a.pre, len(at)), False).tolist())
        boundary = extract_text("\n".join(lines)).boundaries.astype(np.int64); starts = [i for i, x in enumerate(lines) if '"start_kyoku"' in x]
        for i in pick: positions.append((len(hands), i, r)); bounds.append((boundary, int(np.searchsorted(starts, i, "right")) - 1)); meta.append((w, r, i, len(at), len(pick)))
        hands.append(lines)
    cache = ar.prepare_branches(hands, positions); act, q, masks = ar.root_policy(cache); q = q.astype("d"); q[~masks] = -np.inf; p = np.exp(q - q.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    order = np.argsort(-p, 1, kind="stable")[:, :3]; top = np.take_along_axis(p, order, 1); cand = np.zeros_like(masks); np.put_along_axis(cand, order, top >= .05, 1); cand &= masks; ok = cand.sum(1) > 1
    inc = np.where(ok, np.clip((1 - p.max(1)) * 1.5, 0, 1) * a.keep / 8, 0); keep = np.flatnonzero(rng.random(len(p)) < inc); sel = np.array(meta)[keep]
    raw = dict(table=space.table_name(b), focal=FOCAL, opp=list(space.TABLES).index(space.table_name(b)), meta=sel, mask=masks[keep], cand=cand[keep], action=act[keep], prob=p[keep].astype("f"), weight=sel[:, 3] / sel[:, 4] / inc[keep] / (4 * a.walls), games=4 * a.walls, drawn=len(p), many=ok.mean())
    return cache, keep, [bounds[i] for i in keep], raw
def simulate(ar, a, b, play_s):
    t0 = space.time.monotonic(); cache, keep, bounds, raw = prepare(ar, a, b); t1 = space.time.monotonic(); jobs, ref = [], []; opp = [(t, e) for t, e in enumerate(space.TABLES.values()) if os.getenv("SPB_OWN") != "1" or t == int(raw["opp"])]
    for j, i in enumerate(keep):
        wall, seat, event = map(int, raw["meta"][j, :3])
        for c, x in enumerate(np.flatnonzero(raw["mask"][j])):
            if raw["cand"][j, x]:
                for (t, e), v in ((o, v) for o in opp for v in range(a.k)): jobs.append((int(i), int(x), (wall * 1_000_003 + seat * 7_919 + event * 104_729 + v * 15_485_863) % (1 << 62), [0 if s == seat else e for s in range(4)])); ref.append((j, c, t, v))
    res = ar.run_branches(cache, jobs, a.batch); assert len(res) == len(jobs)
    if a.check:
        own = [z for z, x in enumerate(jobs) if x[1] == raw["action"][ref[z][0]]]; alt = ar.run_branches(cache, [(jobs[z][0], -1, *jobs[z][2:]) for z in own], a.batch); same = [not y[0] and res[z][:6] == y[:6] for z, y in zip(own, alt)]; space.log(event="own_action_check", block=b, same=int(np.sum(same)), n=len(same)); assert all(same)
    return b, raw, bounds, ref, res, (play_s, t0, t1, space.time.monotonic())
def worker(slot, a, groups, cursor): _worker(slot, a, groups, cursor)
space.prepare, space.simulate, space.worker = prepare, simulate, worker
if __name__ == "__main__":
    out = Path(sys.argv[5]); out.mkdir(parents=True, exist_ok=True); (out / f"sig_run_{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:12]}.py").write_bytes(Path(__file__).read_bytes()); space.main()
