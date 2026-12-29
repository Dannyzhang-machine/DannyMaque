"""同一个 V_h，用一种牌局继续练读牌，再在三种牌局上测。python cross.py human|pi0|pool|none 数据目录 输出.json"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import score as S
from mjvalue.data import LabelTable, SplitIndex, StreamLoader, ValueData
from mjvalue.selfview import belief_loss, belief_targets, forward_sv
from mjvalue.train_vg import eval_subset
R = Path(__file__).resolve().parents[1]; src, sim, outp = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
dev = torch.device("cuda", 0); torch.set_num_threads(2); torch.manual_seed(0); torch.backends.cuda.matmul.allow_tf32 = True
TEST = 500
def simset(name):
    z = np.load(sim / f"{name}.npz"); c = np.concatenate([[0], np.cumsum(z["n"])]); sp = lambda x: [x[a:b] for a, b in zip(c, c[1:])]
    lab = LabelTable.from_games(sp(z["boundaries"]), z["rank"], z["final"], sp(z["logp"]), dev)
    ix = object.__new__(SplitIndex); ix.offsets, ix.lengths, ix.game_ref, ix.blob, ix.split = z["offsets"], z["lengths"], np.arange(len(z["n"]), dtype=np.uint32), sim / f"{name}.bin", name
    return ix, lab
vd = ValueData(R / "value/data", R / "grp/data/grp_v1.npz", dev); sims = {n: simset(n) for n in ("pi0", "pool")}
n_sim = len(sims["pi0"][0])
rs = np.random.default_rng(0)
train = {"human": (vd.split("train").subset(np.sort(rs.choice(815503, n_sim - TEST, replace=False))), vd.labels)} | {n: (i.subset(np.arange(TEST, n_sim)), l) for n, (i, l) in sims.items()}
test = {"human": (eval_subset(vd.split("valid_select"), TEST, 0, 1), vd.labels)} | {n: (i.subset(np.arange(TEST)), l) for n, (i, l) in sims.items()}
def loader(ix, lab, tr):
    return StreamLoader(ix, lab, k_per_seat=0, batch_size=448, threads=6, seed=5, train=tr, with_tokens=True, buffer_samples=65536 if tr else 448, with_oracle=True, trajectory=True, kyoku_per_game=99, seats_per_kyoku=4)
m = S.load(R.parent / "models/value/vh_v2_20261016.pt", dev); t0 = time.time(); steps = 0
if src != "none":
    total = 1900 * (n_sim - TEST) // 1500; opt = torch.optim.AdamW(m.parameters(), 1e-4, weight_decay=0.05, fused=True); m.train()
    ld = loader(*train[src], True); run = 0.0
    while steps < total:
        b = next(ld)
        for g in opt.param_groups: g["lr"] = 1e-4 * min(1, (steps + 1) / 100) * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * steps / total)))
        o = forward_sv(m, b, torch.bfloat16); loss = sum(x.mean() for x in belief_loss(o, belief_targets(b["oracle"])))
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step(); steps += 1
        run += float(loss.detach()) if steps % 50 == 0 else 0
        if steps % 500 == 0: print(src, steps, "/", total, f"loss {run / 10:.4f} {time.time() - t0:.0f}s", flush=True); run = 0.0
    ld.close(); m.eval()
class A: pass
res = {}
for tn, (ix, lab) in test.items():
    a = A(); a.data, a.grp_data, a.split, a.games, a.threads = None, None, None, 0, 6
    S.ValueData = lambda *_: type("V", (), dict(labels=lab, split=lambda self, s: ix))(); S.eval_subset = lambda i, *_: i
    S.make_loader = lambda i, l, *_, **k: loader(i, l, False)
    D = S.collect({"m": m}, a, dev); r = S.table(D, ["m"], 60)
    res[tn] = {k: v for k, v in r.items()}; res[tn]["samples"] = len(D["turn"])
    for k in ("全部/放铳/m", "全部/能铳牌/m", "全部/听牌/m", "全部/顺位/m"): print(src, "→", tn, k, {x: round(y, 5) for x, y in r[k].items()}, flush=True)
outp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8"); print("完成", src, steps, flush=True)
