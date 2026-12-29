"""复现 Mortal 的 GRP（2 层 GRU hidden 64 + 两层全连接，输入 [grand_kyoku, honba, kyotaku, score/10000]），
在 grp_v1.npz 的同一划分上训练，按 valid_select 选模型、valid_calib 拟合温度，最后在 test 上与 grp_v1_20261013 对比。

用法（在 training/grp 目录，需要 CUDA；RTX 5080 Laptop 上约 70 秒）：
    python scripts/compare_mortal_grp.py data/grp_v1.npz runs/mortal_grp_baseline_test.json

Mortal 没有公开 GRP 权重与指标，所以只能复现它的结构，在我们的数据上训练后对比。
"""
import json
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from itertools import permutations
from torch import nn

torch.manual_seed(0)
dev = "cuda"
npz, out_path = sys.argv[1], sys.argv[2]
d = np.load(npz)
b, off, rank, split = d["boundaries"].astype(np.float32), d["offsets"], d["rank"], d["split"]
L = np.diff(off)
G, T = len(L), int(L.max())
print("牌局", G, "最长局数", T, "局数 99 分位", np.percentile(L, 99))

# 与 Mortal 相同的特征：分数 /10000（数据里单位是 100 点）
feat = b.copy()
feat[:, 3:7] = b[:, 3:7] / 100.0
X = np.zeros((G, T, 7), np.float32)
gi = np.repeat(np.arange(G), L)
pos = np.arange(len(b)) - np.repeat(off[:-1], L)
X[gi, pos] = feat
ROUND = np.full((G, T), -1, np.int64)
ROUND[gi, pos] = b[:, 0].astype(np.int64)

perms = list(permutations(range(4)))
code = {p: k for k, p in enumerate(perms)}
Y = np.array([code[tuple(r)] for r in rank.tolist()], np.int64)

X, Lt, Yt, Rt = (torch.from_numpy(a).to(dev) for a in (X, L.astype(np.int64), Y, ROUND))
idx = {name: torch.from_numpy(np.nonzero(split == s)[0]).to(dev) for name, s in
       [("train", 0), ("valid_select", 1), ("valid_calib", 2), ("test", 3)]}


class MortalGRP(nn.Module):
    """与 Mortal model.GRP 等价：nn.GRU(7, 64, num_layers=2) 的两层最终隐状态拼接 → FC(128,128) → ReLU → FC(128,24)。
    这里把两层拆开，以便一次前向得到每个前缀的结果（GRU 是因果的，第 t 步的状态就是长度 t+1 前缀的最终状态）。"""

    def __init__(self, h=64):
        super().__init__()
        self.g1 = nn.GRU(7, h, batch_first=True)
        self.g2 = nn.GRU(h, h, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(2 * h, 2 * h), nn.ReLU(), nn.Linear(2 * h, 24))

    def forward(self, x):
        o1, _ = self.g1(x)
        o2, _ = self.g2(o1)
        return self.fc(torch.cat([o1, o2], -1))  # [B, T, 24]


model = MortalGRP().to(dev)
print("参数量", sum(p.numel() for p in model.parameters()))


def batch_nll(ids, temperature=1.0, train=False):
    lmax = int(Lt[ids].max())
    logits = model(X[ids, :lmax]) / temperature
    mask = torch.arange(lmax, device=dev)[None] < Lt[ids][:, None]
    nll = F.cross_entropy(logits.transpose(1, 2), Yt[ids][:, None].expand(-1, lmax), reduction="none")
    return logits, nll, mask


@torch.no_grad()
def evaluate(name, temperature=1.0, detail=False):
    model.eval()
    s_game = s_pos = n_pos = top = 0.0
    groups = {"east": (0, 3), "south1-3": (4, 6), "south4_all_last": (7, 7), "west_plus": (8, 15)}
    gs = {k: [0.0, 0.0] for k in groups}
    for ids in idx[name].split(16384):
        logits, nll, mask = batch_nll(ids, temperature)
        nll = nll * mask
        s_game += (nll.sum(1) / Lt[ids]).sum().item()
        s_pos += nll.sum().item()
        n_pos += mask.sum().item()
        top += ((logits.argmax(-1) == Yt[ids][:, None]) & mask).sum().item()
        if detail:
            r = Rt[ids, :nll.shape[1]]
            for k, (lo, hi) in groups.items():
                m = mask & (r >= lo) & (r <= hi)
                gs[k][0] += nll[m].sum().item()
                gs[k][1] += m.sum().item()
    res = {"perm_nll": s_game / len(idx[name]), "perm_nll_pos": s_pos / n_pos, "perm_top1_acc": top / n_pos}
    if detail:
        res["by_round"] = {k: v[0] / max(v[1], 1) for k, v in gs.items()}
    return res


opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
BATCH = 4096  # 牌局数；每局平均约 10.5 个前缀，约 4.3 万个 Mortal 样本/步
EPOCHS, PATIENCE = 40, 8
steps_per_epoch = math.ceil(len(idx["train"]) / BATCH)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=EPOCHS * steps_per_epoch, pct_start=0.03)
best, bad, best_state = 1e9, 0, None
t0 = time.time()
for ep in range(EPOCHS):
    model.train()
    perm = idx["train"][torch.randperm(len(idx["train"]), device=dev)]
    for ids in perm.split(BATCH):
        _, nll, mask = batch_nll(ids)
        loss = (nll * mask).sum() / mask.sum()  # Mortal：每个前缀等权
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
    v = evaluate("valid_select")
    print(f"epoch {ep + 1}  valid perm_nll {v['perm_nll']:.4f}  pos {v['perm_nll_pos']:.4f}  {time.time() - t0:.0f}s", flush=True)
    if v["perm_nll"] < best - 1e-4:
        best, bad, best_state = v["perm_nll"], 0, {k: t.clone() for k, t in model.state_dict().items()}
    else:
        bad += 1
        if bad >= PATIENCE:
            break
model.load_state_dict(best_state)
torch.save(best_state, out_path.replace(".json", ".pt"))

# 与 grp_v1 相同：在 valid_calib 上拟合温度
model.eval()
with torch.no_grad():
    logs, ys, ms = [], [], []
    for ids in idx["valid_calib"].split(16384):
        lmax = int(Lt[ids].max())
        logs.append(model(X[ids, :lmax]).reshape(-1, 24))
        ys.append(Yt[ids][:, None].expand(-1, lmax).reshape(-1))
        ms.append((torch.arange(lmax, device=dev)[None] < Lt[ids][:, None]).reshape(-1))
    lg, yy, mm = torch.cat(logs)[torch.cat(ms)], torch.cat(ys)[torch.cat(ms)], None
log_t = torch.zeros((), device=dev, requires_grad=True)
o = torch.optim.LBFGS([log_t], max_iter=50)
o.step(lambda: (o.zero_grad(), (l := F.cross_entropy(lg / log_t.exp(), yy)), l.backward(), l)[3])
temp = float(log_t.detach().exp())
res = {"params": sum(p.numel() for p in model.parameters()), "temperature": temp,
       "valid_select": evaluate("valid_select", temp), "test": evaluate("test", temp, detail=True),
       "test_uncalibrated": evaluate("test", 1.0)}
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open(out_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
