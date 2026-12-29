"""试跑读数。桌 i 上，用按桌 i 选的最好一手，比用按桌 j 选的最好一手，一场多赢多少名。
in   选和评用同一批牌山，偏大。   out  一半牌山选、另一半评，来回平均，偏小（选错会冲淡差别）。真值夹在中间，牌山越多越近。
null 把同一桌的牌山拆成两份冒充两桌，真实差别为零，看误差。"""
import sys, glob, numpy as np
F = [np.load(p) for p in sorted(glob.glob(sys.argv[1] + "/**/[0-9]*.npz", recursive=True))]; T = ["A", "Z", "C"]; C = max(f["rank"].shape[1] for f in F); K = F[0]["rank"].shape[3]; Q, tab, wt, blk, act = [], [], [], [], []
for b, f in enumerate(F):
    seat = f["meta"][:, 1]; r = -np.stack([f["rank"][i, ..., s] for i, s in enumerate(seat)]).astype("d"); q = np.full((len(r), C, 3, K), np.nan); q[:, :r.shape[1]] = r; Q.append(q); tab += [T.index(str(f["table"]))] * len(r); wt.append(f["weight"]); blk += [b] * len(r)
    act.append([int((m[:a]).sum()) for m, a in zip(f["mask"], f["action"])])
Q = np.concatenate(Q); tab, blk, wt, act = np.array(tab), np.array(blk), np.concatenate(wt), np.concatenate(act); ok = np.isfinite(Q[:, :, 0, 0]); n = np.arange(len(Q)); nb = [len({b for b in blk[tab == i]}) for i in range(3)]
print("文件", len(F), "局面", len(Q), "每场相关决策", [round(wt[tab == i].sum() / nb[i], 1) for i in range(3)], "失败", int(np.isnan(Q[ok]).sum()))
def pick(w, t): m = np.where(ok, Q[:, :, t][..., w].mean(-1), -9); m = np.where(m >= m.max(1, keepdims=True) - 1e-9, m + (np.arange(C) == act[:, None]) * 1e-6, m); return m.argmax(1)      # 打平时保留原来的动作
def val(w, t, c): return Q[n, c, t][:, w].mean(-1)
def game(x, i): z = np.bincount(blk, x * wt * (tab == i), len(F)); z = z[[b for b in range(len(F)) if (blk == b).any() and tab[blk == b][0] == i]]; return z.mean(), z.std(ddof=1) / len(z) ** .5
def show(name, f): m = [f(i, j) for i, j in ((0, 2), (2, 0))]; print(f"{name:34s} 主场 A {m[0][0]:+.3f}±{m[0][1]:.3f}  主场 C {m[1][0]:+.3f}±{m[1][1]:.3f}  平均 {(m[0][0]+m[1][0])/2:+.3f}±{(m[0][1]**2+m[1][1]**2)**.5/2:.3f}")
ks = [k for k in (4, 8, 16, 32, 64) if k <= K]
for k in ks: w = np.arange(k); show(f"in {k}", lambda i, j: game(val(w, i, pick(w, i)) - val(w, i, pick(w, j)), i))
for k in ks[:-1]:
    a, b = np.arange(k), np.arange(k, 2 * k); show(f"out {k} 选 {k} 评", lambda i, j: game(sum(val(y, i, pick(x, i)) - val(y, i, pick(x, j)) for x, y in ((a, b), (b, a))) / 2, i))
a, b, c = np.arange(K // 3), np.arange(K // 3, 2 * (K // 3)), np.arange(2 * (K // 3), K); show("null 独立牌山", lambda i, j: game(val(c, i, pick(a, i)) - val(c, i, pick(b, i)), i))
for k in ks[:-1]: a, b = np.arange(k), np.arange(k, 2 * k); show(f"看牌选手比原动作多赢 out {k}", lambda i, j: game(sum(val(y, i, pick(x, i)) - val(y, i, act) for x, y in ((a, b), (b, a))) / 2, i))
# 换对手使动作价值差别改变多少：均方根，去掉牌山噪声
h1, h2 = np.arange(K // 2), np.arange(K // 2, K); cen = lambda x: x - np.nansum(np.where(ok, x, 0), 1, keepdims=True) / ok.sum(1, keepdims=True); d = lambda w: cen(np.where(ok, Q[:, :, 0][..., w].mean(-1) - Q[:, :, 2][..., w].mean(-1), 0)); s = lambda w, t: cen(np.where(ok, Q[:, :, t][..., w].mean(-1), 0))
W = (wt[:, None] * ok); f = lambda x, y: np.sqrt(max(0, (W * x * y).sum() / W.sum())); print("动作价值离散 均方根(名) A %.4f C %.4f；换对手引起的改变 %.4f" % (f(s(h1, 0), s(h2, 0)), f(s(h1, 2), s(h2, 2)), f(d(h1), d(h2))))
