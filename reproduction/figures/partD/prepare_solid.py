"""立体图的数据：87 个策略在五种计分/同桌条件下的得分，以及放铳率、副露率。python prepare_solid.py → solid.npz"""
import sys, json, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[3]; X = R / "explanation"; sys.path.insert(0, str(X / "v14_elo/lines")); import schedule as S
st = np.array([1 if x[:3] in ("L-3", "L-2", "L-1") else -1 if x[:3] in ("L+1", "L+2", "L+3") else 0 for x in S.NAMES]); U = np.array([json.load(open(R / f"server_archives/20261222_v9/3090/configs/v9/{l}.json"))["utility"] for l in ("L-3", "L0", "L+3")]); NB = 200
def load(p, new):
    z = np.load(p); q = z["seats"][::4].astype(int); r = z["rank"].reshape(-1, 4, 4); c = np.zeros((NB, 87, 3, 4)); blk = np.arange(len(q)) % NB; a = st[q]; g = np.digitize(a.sum(1, keepdims=True) - a, [-1.5, 1.5])
    for m in ([0] if new else range(4)):
        rk = np.stack([r[:, k, (m - k) % 4] for k in range(4)], 1)
        for k in range(4): np.add.at(c, (blk, q[:, m], g[:, m], k), (rk == k).sum(1))
    return c
c = load(X / "runs/d_elo_20261222/games.npz", 0) + load(X / "runs/d_elo_lines_20261224/games.npz", 1)
def val(c): p = c.sum(1); p = p / p.sum(1, keepdims=True); t = c / c.sum(2, keepdims=True); return 100 * np.concatenate([(p @ U.T).T, (t @ U[1]).T])   # 争第一 标准 避第四 | 保守 平衡 激进
rng = np.random.default_rng(0); v = val(c.sum(0)); b = np.array([val((c * rng.multinomial(NB, [1 / NB] * NB)[:, None, None, None]).sum(0)) for _ in range(300)]); sty = np.load(X / "v14_elo/lines/fit.npz")["sty"] * 100
np.savez(Path(__file__).parent / "solid.npz", names=S.NAMES, value=v, boot=b, deal=sty[:, 0], call=sty[:, 2], win=sty[:, 1])
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); N = S.NAMES; o = np.arange(87) < 39; s = N.index("it240")
    for i, l in enumerate(("争第一", "标准", "避第四", "同桌保守", "同桌平衡", "同桌激进")):
        k = np.argsort(-np.where(o, v[i], -99))[:5]; d = v[i, k[0]] - v[i, s]; print(l, [(N[j], v[i, j].round(2), b[:, i, j].std().round(2)) for j in k], "it240 名次", int((v[i, o] > v[i, s]).sum()) + 1, "落后 %.2f±%.2f" % (d, (b[:, i, k[0]] - b[:, i, s]).std()))
    print("相关 放铳/副露/和牌", np.corrcoef(sty.T).round(2).tolist(), "范围", sty.min(0).round(1), sty.max(0).round(1))
