"""c 的数据。每个动作比本局面平均好多少，三批互不重叠的牌山：前 8 副（五种对手平均）只用来分组，中间 12 副算横轴（另外四种对手的平均），最后 12 副算纵轴（这种对手）。
分组后横纵的噪声各自独立，直线的斜率不会被噪声压低。→ lines.npz"""
import sys, numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
D = Path(__file__).resolve().parents[3] / "explanation/runs/signal_v2"; M = ["L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3"]; h = [.015, .04, .065, .09, .12, .16, .21, .28]; ED = np.r_[-9, -np.array(h[::-1]), h, 9]; N = len(ED) - 1
def one(p):
    f = dict(np.load(p)); r, s = f["rank"], f["meta"][:, 1]; q = -np.stack([r[i][..., x] for i, x in enumerate(s)]).astype("d"); assert q.shape[3] == 32; c = np.zeros(q.shape[:2], bool)
    for i, m in enumerate(f["mask"]): x = np.flatnonzero(m); c[i, :len(x)] = f["cand"][i, x] & ~f["explore"][i, x]
    u = ~f["audit"].astype(bool) & (c.sum(1) > 1); q, c, w = q[u], c[u], f["weight"][u]; q = np.where(c[..., None, None], q, 0); n = c.sum(1); q -= q.sum(1, keepdims=True) / n[:, None, None, None]; ww = np.repeat((w / n)[:, None], c.shape[1], 1)[c]
    k = np.digitize(q[..., :8].mean((-1, -2))[c], ED) - 1; b, y = q[..., 8:20].mean(-1)[c], q[..., 20:].mean(-1)[c]; x = (b.sum(1, keepdims=True) - b) / 4; T = np.zeros((N, 12)); np.add.at(T, k, np.c_[ww, ww[:, None] * x, ww[:, None] * y, np.ones(len(ww))]); return int(p.stem), T
def rd(T):                                            # 各组均值；每种对手过全部组的加权直线
    w = T[..., :1]; x, y = T[..., 1:6] / w, T[..., 6:11] / w; mx, my = (w * x).sum(-2, keepdims=True) / w.sum(-2, keepdims=True), (w * y).sum(-2, keepdims=True) / w.sum(-2, keepdims=True); sl = (w * (x - mx) * (y - my)).sum(-2) / (w * (x - mx) ** 2).sum(-2); r2 = 1 - (w * (y - my - sl[..., None, :] * (x - mx)) ** 2).sum(-2) / (w * (y - my) ** 2).sum(-2); return x, y, sl, r2
if __name__ == "__main__":
    ps = [p for m in M for p in sorted(D.glob(f"**/{m}/[0-9]*.npz"))]; R = list(ProcessPoolExecutor(8).map(one, ps, chunksize=16)); T = np.zeros((1 + max(r[0] for r in R), N, 12))
    for b, t in R: T[b] += t
    x, y, sl, r2 = rd(T.sum(0)); rng = np.random.default_rng(0); n = len(T); bx, by, bs, _ = rd(np.einsum("sb,bkj->skj", rng.multinomial(n, [1 / n] * n, size=1000), T)); np.savez(Path(__file__).parent / "lines.npz", x=x, y=y, slope=sl, slope_lo=np.percentile(bs, 2.5, 0), slope_hi=np.percentile(bs, 97.5, 0), r2=r2, y_se=by.std(0), n=T.sum(0)[:, 11])
    np.set_printoptions(precision=3, suppress=True, linewidth=150); print("文件", len(ps), "每组动作数", T.sum(0)[:, 11].astype(int)); print("x\n", x, "\ny\n", y); print("斜率 冒险 普通 求稳 副露 门清", sl, "\n", np.percentile(bs, [2.5, 97.5], 0), "\n分组点 R2", r2)
