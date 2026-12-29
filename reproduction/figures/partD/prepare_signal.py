"""对手信号实验（signal_v2，七个模型、五种对手、160,409 个难分局面）。对着一种对手用 8 副牌山量出每个动作比本局面平均好多少，按大小分组，
看它在另外 16 副牌山上还剩多少，对手不变或换成另四种。python prepare_signal.py → signal.npz"""
import sys, numpy as np; from pathlib import Path; from concurrent.futures import ProcessPoolExecutor
D = Path(__file__).resolve().parents[3] / "explanation/runs/signal_v2"; M = ["L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3"]; ED = np.array([-9, -.24, -.16, -.1, -.06, -.03, -.01, .01, .03, .06, .1, .16, .24, 9])
def one(p):
    f = dict(np.load(p)); r, s = f["rank"], f["meta"][:, 1]; q = -np.stack([r[i][..., x] for i, x in enumerate(s)]).astype("d"); c = np.zeros(q.shape[:2], bool)
    for i, m in enumerate(f["mask"]): x = np.flatnonzero(m); c[i, :len(x)] = f["cand"][i, x] & ~f["explore"][i, x]
    u = ~f["audit"].astype(bool) & (c.sum(1) > 1); q, c, w = q[u], c[u], f["weight"][u]; q = np.where(c[..., None, None], q, 0); n = c.sum(1); q -= q.sum(1, keepdims=True) / n[:, None, None, None]; a, b = q[..., :8].mean(-1)[c], q[..., 16:].mean(-1)[c]; ww = np.repeat((w / n)[:, None], c.shape[1], 1)[c]; out = np.zeros((len(ED) - 1, 4))
    for i in range(5): k = np.digitize(a[:, i], ED) - 1; oth = (b.sum(1) - b[:, i]) / 4; [np.add.at(out[:, j], k, ww * v) for j, v in enumerate((np.ones(len(a)), a[:, i], b[:, i], oth))]
    return int(p.stem), out, int(u.sum())
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); ps = [p for m in M for p in sorted(D.glob(f"**/{m}/[0-9]*.npz"))]; R = list(ProcessPoolExecutor(8).map(one, ps, chunksize=16)); T = np.zeros((1 + max(r[0] for r in R), len(ED) - 1, 4))
    for b, x, _ in R: T[b] += x
    g = lambda t: t[:, 1:] / t[:, :1]; rng = np.random.default_rng(0); n = len(T); B = np.array([g((T * rng.multinomial(n, [1 / n] * n)[:, None, None]).sum(0)) for _ in range(1000)]); m = g(T.sum(0)); np.savez(Path(__file__).parent / "signal.npz", mean=m, lo=np.percentile(B, 2.5, 0), hi=np.percentile(B, 97.5, 0), share=T.sum(0)[:, 0] / T.sum((0, 1))[0]); print(len(ps), sum(r[2] for r in R)); print(m.round(4)); print((T.sum(0)[:, 0] / T.sum((0, 1))[0]).round(3))
