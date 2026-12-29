"""D 主图的数据。python prepare.py  →  data.npz
a 加密赛与主循环赛合并拟合的 Elo、放铳率。b 主循环赛按计分、按另三家风格分别算七条线（四个时点合并）的成绩。c 八副牌山量出的动作差距，换对手后在新牌山上的保留。"""
import sys, json, numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
R = Path(__file__).resolve().parents[3]; X = R / "explanation"; sys.path[:0] = [str(X / "v14_elo/lines"), str(X / "v19_d_check")]
import schedule as S, signal_keep as K
L = ["L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3"]; B = 200
def tables():
    z = np.load(X / "runs/d_elo_20261222/games.npz"); q = z["seats"][::4].astype(int); r = z["rank"].reshape(-1, 4, 4); rk = np.stack([np.stack([r[:, k, (m - k) % 4] for k in range(4)], 1) for m in range(4)], 1)
    ln = np.array([L.index(x.rsplit("_", 1)[0]) if x.rsplit("_", 1)[0] in L else -1 for x in S.OLD]); st = np.array([1 if x[:3] in ("L-3", "L-2", "L-1") else -1 if x[:3] in ("L+1", "L+2", "L+3") else 0 for x in S.OLD]); a = st[q]; lean = a.sum(1, keepdims=True) - a; g = np.digitize(lean, [-1.5, 1.5])      # 0 偏保守 1 平衡 2 偏激进
    U = np.array([json.load(open(R / f"server_archives/20261222_v9/3090/configs/v9/{l}.json"))["utility"] for l in ("L-3", "L0", "L+3")]); W = len(q); blk = np.arange(W) % 400; cnt = np.zeros((400, 7, 3, 4))
    for m in range(4):
        o = ln[q[:, m]] >= 0
        for k in range(4): np.add.at(cnt, (blk[o], ln[q[o, m]], g[o, m], k), (rk[o, m] == k).sum(1))
    def f(c): p = c.sum(1); p = p / p.sum(1, keepdims=True); t = c / c.sum(2, keepdims=True); return p @ U.T, t @ U[1]
    rng = np.random.default_rng(0); b = [f((cnt * rng.multinomial(400, [1 / 400] * 400)[:, None, None, None]).sum(0)) for _ in range(B)]; s, t = f(cnt.sum(0)); return s, t, np.array([x[0] for x in b]), np.array([x[1] for x in b])
def keep():
    ps = [p for m in K.M for p in sorted(K.D.glob(f"**/{m}/[0-9]*.npz"))]; T = np.zeros((400, 2, 5, 5))
    with ProcessPoolExecutor(8) as ex:
        for m, b, x, _ in ex.map(K.one, ps, chunksize=16): T[b] += x[:2]
    f = lambda t: t[0] / np.diag(t[1])[:, None]; T = T[T.any((1, 2, 3))]; rng = np.random.default_rng(0); n = len(T); return f(T.sum(0)), np.array([f((T * rng.multinomial(n, [1 / n] * n)[:, None, None, None]).sum(0)) for _ in range(1000)])
if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); z = np.load(X / "v14_elo/lines/fit.npz"); s, t, sb, tb = tables(); k, kb = keep(); np.savez(Path(__file__).parent / "data.npz", names=z["names"], elo=z["e"], elo_se=(z["eb"] - z["eb"][:, [32]]).std(0), deal=100 * z["sty"][:, 0], score=s, score_b=sb, table=t, table_b=tb, keep=k, keep_b=kb)
    assert z["names"][32] == "pi0"; np.set_printoptions(precision=2, suppress=True); d = lambda x: 100 * (x - x.mean(0)); print("计分 只奖第一/标准/只罚第四\n", d(s)); print("同桌 保守/平衡/激进\n", d(t), "\n误差\n", 100 * (tb - tb.mean(1, keepdims=True)).std(0)); print("保留 %\n", 100 * k); print("对角", np.diag(k).mean(), "非对角", (k.sum() - np.trace(k)) / 20)
