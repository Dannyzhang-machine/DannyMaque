"""七条线在名次比例空间里实际走的方向，与各自计分的方向差多少度。python check_push.py"""
import json, numpy as np; from pathlib import Path
R = Path(__file__).resolve().parents[3]; z = np.load(R / "explanation/v14_elo/lines/fit.npz"); N = list(z["names"]); L = ["L-3", "L-2", "L-1", "L0", "L+1", "L+2", "L+3"]
U = np.array([json.load(open(R / f"server_archives/20261222_v9/3090/configs/v9/{l}.json"))["utility"] for l in L], float); print(U.round(2)); U -= U.mean(1, keepdims=True); U /= np.linalg.norm(U, axis=1, keepdims=True)
def D(C):                                            # 每条线随 log 轮数的趋势，共同起点
    out = []
    for l in L:
        q = [v for v in range(10, 201, 10) if f"{l}_{v:03d}" in N]; g = np.log1p(np.array(q) / 10); y = C[[N.index(f"{l}_{v:03d}") for v in q]] - C[N.index("pi0")]; out.append(g @ y / (g @ g) * np.log1p(20))
    return np.array(out)
d = D(z["C"]); b = np.array([D(c) for c in z["cb"]]); un = lambda x: x / np.linalg.norm(x, axis=-1, keepdims=True); ang = lambda x: np.degrees(np.arccos(np.clip((un(x) @ U.T), -1, 1)))
A, B = ang(d), ang(b); print("实际走向（百分点）\n", (100 * d).round(2)); print("行=线 列=目标，夹角\n", A.round(0)); print("与自己目标", [(round(A[i, i]), *np.percentile(B[:, i, i], [2.5, 97.5]).round().tolist()) for i in range(7)]); print("最近目标", [L[i] for i in A.argmin(1)]); print("目标之间相邻夹角", [round(float(np.degrees(np.arccos(U[i] @ U[i + 1]))), 1) for i in range(6)], "两端", round(float(np.degrees(np.arccos(U[0] @ U[6]))), 1)); print("自己计分下的进步×100", (100 * (d * U).sum(1)).round(2), (100 * (b * U).sum(2).std(0)).round(2))
