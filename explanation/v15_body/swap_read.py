"""换对手：形状整体搬了多远（竖线中心），高多少，偏离竖线多粗（水平投影的最大直径）；四种固定打法的高低顺序变不变。单位都是名次空间里的长度。"""
from cage_fig import *; from scipy.spatial.distance import pdist
C = ConvexHull(CAGE).volume; T5 = ["EEE", "UEE", "UUU", "KKK", "SSS"]
for r in ("race4", "race4_dealin", "race4_target"):
    D = np.load(H / f"results/swap_{r}.npz"); print("\n" + r); hor = []
    for T in T5 + ["JOINT"]:
        X = xyz(D[T]); V = ConvexHull(X).volume / C; o = D[T][:, 0]; w = pdist(X[:, :2]).max(); c = X[:, :2].mean(0); hor.append(X)
        s = f"{T:6s} 自己 {o.min():.2f}..{o.max():.2f} 高 {np.ptp(X[:,2]):.2f} 粗 {w:.2f} 占框长度 {V**(1/3):.3f} 体积 {V:.4%}"
        if T != "JOINT": f = D["fix_" + T]; s += " | 顺位 " + " ".join(f"{m}{f[i,0]:.3f}" for i, m in enumerate("EUSK")) + "  次序 " + "".join("EUSK"[i] for i in np.argsort(f[:, 0]))
        print(s)
    U = np.vstack(hor[:-1]); print("五组对手直接并起来的凸包 占框长度", round((ConvexHull(U).volume / C) ** (1/3), 3))
    # 可加检验：同一打法换桌，竖直位移是否一致；水平位移是否一致
    P = np.stack([xyz(D["fix_" + T]) for T in T5]); R2 = P - P.mean(0, keepdims=True) - P.mean(1, keepdims=True) + P.mean((0, 1)); print("四打法×五桌：竖直不可加残差最大", abs(R2[..., 2]).max().round(3), "水平", np.linalg.norm(R2[..., :2], axis=-1).max().round(3), "| 打法间竖直跨度", np.ptp(P.mean(0)[:, 2]).round(3))
