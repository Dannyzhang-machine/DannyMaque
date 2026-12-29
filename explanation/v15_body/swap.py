"""换对手会怎样改变形状。对手用四种固定打法拼成：E 精确均衡，U 每步均匀乱选，S 总是求稳，K 总是冒险。
桌子写成 (下家, 对家, 上家)。JOINT：四家都任意打，对每个方向一起最大化，得到取遍所有对手的包络（凸包）。"""
from cage import *
TABLES = ["EEE", "UEE", "UUU", "KKK", "SSS", "JOINT"]
def policies(g, ref):
    A = g.A; one = lambda a: torch.eye(A, device=g.dev, dtype=torch.float64)[a].expand(g.T, g.S, A)
    return {"E": ref.double(), "U": torch.full((g.T, g.S, A), 1. / A, device=g.dev, dtype=torch.float64), "S": one(0), "K": one(1)}
@torch.no_grad()
def reach(g, pol, table, W, batch=480, me=None):
    """me 给定时不优化，直接评估固定打法 me（用于核对）。"""
    n, S = g.n, g.S; half = (n - 1) / 2; base = torch.as_tensor((n + 1) / 2 - g.Urank * half, device=g.dev, dtype=torch.float64); out = []
    for i in range(0, len(W), batch):
        w0 = torch.as_tensor(W[i:i + batch], device=g.dev, dtype=torch.float64); L = len(w0); acc = 0
        for d in range(n):
            rel = [(d + k) % n for k in range(n)]; w = torch.zeros((L, n), device=g.dev, dtype=torch.float64); w[:, rel] = w0; ext = base.repeat(2, 1)[None].expand(L, 2 * S, n).clone()
            for t in range(g.T - 1, -1, -1):
                s = t % n; q = torch.stack(g._step_values(ext, s), 2); r = g.relidx_t[s]; k = (s - d) % n
                if (k == 0 and me is None) or table == "JOINT":
                    a = torch.einsum("lsac,lc->lsa", q, w).argmax(-1); ext[:, :S] = torch.gather(q, 2, a[:, :, None, None].expand(L, S, 1, n))[:, :, 0]
                else: ext[:, :S] = torch.einsum("lsac,sa->lsc", q, pol[me if k == 0 else table[k - 1]][g.T - t - 1][r])
            acc = acc + ext[:, g.start][:, rel] / n
        out.append(acc.cpu().numpy())
    return np.vstack(out)
if __name__ == "__main__":
    name = sys.argv[1]; g = Race(R4[name]); ref, _, k = spe(g); assert k is not None; pol = policies(g, ref); W = directions(4, 20)[::1]; one = np.ones((1, 4)); D = {}
    for T in TABLES:
        t0 = time.time(); D[T] = reach(g, pol, T, W); assert abs(D[T].sum(1) - 10).max() < 1e-9
        if T != "JOINT":                                                        # 四种固定打法在这桌上的结果；必须落在形状内（支撑函数不被超过）
            F = np.vstack([reach(g, pol, T, one, me=m) for m in "EUSK"]); D["fix_" + T] = F; assert ((F @ W.T).max(0) <= (D[T] * W).sum(1) + 1e-9).all()
            if T == "EEE": assert abs(F[0] - 2.5).max() < 1e-6 and abs((D[T] * W).sum(1) - (np.load(H / f"results/cage_{name}.npz")["V"][:, :4] @ W.T).max(0)).max() < .05
        print(name, T, f"{time.time()-t0:.0f}s", flush=True)
    for T in TABLES[:-1]: assert ((D[T] @ W.T).max(0) <= (D["JOINT"] * W).sum(1) + 1e-9).all()      # 每个形状都在包络里
    np.savez(H / f"results/swap_{name}.npz", W=W, **D); print(name, "ok")
