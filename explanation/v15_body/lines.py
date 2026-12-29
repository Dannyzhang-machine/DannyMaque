"""小游戏里照搬 D：同一起点，θ=-3..3 七条线各自自对弈（谁都没专门练过针对），每条取四个时点，四家混桌。
统计量与麻将的 i_width_lines.py 相同：T[i,j] = 线 j 在场时线 i 的平均名次，去掉行、列效应后剩下的，用独立的两批桌子无偏估计，除以实力跨度。
对局价值精确，只有桌子是抽的。real 取自 cross.py（规则里真实的针对价值，与这批线无关）。"""
import sys, json, time, dataclasses; from cage import *; from sweep import groups; TH = range(-3, 4)
def main(name, ru, tables=1600, warm=6, alpha=.3, keep=(2, 4, 6, 8), seed=0):
    g = Race(ru); n = g.n; half = (n - 1) / 2; z = np.zeros((1, n - 1), int); mix = lambda c, G: ((1 - alpha) * c.float() + alpha * G.onehot(G.focal_q(c[None], z, want_q=False)[2][0]).float()).half()
    cur = g.const_policy([1. / g.A] * g.A)
    for _ in range(warm): cur = mix(cur, g)
    bank, line = [cur], [-1]
    for i, th in enumerate(TH):
        G = Race(dataclasses.replace(ru, theta=float(th))); c = cur
        for k in range(1, max(keep) + 1):
            c = mix(c, G)
            if k in keep: bank.append(c); line.append(i)
        del G
    bank, line = torch.stack(bank), np.array(line); rng = np.random.default_rng(seed); K = 7; T = np.stack([rng.permutation(np.arange(1, len(bank)))[:n] for _ in range(tables)]); rot = np.concatenate([np.roll(T, r, 1) for r in range(n)]); u = g.evaluate(bank, rot, batch=256) * -half; m = np.mean([np.roll(u[r * tables:(r + 1) * tables], -r, 1) for r in range(n)], 0)   # 桌 × 原座
    L = line[T]; nb = 40; blk = np.arange(tables) % nb; s = np.zeros((nb, K, K)); c = np.zeros((nb, K, K))
    for i in range(n):
        for j in range(n):
            if i != j: ok = L[:, i] != L[:, j]; np.add.at(s, (blk[ok], L[ok, i], L[ok, j]), m[ok, i]); np.add.at(c, (blk[ok], L[ok, i], L[ok, j]), 1)
    off = ~np.eye(K, dtype=bool); ii, jj = np.nonzero(off); D = np.zeros((len(ii), 2 * K)); D[np.arange(len(ii)), ii] = 1; D[np.arange(len(ii)), K + jj] = 1; H_ = np.linalg.pinv(D); Q = np.eye(len(ii)) - D @ H_
    tot = lambda b: (s[b].sum(0) / np.maximum(c[b].sum(0), 1))[off]; full = tot(slice(None)); k = H_ @ full; rg = float(np.ptp(k[:K])); df = len(ii) - 2 * K + 1; v = []
    for _ in range(200): p = rng.permutation(nb); v.append((Q @ tot(p[:nb // 2])) @ (Q @ tot(p[nb // 2:])) / df)
    v = np.mean(v); return dict(range=rg, sd=float(np.sign(v) * abs(v) ** .5), share=float(np.sign(v) * abs(v) ** .5 / rg), naive=float(((Q @ full) ** 2).sum() ** .5 / df ** .5 / rg))
if __name__ == "__main__":
    ALL = {a: v for gr in groups().values() for a, v in gr.items()}; harm = json.load(open(H.parent / "v11_rules/results/harm.json")); O = H / "results/lines"; O.mkdir(exist_ok=True); N3 = [x for x in sorted(ALL) if harm[x]["cls"] != "n2"]; k, m = map(int, sys.argv[1:3])
    for x in (sys.argv[3:] or N3[k::m]):
        if (O / f"{x}.json").exists(): continue
        t0 = time.time(); r = main(x, ALL[x]); r |= dict(cls=harm[x]["cls"], real=json.load(open(H / f"results/cross/{x}.json"))["E"]["real"]); json.dump(r, open(O / f"{x}.json", "w")); print(f"{x:18s}{r['cls']:6s} real {r['real']:.3f} 跨度 {r['range']:.3f} 与同桌有关 {100*r['share']:.1f}% (未扣噪声 {100*r['naive']:.1f}%) {time.time()-t0:.0f}s", flush=True); torch.cuda.empty_cache()
