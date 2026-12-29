"""每个规则两条曲线：允许让出 h 名时，冒险能伸多宽（两侧），针对能有多厚。用法 python curves.py 分片 总片数"""
import body32 as B; from body32 import *; from sweep import groups
B.PHI = np.array([0, np.pi / 2, np.pi]); B.LAM = np.concatenate([[0.], np.geomspace(5e-2, 3e2, 13)]); HS = np.r_[1e-6, np.linspace(.0025, .1, 40)]
def lim(z, y, h):
    b = max(0., y[z <= h].max()); i, j = np.nonzero((z[:, None] <= h) & (z[None] > h))
    return max(b, (y[i] + (y[j] - y[i]) * (h - z[i]) / (z[j] - z[i])).max()) if len(i) else b
if __name__ == "__main__":
    a, m = map(int, sys.argv[1:]); (H / "results/curves32").mkdir(parents=True, exist_ok=True)
    R = {k: v for gr in groups().values() for k, v in gr.items()}
    for name in sorted(R)[a::m]:
        p = H / f"results/curves32/{name}.json"
        if p.exists(): continue
        t0 = time.time(); g = Race(R[name]); ref, _, k = spe(g); assert k is not None
        V, _ = vertices(g, ref); V = np.vstack([np.zeros(3), V]); assert V[:, 0].min() > -1e-4, (name, V[:, 0].min())
        c = np.array([[lim(V[:, 0], -V[:, 1], h), lim(V[:, 0], V[:, 1], h), lim(V[:, 0], V[:, 2], h)] for h in HS])
        json.dump(dict(rule=g.ru.tag(), h=HS.tolist(), safe=c[:, 0].tolist(), risky=c[:, 1].tolist(), target=c[:, 2].tolist()), open(p, "w")); print(name, f"{time.time()-t0:.0f}s", c[12].round(3), flush=True)
        del g; torch.cuda.empty_cache()
