import cage; from cage import *
def fine(n, m=48):
    lam = np.r_[-np.geomspace(300, 3e-2, 10), 0., np.geomspace(3e-2, 300, 26)]; B = np.array([[1, -.5, -.5], [0, 3**.5/2, -3**.5/2]]) * (2/3)**.5
    return np.array([np.r_[-l, np.array([np.cos(p), np.sin(p)]) @ B] for p in np.arange(m) * 2 * np.pi / m for l in lam])
for name in sys.argv[1:]:
    g = Race(R4[name]); ref, _, k = spe(g); W = fine(4); np.savez(H / f"results/fine_{name}.npz", V=cage(g, ref, W), W=W); print(name, "ok", flush=True); del g; torch.cuda.empty_cache()
