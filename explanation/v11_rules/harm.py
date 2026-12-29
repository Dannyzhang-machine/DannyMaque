"""损人曲线 H(h)：其余各家按精确均衡打，一家自己多亏 h，最多能让指定的一家多亏多少。
只用规则：对每个 μ，行动者倒推最大化 −u_受害者 + μ·u_自己（μ 扫描给出精确的凹前沿；混合打法在前沿上连线）。
两人零和：u_受害者 = −u_自己，所以 H ≤ 0，任何偏离都只会送钱。
检验（先定后看）：H(0.01) 对 results/sweep 里 48 个求胜策略的宽度，51 个规则。"""
import json, time
from pathlib import Path
import numpy as np, torch
from race import Race
from spe import spe
from sweep import groups

HERE = Path(__file__).resolve().parent
MU = np.concatenate([[0.], np.geomspace(1e-2, 1e5, 43)])


@torch.no_grad()
def curve(g, ref):
    n, S, act = g.n, g.S, ref.argmax(-1)                       # ref 是纯策略
    KS = [(k, m) for k in range(1, n) for m in MU]; L = len(KS)
    ks = torch.tensor([k for k, _ in KS], device=g.dev); mu = torch.tensor([m for _, m in KS], device=g.dev, dtype=torch.float64)
    U = torch.as_tensor(g.Urank, device=g.dev, dtype=torch.float64)
    own, vic = np.zeros(L), np.zeros(L)
    for d in range(n):
        ext = U.repeat(1, 2, 1).expand(L + 1, 2 * S, n).clone()  # 第 L 行：全员均衡
        v = (d + ks) % n
        for t in range(g.T - 1, -1, -1):
            s = t % n
            q = torch.stack(g._step_values(ext, s), 2)           # (L+1,S,A,n)
            a = act[g.T - t - 1][g.relidx_t[s]][None].expand(L + 1, S).clone()
            if s == d:
                qv = torch.gather(q[:L], 3, v[:, None, None, None].expand(L, S, g.A, 1))[..., 0]
                a[:L] = (mu[:, None, None] * q[:L, ..., d] - qv).argmax(-1)
            ext[:, :S] = torch.gather(q, 2, a[:, :, None, None].expand(L + 1, S, 1, n))[:, :, 0]
        r = ext[:, g.start]
        own += (r[L, d] - r[:L, d]).cpu().numpy() / n
        vic += (r[L, v] - r[torch.arange(L, device=g.dev), v]).cpu().numpy() / n
    return own.reshape(n - 1, -1), vic.reshape(n - 1, -1)       # [受害者位置, μ]


def at(own, vic, h):
    """预算 h 内的最大伤害：前沿点加“不动”(0,0)，线性插值，对受害者位置取最大。"""
    best = 0.
    for o, v in zip(own, vic):
        p = sorted([(0., 0.)] + [(max(a, 0.), b) for a, b in zip(o, v)])
        xs, ys = [], []
        for x, y in p:
            if xs and x - xs[-1] < 1e-12: ys[-1] = max(ys[-1], y)
            else: xs.append(x); ys.append(y)
        best = max(best, float(np.interp(h, xs, ys)), max([y for x, y in zip(xs, ys) if x <= h]))
    return best


rank = lambda x: np.argsort(np.argsort(x)).astype(float)
if __name__ == "__main__":
    path = HERE / "results/harm.json"; out = json.load(open(path)) if path.exists() else {}
    for name, ru in {k: v for gr in groups().values() for k, v in gr.items()}.items():
        if name in out: continue
        t0 = time.time(); g = Race(ru); ref, _, _ = spe(g); o, v = curve(g, ref)
        cls = "n2" if ru.n == 2 else ("multi" if ru.D > 0 and ru.target != "forced" else "no")
        out[name] = dict(cls=cls, n=ru.n, own=o.tolist(), vic=v.tolist())
        json.dump(out, open(path, "w")); del g; torch.cuda.empty_cache()
        print(f"{name:18s} {cls:5s} " + " ".join(f"H({h:g})={at(o, v, h):.4f}" for h in (1e-6, 1e-3, 1e-2, 1e-1)) + f" ({time.time()-t0:.0f}s)", flush=True)
    rows = []
    for name, r in out.items():
        s = json.load(open(HERE / "results/sweep" / f"{name}.json")); w = np.array([x["width"] for x in s["profile"]])
        rows.append(dict(name=name, cls=r["cls"], H={h: at(np.array(r["own"]), np.array(r["vic"]), h) for h in (1e-6, 1e-3, 1e-2, 1e-1)},
                         width=s["global_"]["width"], sym=s["global_"]["sym"], top=float(w[-5:].mean()), r2=s["global_"]["r2"], G=s["dependence"]["all_top"]["G"]))
    print("\n秩相关（主检验 h=0.01）")
    for lab, sel in (("all51", rows), ("n>=3", [r for r in rows if r["cls"] != "n2"]), ("no-choice", [r for r in rows if r["cls"] == "no"]), ("choice", [r for r in rows if r["cls"] == "multi"])):
        for h in (1e-3, 1e-2, 1e-1):
            a = rank(np.array([r["H"][h] for r in sel]))
            print(f"  {lab:10s} {len(sel):2d} h={h:g}", {k: round(float(np.corrcoef(a, rank(np.array([r[k] for r in sel])))[0, 1]), 2) for k in ("width", "sym", "top", "r2", "G")})
