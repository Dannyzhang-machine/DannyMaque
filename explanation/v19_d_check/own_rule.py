"""七条线各自走到第 200 轮，换七种计分分别算进步（×100）。行是线，列是计分。python own_rule.py"""
import io, contextlib, runpy, numpy as np; from pathlib import Path
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(str(Path(__file__).resolve().parents[2] / "paper/figures/partD/check_push.py"))
d, b, U, L, z, N = (g[k] for k in ("d", "b", "U", "L", "z", "N")); np.set_printoptions(precision=2, suppress=True, linewidth=150); C, B = z["C"], z["cb"]; p = N.index("pi0"); I = [N.index(f"{l}_200") for l in L]
for t, x, y in (("平滑后", d, b), ("第 200 轮原始", C[I] - C[p], B[:, I] - B[:, [p]])):
    G, R = 100 * x @ U.T, 100 * y @ U.T; print(t, "\n", G, "\n每种计分下最高的线", [L[i] for i in G.argmax(0)])
    for j in range(7): k = max((i for i in range(7) if i != j), key=lambda i: G[i, j]); q = R[:, j, j] - R[:, k, j]; print(f"  计分 {L[j]}：自己减其余最高的 {L[k]} {G[j, j] - G[k, j]:+.2f} ± {q.std():.2f}")
