"""E 主图里的彩色立体。读 fine/，每个立体输出一张透明底的图，外框、圆点、三角和文字由 draw.py 用同一投影叠上去。
用法: python render_boxes.py 输出目录 规则_得手率 ... [--px 像素] [--spp 每像素光线数] [--set 名=值 ...]
坐标：高度是自己的平均名次（越高越好），水平三个方向是下家、对家、上家谁吃亏。等距投影，三根轴都不拉伸。"""
import json, os, sys, time
from itertools import permutations
from pathlib import Path
import numpy as np, torch
from scipy.spatial import ConvexHull
H = Path(__file__).resolve().parent
C = dict(az=-62., el=31., half=2.32, tau=.022, line=.0075, step=.25, linea=.42, lo=-.55, hi=.75, sky=.10, gloss=.22, glossp=30., rim=.16, sat=.62, mid='#ffe3c8', middeep='#f6b88e', shadow=.30, shadowsoft=.24, c1='#ff9a62', c2='#6fbcfb', c3='#ffdb62', d1='#ee6440', d2='#3f86e6', d3='#f7a63a', ink='#6b3f2c')
rgb = lambda h: np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
B4 = np.array([[1, -.5, -.5], [0, 3**.5 / 2, -3**.5 / 2]]) * (2 / 3)**.5; UP = (4 / 3)**.5
def xyz(V): V = np.atleast_2d(np.asarray(V, float))[:, :4]; return np.c_[(V[:, 1:] - 2.5) @ B4.T, -(V[:, 0] - 2.5) * UP]
def view(c=C):                                                             # 行：右、上、朝向读者
    a, e = np.radians(c['az']), np.radians(c['el']); return np.array([[-np.sin(a), np.cos(a), 0], [-np.sin(e) * np.cos(a), -np.sin(e) * np.sin(a), np.cos(e)], [np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)]])
FRAME = xyz(list(permutations([1., 2, 3, 4])))
def planes(X):
    h = ConvexHull(X); t = X[h.simplices]; ar = np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1); e, i = np.unique(h.equations.round(6), axis=0, return_inverse=True); return e, np.bincount(i.ravel(), ar)
@torch.no_grad()
def render(name, c, W, spp, dev):
    z = np.load(H / os.environ.get('DATA', 'fine') / f'{name}.npz'); X = xyz(z['body']); T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev); e, ar = planes(X); N, D = T(e[:, :3]), T(e[:, 3]); ar = T(ar / ar.max()).clamp(min=1e-4); R = T(view(c)); norm = lambda x: x / x.norm(dim=-1, keepdim=True)
    L = norm(R.T @ T([-.55, .62, .60])); Hv = norm(L + R[2]); fe, _ = planes(FRAME); FN, FD = T(fe[:, :3]), T(fe[:, 3]); z0 = FRAME[:, 2].min(); base, deep = (T(np.stack([rgb(c[a + b]) for b in '123'])) for a in 'cd'); lin = lambda x: x.clamp(0, 1) ** 2.2; bm = T(B4)
    acc = torch.zeros((W * W, 4), device=dev); ys, xs = torch.meshgrid(torch.arange(W, device=dev), torch.arange(W, device=dev), indexing='ij'); ys, xs = ys.flatten(), xs.flatten(); d = -R[2]; levels = torch.arange(1, 4.01, c['step'], device=dev); lz = -(levels - 2.5) * UP
    def hit(o, d):                                                         # 光线与凸体，返回入点距离，没碰到为 inf
        nd = (N * d).sum(-1); a = -(o @ N.T + D) / torch.where(nd.abs() < 1e-9, 1e-9, nd); t0 = torch.where(nd < 0, a, -1e9).amax(1); t1 = torch.where(nd > 0, a, 1e9).amin(1); return torch.where((t0 < t1) & (t1 > 0), t0, torch.full_like(t0, float('inf')))
    def sun(o, k):                                                         # 地面每点朝随机偏一点的光源看，是否被挡
        l = norm(T([.0, .0, 1.]) + .25 * L + torch.randn(k, 3, device=dev) * c['shadowsoft']); nd = l @ N.T; a = -(o @ N.T + D) / torch.where(nd.abs() < 1e-9, 1e-9, nd); return torch.where(nd < 0, a, -1e9).amax(1) < torch.where(nd > 0, a, 1e9).amin(1)
    for _ in range(spp):
        for q in torch.arange(W * W, device=dev).split(12000):
            u = ((xs[q] + torch.rand(len(q), device=dev)) / W * 2 - 1) * c['half']; v = (1 - (ys[q] + torch.rand(len(q), device=dev)) / W * 2) * c['half']; o = u[:, None] * R[0] + v[:, None] * R[1] + R[2] * 6; t = hit(o, d); k = torch.nonzero(torch.isfinite(t))[:, 0]
            if len(k):
                p = o[k] + d * t[k, None]; w = torch.exp((p @ N.T + D) / c['tau']) * ar; n = norm(w @ N); hz = p[:, :2]; r = hz.norm(dim=1, keepdim=True); s = (r / c['sat']).clamp(0, 1); s = s * s * (3 - 2 * s); f = (hz @ bm).clamp(min=0) ** 1.5; f = f / (f.sum(1, keepdim=True) + 1e-9); s = s * (1 - 2.6 * f[:, 1:2] * f[:, 2:3]).clamp(min=.2);
                tone = lambda b, m0: T(rgb(c[m0])) * (1 - s) + s * (f @ b); nl = n @ L; m = ((nl - c['lo']) / (c['hi'] - c['lo'])).clamp(0, 1); m = (m * m * (3 - 2 * m))[:, None]   # 背光面转向更深的邻近暖色，不加灰
                sh = lin(tone(deep, 'middeep')) * (1 - m) + lin(tone(base, 'mid')) * m; sh = sh * (1 - c['sky'] * (1 - n[:, 2:]) / 2); cosv = (n @ R[2]).clamp(0, 1); g = c['gloss'] * (n @ Hv).clamp(min=0) ** c['glossp'] + c['rim'] * (1 - cosv) ** 3
                slope = (1 - n[:, 2] ** 2).clamp(min=.02).sqrt(); on = ((p[:, 2:] - lz).abs().amin(1) < c['line'] * slope) & (r[:, 0] > .1); sh = torch.where(on[:, None], sh * (1 - c['linea']) + c['linea'] * lin(T(rgb(c['ink']))), sh); sh = sh + (1 - sh).clamp(min=0) * g[:, None]; acc[q[k], :3] += sh; acc[q[k], 3] += 1
            k = torch.nonzero(~torch.isfinite(t))[:, 0]; tf = (z0 - o[k, 2]) / d[2]; p = o[k] + d * tf[:, None]; ins = ((p @ FN.T + FD) < 1e-4).all(1); k, p = k[ins], p[ins]
            if len(k): m = sun(p, len(p)).float() * c['shadow']; acc[q[k], :3] += m[:, None] * lin(T([.45, .52, .66])); acc[q[k], 3] += m
    acc /= spp; al = acc[:, 3:].clamp(0, 1); s = (acc[:, :3] + 1 - al).clamp(0, 1) ** (1 / 2.2); return torch.cat([((s - 1 + al) / al.clamp(min=1e-4)).clamp(0, 1), al], 1).reshape(W, W, 4).cpu().numpy()
if __name__ == '__main__':
    from PIL import Image
    a = sys.argv[1:]; out = Path(a.pop(0)); out.mkdir(parents=True, exist_ok=True); W, spp, names = 500, 16, []
    while a:
        q = a.pop(0)
        if q == '--px': W = int(a.pop(0))
        elif q == '--spp': spp = int(a.pop(0))
        elif q == '--set': continue
        elif '=' in q: k, v = q.split('='); C[k] = v if isinstance(C[k], str) else float(v)
        else: names.append(q)
    json.dump(C, open(out / 'camera.json', 'w'), indent=1); dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    for k in names: t0 = time.time(); Image.fromarray((render(k, C, W, spp, dev) * 255 + .5).astype(np.uint8), 'RGBA').save(out / f'{k}.png'); print(k, f'{time.time() - t0:.0f}s', flush=True)
