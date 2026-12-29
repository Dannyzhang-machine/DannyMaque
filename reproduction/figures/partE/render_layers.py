"""E 主图的叠层立体：同一类规则、不同概率下的立体叠在一起，朝读者的一角切开。切面上的颜色是一个结果从哪一档概率起才做得到。
用法: python render_layers.py 输出目录 规则 ... [--px 像素] [--spp 每像素光线数] [--set 名=值 ...]。坐标、视角与 render_boxes.py 相同。"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
from render_boxes import C as C0, FRAME, UP, planes, rgb, view, xyz
H = Path(__file__).resolve().parent
C = dict(C0, open=118., turn=0., ramp='#ffeb9a,#ffc94f,#ff9c57,#fb7990,#b186f1,#6db5fa', shade=.80, linew=.0055, facelight=.10)
RATES = (0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1)
def ramp(c, x):                                                             # 概率 → 颜色，draw.py 的横轴也用它
    k = np.array([rgb(h) for h in c['ramp'].split(',')]); return np.stack([np.interp(x, np.linspace(0, 1, len(k)), k[:, i]) for i in range(3)], -1)
@torch.no_grad()
def render(kind, c, W, spp, dev):
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev); norm = lambda x: x / x.norm(dim=-1, keepdim=True); lin = lambda x: x.clamp(0, 1) ** 2.2; n = len(RATES); E = []
    for p in RATES:
        e, ar = planes(xyz(np.load(H / 'boxes' / f'{kind}_{p:g}.npz')['body'])); o = np.argsort(-ar); E.append((T(e[o, :3]), T(e[o, 3]), T(ar[o] / ar.max()).clamp(min=1e-4)))
    R = T(view(c)); d = -R[2]; L = norm(R.T @ T([-.55, .62, .60])); Hv = norm(L + R[2]); fe, _ = planes(FRAME); FN, FD = T(fe[:, :3]), T(fe[:, 3]); z0 = FRAME[:, 2].min(); cols = T(ramp(c, np.array(RATES))); lz = -(torch.arange(1, 4.01, c['step'], device=dev) - 2.5) * UP
    az = np.radians(c['az'] + c['turn']); h = np.radians(c['open'] / 2); K = T([[-np.sin(az + s * h) * -s, np.cos(az + s * h) * -s, 0] for s in (1, -1)])                     # 切掉的区域：K·x > 0 两条都成立
    def span(o, N, D): nd = N @ d; a = -(o @ N.T + D) / torch.where(nd.abs() < 1e-9, 1e-9, nd); return torch.where(nd < 0, a, -1e9).amax(1), torch.where(nd > 0, a, 1e9).amin(1)
    def shadow(o):
        l = norm(T([0., 0, 1.]) + .25 * L + torch.randn(len(o), 3, device=dev) * c['shadowsoft']); N, D, _ = E[-1]; f = lambda nd, h: h / torch.where(nd.abs() < 1e-9, 1e-9, nd); nd = l @ N.T; a = f(nd, -(o @ N.T + D)); s0, s1 = torch.where(nd < 0, a, -1e9).amax(1), torch.where(nd > 0, a, 1e9).amin(1)
        kd = l @ K.T; a = f(kd, -(o @ K.T)); w0, w1 = torch.where(kd > 0, a, -1e9).amax(1), torch.where(kd < 0, a, 1e9).amin(1); return (s0 < s1) & ((w0 >= w1) | (s0 < w0) | (s1 > w1))                                                          # 切口里没有东西，不投影
    def smooth(p, i): N, D, ar = E[i]; w = torch.exp((p @ N.T + D) / c['tau']) * ar; return norm(w @ N)
    def lit(col, nn, gloss=1.):
        m = (((nn @ L) - c['lo']) / (c['hi'] - c['lo'])).clamp(0, 1); m = (m * m * (3 - 2 * m))[:, None]; b = lin(col); deep = lin(col * c['shade']) * T([1., .90, .94]); g = c['gloss'] * gloss * (nn @ Hv).clamp(min=0) ** c['glossp'] + c['rim'] * gloss * (1 - (nn @ R[2]).clamp(0, 1)) ** 3; x = deep * (1 - m) + b * m; return x + (1 - x).clamp(min=0) * g[:, None]
    ys, xs = torch.meshgrid(torch.arange(W, device=dev), torch.arange(W, device=dev), indexing='ij'); ys, xs = ys.flatten(), xs.flatten(); acc = torch.zeros((W * W, 4), device=dev)
    for _ in range(spp):
        for q in torch.arange(W * W, device=dev).split(30000):
            m = len(q); u = ((xs[q] + torch.rand(m, device=dev)) / W * 2 - 1) * c['half']; v = (1 - (ys[q] + torch.rand(m, device=dev)) / W * 2) * c['half']; o = u[:, None] * R[0] + v[:, None] * R[1] + R[2] * 6; t0, t1 = (torch.stack(x, 1) for x in zip(*[span(o, N, D) for N, D, _ in E])); ok = t0 < t1
            nd = K @ d; a = -(o @ K.T) / nd; w0 = torch.where(nd > 0, a, -1e9).amax(1, keepdim=True); w1 = torch.where(nd < 0, a, 1e9); face = w1.argmin(1); w1 = w1.amin(1, keepdim=True); w0 = torch.minimum(w0, w1)                             # 视线在切口里的一段
            ins = (t0 > w0) & (t0 < w1); cand = torch.where(ok, torch.where(ins, torch.where(w1 < t1, w1, 1e9), t0), 1e9); t, i = cand.min(1); cut = ins.gather(1, i[:, None])[:, 0]; k = torch.nonzero(t < 1e8)[:, 0]
            if len(k):
                p = o[k] + d * t[k, None]; cu = cut[k]; first = ((t0[k] <= t[k, None] + 1e-5) & (t1[k] >= t[k, None] - 1e-5) & ok[k]).to(torch.uint8).argmax(1); lay = torch.where(cu, first, i[k]); out = torch.zeros((len(k), 3), device=dev)
                for j in lay.unique().tolist():
                    s = torch.nonzero(lay == j)[:, 0]; pp = p[s]; fc = cu[s]; nn = torch.where(fc[:, None], -K[face[k[s]]], smooth(pp, j)); col = cols[j].expand(len(s), 3); x = lit(cols[-1].expand(len(s), 3), nn, 1.); r = pp[:, :2].norm(dim=1); flat = lin(col) * (1 - c['facelight'] * face[k[s]].float() - .16 * torch.exp(-r / .10))[:, None]; x = torch.where(fc[:, None], flat, x)
                    slope = (1 - nn[:, 2] ** 2).clamp(min=.02).sqrt(); on = ~fc & ((pp[:, 2:] - lz).abs().amin(1) < c['line'] * slope) & (pp[:, :2].norm(dim=1) > .1); x = torch.where(on[:, None], x * .72, x)
                    N, D, _ = E[j]; edge = fc & ((pp @ N.T + D).amax(1) > -c['linew']); x = torch.where(edge[:, None], lin(cols[j] * .74), x); out[s] = x
                acc[q[k], :3] += out; acc[q[k], 3] += 1
            k = torch.nonzero(t > 1e8)[:, 0]; tf = (z0 - o[k, 2]) / d[2]; p = o[k] + d * tf[:, None]; inn = ((p @ FN.T + FD) < 1e-4).all(1); k, p = k[inn], p[inn]
            if len(k): m = shadow(p).float() * c['shadow']; acc[q[k], :3] += m[:, None] * lin(T([.45, .52, .66])); acc[q[k], 3] += m
    acc /= spp; al = acc[:, 3:].clamp(0, 1); s = (acc[:, :3] + 1 - al).clamp(0, 1) ** (1 / 2.2); return torch.cat([((s - 1 + al) / al.clamp(min=1e-4)).clamp(0, 1), al], 1).reshape(W, W, 4).cpu().numpy()
if __name__ == '__main__':
    from PIL import Image
    a = sys.argv[1:]; out = Path(a.pop(0)); out.mkdir(parents=True, exist_ok=True); W, spp, names = 500, 8, []
    while a:
        q = a.pop(0)
        if q == '--px': W = int(a.pop(0))
        elif q == '--spp': spp = int(a.pop(0))
        elif q == '--set': continue
        elif '=' in q: k, v = q.split('='); C[k] = v if isinstance(C[k], str) else float(v)
        else: names.append(q)
    json.dump(C, open(out / 'camera.json', 'w'), indent=1)
    for k in names: t0 = time.time(); Image.fromarray((render(k, C, W, spp, 'cuda') * 255 + .5).astype(np.uint8), 'RGBA').save(out / f'{k}.png'); print(k, f'{time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f}G', flush=True)
