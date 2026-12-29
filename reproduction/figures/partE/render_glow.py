"""E 主图的渐变立体。同一类规则、15 档概率的立体合成一个连续的场：每一点的颜色是从多大概率起才做得到，半透明地画出来，没有切口和描边。
用法: python render_glow.py 输出目录 规则 ... [--px 像素] [--spp 每像素光线数] [--set 名=值 ...]。坐标、视角与 render_boxes.py 相同。
窗口：cx cy half aspect 是画面中心（投影坐标）、半宽和高宽比，放大图就是换一个窗口再渲染一次，不改形状。"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as Fn
from render_boxes import C as C0, FRAME, UP, planes, rgb, view, xyz
H = Path(__file__).resolve().parent
C = dict(C0, el=20., cx=0., cy=0., aspect=1., ramp='#ffd633,#f3e34a,#7ddc7c,#1fc3b8,#2f8fee,#4a45d2', core=20., skin=.3, power=3.6, rimc=.9, rimp=2.6, base=.06, gloss=.30, glossp=26., floor=1., smooth=1.6, shadow=.26, bright=1., pure=.92, body=.97)
RAMPS = dict(passive='#fbf6a0,#c3e85c,#52c97a,#149c93,#1c6a9c,#25488f', seen='#fff1a0,#ffc93a,#ff8b2c,#f0453c,#b5267f,#5f2496', hidden='#dcfbe9,#86e6dd,#38b4f0,#4170ec,#5a3fd0,#3d2390')      # 三类规则各一个色系，浅是 0，深是 100%
RATES = (0, .1, .2, .3, .4, .45, .5, .55, .6, .65, .7, .75, .8, .9, 1); NG = (240, 240, 260); LO, HI = np.array([-1.75, -1.75, -1.85]), np.array([1.75, 1.75, .75])
M1 = np.array([[.4122214708, .5363325363, .0514459929], [.2119034982, .6806995451, .1073969566], [.0883024619, .2817188376, .6299787005]]); M2 = np.array([[.2104542553, .7936177850, -.0040720468], [1.9779984951, -2.4285922050, .4505937099], [.0259040371, .7827717662, -.8086757660]])
def ramp(c, x):
    """在 OKLab 里做单调平滑插值，相邻颜色之间不发灰，也没有突然的转折。"""
    from scipy.interpolate import PchipInterpolator; k = np.array([rgb(h) for h in c['ramp'].split(',')]); k = np.where(k <= .04045, k / 12.92, ((k + .055) / 1.055) ** 2.4); k = np.cbrt(k @ M1.T) @ M2.T; y = PchipInterpolator(np.linspace(0, 1, len(k)), k)(np.asarray(x, float)); y = ((y @ np.linalg.inv(M2).T) ** 3 @ np.linalg.inv(M1).T).clip(0, 1); return np.where(y <= .0031308, y * 12.92, 1.055 * y ** (1 / 2.4) - .055)
@torch.no_grad()
def field(kind, c, dev):
    """返回 (概率场, 合起来的边界的带符号距离)，三维网格。"""
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev); ax = [torch.linspace(LO[i], HI[i], NG[i], device=dev) for i in range(3)]; p = torch.stack(torch.meshgrid(*ax, indexing='ij'), -1).reshape(-1, 3); sd = []
    for r in RATES: e, _ = planes(xyz(np.load(H / 'boxes' / f'{kind}_{r:g}.npz')['body'])); N, D = T(e[:, :3]), T(e[:, 3]); sd.append(torch.cat([(q @ N.T + D).amax(1) for q in p.split(150000)]))
    s = torch.stack(sd); s = torch.cummin(s, 0).values; rt = T(RATES); f = torch.where(s[0] <= 0, 0., 1.)                                                       # 到这一档为止做得到
    for i in range(1, len(rt)): k = (s[i] <= 0) & (s[i - 1] > 0); f = torch.where(k, rt[i - 1] + (rt[i] - rt[i - 1]) * s[i - 1] / (s[i - 1] - s[i]).clamp(min=1e-9), f)
    g = lambda v: v.reshape(NG)[None, None]; F_, S_ = g(f), g(s[-1]); w = c['smooth']; x = torch.arange(-3, 4, device=dev).float(); k = torch.exp(-x * x / 2 / w / w); k = k / k.sum()
    for d in range(3): sh = [1, 1, 1, 1, 1]; sh[2 + d] = 7; pad = [0] * 6; pad[2 * (2 - d)] = pad[2 * (2 - d) + 1] = 3; F_ = Fn.conv3d(Fn.pad(F_, pad, mode='replicate'), k.view(sh)); S_ = Fn.conv3d(Fn.pad(S_, pad, mode='replicate'), k.view(sh))
    return F_, S_
@torch.no_grad()
def render(kind, c, W, spp, dev, steps=170):
    T = lambda x: torch.tensor(np.asarray(x), dtype=torch.float32, device=dev); norm = lambda x: x / x.norm(dim=-1, keepdim=True); lin = lambda x: x.clamp(0, 1) ** 2.2; F_, S_ = field(kind, c, dev); lo, hi = T(LO), T(HI); R = T(view(c)); d = -R[2]; L = norm(R.T @ T([-.55, .62, .60])); Hv = norm(L + R[2]); lut = lin(T(ramp(c, np.linspace(0, 1, 512)))); fe, _ = planes(FRAME); FN, FD = T(fe[:, :3]), T(fe[:, 3]); z0 = FRAME[:, 2].min(); Hh = round(W * c['aspect'])
    def at(G, p): g = ((p - lo) / (hi - lo) * 2 - 1).flip(-1); return Fn.grid_sample(G, g.reshape(1, 1, 1, -1, 3), align_corners=True, padding_mode='border').reshape(p.shape[:-1])
    def normal(p, h=.07): e = torch.eye(3, device=dev) * h; return norm(torch.stack([at(S_, p + e[i]) - at(S_, p - e[i]) for i in range(3)], -1))
    def box(o): nd = d; a, b = (lo - o) / nd, (hi - o) / nd; return torch.minimum(a, b).amax(-1), torch.maximum(a, b).amin(-1)
    ys, xs = torch.meshgrid(torch.arange(Hh, device=dev), torch.arange(W, device=dev), indexing='ij'); ys, xs = ys.flatten(), xs.flatten(); acc = torch.zeros((W * Hh, 4), device=dev)
    for _ in range(spp):
        for q in torch.arange(W * Hh, device=dev).split(60000):
            m = len(q); u = c['cx'] + ((xs[q] + torch.rand(m, device=dev)) / W * 2 - 1) * c['half']; v = c['cy'] + (1 - (ys[q] + torch.rand(m, device=dev)) / Hh * 2) * c['half'] * c['aspect']; o = u[:, None] * R[0] + v[:, None] * R[1] + R[2] * 6; t0, t1 = box(o); L_ = (t1 - t0).clamp(min=0); ts = t0[:, None] + L_[:, None] * (torch.arange(steps, device=dev) + torch.rand(m, 1, device=dev)) / steps; p = o[:, None] + d * ts[..., None]; s = at(S_, p); ins = s < 0; out = torch.zeros((m, 3), device=dev); tr = torch.ones(m, device=dev); hit = ins.any(1)
            k = torch.nonzero(hit)[:, 0]
            if len(k):
                i = ins[k].to(torch.uint8).argmax(1); j = (i - 1).clamp(min=0); a, b = s[k, j], s[k, i]; te = ts[k, j] + (ts[k, i] - ts[k, j]) * (a / (a - b + 1e-9)).clamp(0, 1); pe = o[k] + d * te[:, None]; n = normal(pe); cos = (n @ R[2]).clamp(0, 1); fr = (1 - cos) ** c['rimp']; nl = ((n @ L) * .5 + .5); g = c['gloss'] * (n @ Hv).clamp(min=0) ** c['glossp']; fe_ = at(F_, pe - n * .03); sk = lut[(fe_.clamp(0, 1) * 511).long()]
                al = (c['base'] + c['rimc'] * fr).clamp(max=.92); out[k] += al[:, None] * sk * (.62 + .5 * nl)[:, None] + g[:, None]; al = (al + g).clamp(max=1); tr[k] = tr[k] * (1 - al)          # 表面：边缘厚，中间薄
                f = at(F_, p[k]).clamp(0, 1); sig = (c['skin'] + (c['core'] - c['skin']) * (1 - f) ** c['power']) * ins[k]; tau = sig * (L_[k] / steps)[:, None]; T_ = torch.exp(-torch.cumsum(tau, 1)); Tp = torch.cat([torch.ones(len(k), 1, device=dev), T_[:, :-1]], 1); w = Tp - T_; lit = (.80 + .30 * nl)[:, None] * c['bright']; cov = 1 - T_[:, -1]; mix = (lut[(f * 511).long()] * w[..., None]).sum(1) / cov.clamp(min=1e-4)[:, None]
                inner = torch.where(ins[k], f, 1.).amin(1); one = lut[(inner * 511).long()]; thick = 1 - torch.exp(-(ins[k].float().mean(1) * L_[k]) * 9); a_ = c['pure'] * c['body'] * thick + (1 - c['pure']) * cov; col = (c['pure'] * one + (1 - c['pure']) * mix) * lit * a_[:, None]          # 主要取视线上最里面一层的颜色，前后不混
                out[k] += tr[k][:, None] * col; tr[k] = tr[k] * (1 - a_)
            tf = (z0 - o[:, 2]) / d[2]; pf = o + d * tf[:, None]; k = torch.nonzero(((pf @ FN.T + FD) < 1e-4).all(1) & (tr > .02))[:, 0]
            if len(k) and c['floor']:
                l = norm(T([0., 0, 1.]) + .25 * L + torch.randn(len(k), 3, device=dev) * c['shadowsoft']); tt = (torch.arange(24, device=dev) + torch.rand(len(k), 1, device=dev)) / 24 * 2.6; sh = (at(S_, pf[k][:, None] + l[:, None] * tt[..., None]) < 0).float().mean(1) * 2.6; sa = c['shadow'] * (1 - torch.exp(-sh * 2.2)); out[k] += (tr[k] * sa)[:, None] * lin(T([.52, .52, .72])); tr[k] = tr[k] * (1 - sa)
            acc[q, :3] += out; acc[q, 3] += 1 - tr
    acc /= spp; al = acc[:, 3:].clamp(0, 1); s = (acc[:, :3] + 1 - al).clamp(0, 1) ** (1 / 2.2); return torch.cat([((s - 1 + al) / al.clamp(min=1e-4)).clamp(0, 1), al], 1).reshape(Hh, W, 4).cpu().numpy()
if __name__ == '__main__':
    from PIL import Image
    a = sys.argv[1:]; out = Path(a.pop(0)); out.mkdir(parents=True, exist_ok=True); W, spp, names = 500, 6, []
    while a:
        q = a.pop(0)
        if q == '--px': W = int(a.pop(0))
        elif q == '--spp': spp = int(a.pop(0))
        elif q == '--set': continue
        elif '=' in q: k, v = q.split('=', 1); C[k] = v if isinstance(C[k], str) else float(v)
        else: names.append(q)
    json.dump(C, open(out / 'camera.json', 'w'), indent=1)
    for k in names: t0 = time.time(); Image.fromarray((render(k, dict(C, ramp=RAMPS[k]), W, spp, 'cuda') * 255 + .5).astype(np.uint8), 'RGBA').save(out / f'{k}.png'); print(k, f'{time.time() - t0:.0f}s {torch.cuda.max_memory_allocated() / 1e9:.1f}G', flush=True)
