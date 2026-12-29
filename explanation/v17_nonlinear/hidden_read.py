"""读 hidden/*.npz，三档放在一起比。圆点 = 不知道是哪一桌时平均最好的一个打法。写 hidden_summary.json。"""
import json, sys
from pathlib import Path
import numpy as np
from read import nonlinear, widths
H = Path(__file__).resolve().parent; R = {}
for f in sorted((H / "hidden").glob("*.npz")):
    z = np.load(f); ru = json.loads(str(z["rules"])); h = (ru["n"] - 1) / 2; name, view = f.stem.split("__"); V = z["V"] * h; s, non, lin, fl = nonlinear(V[:5]); w = widths(z["body"][0])
    R.setdefault(name, {})[view] = dict(dist=float((z["best"] - z["blind"]).mean() * h), dist_max=float((z["best"] - z["blind"]).max() * h), share=s, non=non, lin=lin, flip=fl, width=w[0], top=w[1], hit=float(z["hit_blind"].mean()), hit_br=float(z["hit"][6:].mean()), ex=float(z["ex"].max() * h), spread=float(z["spread"].max() * h), ok=bool(z["ok"].all()), active=bool(ru["D"] > 0 and ru["target"] != "forced"))
json.dump(R, open(H / "hidden_summary.json", "w"), indent=0, default=float)
if __name__ == "__main__":
    VS = ("open", "flag", "dark"); print("规则 | 距离 明/宣/暗 | 占比 | 非线性(名) | 全宽 | 顶宽 | 打人(圆点) | 残留 宣/暗")
    for k, r in R.items():
        if sys.argv[1:] and not k.startswith(tuple(sys.argv[1:])): continue
        g = lambda x, fm: "/".join(format(r[v][x], fm) for v in VS); print(f"{k:14s}| {g('dist', '.4f')} | {g('share', '.0%')} | {g('non', '.4f')} | {g('width', '.2f')} | {g('top', '.2f')} | {g('hit', '.0%')} | {r['flag']['ex']:.3f}/{r['dark']['ex']:.3f}" + (f" | rm {r['flag_rm']['dist']:.4f}/{r['dark_rm']['dist']:.4f}" if "flag_rm" in r else ""))
