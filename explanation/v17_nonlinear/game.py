"""在 v11 的竞速游戏上加一个连续旋钮 ph：接触别人的那一下以概率 ph 得手，不得手就什么都不发生（代价也不付）。
并把对称均衡改为一次倒推求出。每个时刻只有一个人行动，策略表的每一层只由它之后的局面决定，所以不必反复迭代。"""
import dataclasses, sys
from dataclasses import dataclass
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "v11_rules"))
from race import Race, Rules

TH = [0., -3., -1.5, 1.5, 3.]


@dataclass
class Rules2(Rules):
    ph: float = 1.0
    rev: bool = False      # True：打平时先选上家（只对任选一家打有用）


class Race2(Race):
    def _build_outcomes(self):
        super()._build_outcomes()
        ru = self.ru
        if ru.D <= 0: return
        hit = self.outcomes
        if ru.target == "forced":
            self.ru = dataclasses.replace(ru, D=0); super()._build_outcomes(); miss = self.outcomes; self.ru = ru
            self.outcomes = [[[(p * ru.ph, a, b) for p, a, b in h] + [(p * (1 - ru.ph), a, b) for p, a, b in m]
                              for h, m in zip(hs, ms)] for hs, ms in zip(hit, miss)]
            return
        stay = self._apply(self.P, np.zeros((self.S, self.n), int))
        out = []
        for hs in hit:
            atk = [[(p * ru.ph, a, b) for p, a, b in h] + [(1 - ru.ph, *stay)] for h in hs[2:]]
            out.append(hs[:2] + (atk[::-1] if ru.rev else atk))
        self.outcomes = out


@torch.no_grad()
def equilibrium(g, tol=1e-12):
    """返回动作表 (T,S)。并列（差不超过 tol）时取编号最小的动作。双精度。"""
    f64 = dict(device=g.dev, dtype=torch.float64)
    ext = torch.as_tensor(g.Urank, **f64).repeat(2, 1)[None].clone()
    act = torch.zeros((g.T, g.S), dtype=torch.int8, device=g.dev)
    for t in range(g.T - 1, -1, -1):
        s = t % g.n
        q = torch.stack(g._step_values(ext, s), 2)[0]                     # (S,A,n)
        own = q[:, :, s]
        a = (own >= own.max(1, keepdim=True).values - tol).to(torch.int8).argmax(1)
        act[g.T - t - 1, g.relidx_t[s]] = a.to(torch.int8)
        ext[0, :g.S] = torch.gather(q, 1, a[:, None, None].expand(g.S, 1, g.n))[:, 0]
    return act
