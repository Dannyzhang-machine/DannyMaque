"""引擎自检：精确估值 vs 蒙特卡洛；最优应对的价值 = 把它放回去估值；最优应对不差于任何策略。"""
import sys
import time

import numpy as np
import torch

from race import Race, Rules, simulate


def rand_policy(game, rng):
    x = rng.random((game.T, game.S, game.A)).astype(np.float32) ** 3
    x /= x.sum(-1, keepdims=True)
    return torch.as_tensor(x, device=game.dev).to(torch.float16)


def check(rules, games=6000, seed=0):
    t0 = time.time()
    g = Race(rules)
    rng = np.random.default_rng(seed)
    bank = torch.stack([rand_policy(g, rng) for _ in range(3)])
    seats = np.array([[0, 1, 2, 0][:g.n]])
    ex = g.evaluate(bank, seats)[0]
    pols = [bank[i].float().cpu().numpy() for i in seats[0]]
    mc = simulate(g, pols, games=games, seed=seed)
    se = 1.2 / np.sqrt(games)
    ok1 = np.all(np.abs(ex - mc) < 4 * se)
    # 最优应对
    tables = np.array([[1, 2, 0][:g.n - 1]])
    Q, V, Act = g.focal_q(bank, tables)
    br = g.onehot(Act[0])
    bank2 = torch.cat([bank, br[None]])
    vbr = g.focal_values(bank2, np.array([[3, 1, 2, 0][:g.n]]))[0]
    vothers = g.focal_values(bank2, np.array([[i, 1, 2, 0][:g.n] for i in range(3)]))
    ok2 = abs(vbr - V[0]) < 1e-3 and np.all(vothers <= V[0] + 1e-4)
    print(f"{rules.tag()}\n  exact {np.round(ex, 4)}  mc {np.round(mc, 4)}  sum {ex.sum():.2e}  ok={ok1}"
          f"\n  BR {V[0]:.4f} re-eval {vbr:.4f} others {np.round(vothers, 4)} ok={ok2}  ({time.time() - t0:.1f}s)")
    return ok1 and ok2


if __name__ == "__main__":
    allok = True
    allok &= check(Rules())
    allok &= check(Rules(D=2, c=1, qd=0.3, g=2, b=1, theta=-2))
    allok &= check(Rules(end="horizon", R=12, theta=2))
    allok &= check(Rules(n=3, N=7, D=1, theta=0))
    allok &= check(Rules(D=2, c=1, target="leader"))
    allok &= check(Rules(D=2, c=0, target="forced", theta=1))
    print("ALL OK" if allok else "FAIL")
    sys.exit(0 if allok else 1)
