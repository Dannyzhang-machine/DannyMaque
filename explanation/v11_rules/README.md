# 抽象竞速游戏

2026-12-18 的精确求解器，[v15](../v15_body/README.md) 和 [v17](../v17_nonlinear/README.md) 都在用。规则说明见 [race.py](race.py) 开头。理论已移到 [theory](../../theory/README.md)。

- `race.py` 游戏与倒推，`spe.py` 精确均衡，`sweep.py` 51 个规则，`shape11.py` 策略群体，`selftest.py` 自检。
- `harm.py` 算自己亏一点时最多能让别人亏多少，`harm_check.py` 独立核对。
- `kuhn.py`、`kuhn_lp.py` 是扑克，用来看暗牌。
- `results/` 是原始输出，全部保留。

其余脚本和旧结论在 `docs/history/theory_before_20261223.zip`。其中"有些规则学不到顶端"、0.44 分界和搭便车解释早已撤回，不要再用。
