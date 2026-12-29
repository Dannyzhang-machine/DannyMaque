# data：给 v3_rules 用的只读输入副本

- `D1_all.npz`：`paper/data_summaries/20261129_v2/D1/parts/` 全部 2,000 个区块合并（2026-12-05 打包）。数组形状 `(base=10, opp=10, wall=200, rotation=4, seat=4)`；`names` 是策略顺序（同 D1/summary.json），`seeds` 是牌山种子 2026112900..+199。字段 scores / ranks（0=一位）/ saint3 / hands / style(+style_keys)。焦点值 = `a[i,j,:,r,r]`。
- `bounds_summary.json`、`k3.py`、`bounds.py`：`20261204_bounds` 的统一 κ 估计量与数字（回归检验用）。
- `D2_summary.json`：已有的游戏比较（掷骰、石头剪刀布）。
上面列的是原实验输入，需单独准备。
