# 统一 κ 估计量

- `fit(M, idx)` 按 k3.py 对非对角有序对拟合零和评分向量，返回残差 RMS 和最大绝对残差，保留矩阵前面的批维。
- `wall_weights(n_walls, boot, seed)` 按 bounds.py 生成各格子共用的多项牌山权重。
- `wall_matrices(V, weights)` 接受形状为（策略，对手，牌山）的均值，返回观测矩阵 M 和配对重采样矩阵 B。
- `summarize(M, B, idx)` 返回 κ、基于 B−M 的 p 值和噪声修正、非对角交互占比、单评分 R²、评分及极差。评分顺序与 idx 相同。
- `hodge_cycle_share(M, idx)` 沿用 v2/report.py 的反对称流循环能量占比，零能量取 0；支持批维。
- 占比的 95% 区间取 B 的 2.5% 和 97.5% 分位数，上界取 97.5% 分位数。非对角总离差为零时交互占比约定为 0。
