# D1 牌山复算

在 `.` 下用 PowerShell 运行。三个入口均设 `OMP_NUM_THREADS=4`、`MKL_NUM_THREADS=4`、`OPENBLAS_NUM_THREADS=4`，使用本地 CPU。

```powershell
$py = 'python'
& $py -B explanation/v3_rules/reanalysis/d1_data.py
& $py -B explanation/v3_rules/reanalysis/e1_scoring.py
& $py -B explanation/v3_rules/reanalysis/e2_luck.py
```

默认输入为 `explanation/v3_rules/data/D1_all.npz`。三个入口均可加 `--d1 paper/data_summaries/20261129_v2/D1` 读取原区块目录。回归参照始终读取 `explanation/v3_rules/data/bounds_summary.json`。

|脚本|工作|本次耗时（秒）|
|---|---|---:|
|d1_data.py|核对牌山、名次和形状，再以 10,000 次配对重采样检验三个子集的 κ 和两组 p_rms|0.30|
|e1_scoring.py|八种规则按桌中心化和全样本非对角标准差归一化，10,000 次配对重采样|2.56|
|e2_luck.py|十种组长各用 20 个划分，2,000 次配对牌山重采样，分别拟合线性和 probit 矩阵|7.13|

`reporting.py` 提供输出路径、绘图和 it240 行列统计。两项结果均写入 `paper/data_summaries/20261204_rules_games/` 下的 `E1_scoring/` 和 `E2_luck/`，包含 summary.json、table.md、PNG 和 README.md；主目录不可写时改写 `explanation/v3_rules/results_local/` 的同名目录。

E2 主表在 k=1 沿用 D1 的原始顺位，同分按点数平均名次的 k=1 完整对照见 `k1_tie_audit.midrank`。k>1 按组内合计点数排名，同分取平均。独立用四座点数求和及 scipy.stats.rankdata 核对了全部 20 个划分的观测矩阵。
