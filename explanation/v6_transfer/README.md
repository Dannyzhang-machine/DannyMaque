# 麻将配对实验与复算

设计和统计口径 (`../../docs/reports/20261214-transfer/plan.md`) · 实验归档 (`../../docs/reports/20261214-transfer/`)

本目录是独立的增量实验。保留旧模型、旧队列和旧结果原样。只复算已归档的数字时，在项目根目录运行以下命令，依赖 Python 和 NumPy。

```powershell
python -B explanation/v6_transfer/reader_report.py
python -B explanation/v6_transfer/scoring.py
python -B explanation/v6_transfer/results.py
python -B explanation/v6_transfer/verify.py
```

`reader_report.py` 使用每场按目标分组的计数，给出四组选择变化、完整决策间距、样本交集和配对区间。`scoring.py` 在原有对局上比较固定策略的计分和留出选择收益。`results.py` 读取两个节点的正式数据、原始阵容表和旧比赛摘要，输出锦标赛拆分、分叉策略替换与挑战者的额外收益。`verify.py` 从原始座位和终局点数独立检查配对、汇总方向及数据覆盖。

## 数据与运行环境

- `jobs.py` 规定全部 1,736 个区块的编号、阵容、座次顺序和种子域。每块 25 个牌山，四轮座。原有 48 个混合阵容来自 `../v5_h_overnight/lineups.json`。
- `arena.py` 复用 v5 的模型路径、GPU 推理引擎和 Rust 牌局引擎。通过 `Table.play` 获取逐座次终局点数和顺位。按同一机器上的旧比赛检验只回传动作、CUDA Graph 固定批量 32、异步输入复制、BF16 传输和高向听 GPU 牌效特征。保留原先的贪心动作和座次。
- `worker.py` 对已完成的文件跳过，对未完成的区块加独占锁，写入完成后原子替换。中断可重新按相同任务区间启动。修改种子、权重、规则或策略列表应使用新的结果目录。日志与结果位于服务器项目 `explanation/v6_transfer/logs/` 和 `parts/`。
- `launch.py` 按本次实验室两台机器的硬件编号限制 GPU。共享节点只用 1 号卡以及 CPU 3–13，并对工作进程设置 nice +8。共享节点使用对应旧引擎的 Python 3.13，当前默认环境里的 Python 3.14 与该扩展不兼容。`advance.py` 在区块结束后交接，`boost.py` 与 `tailq.py` 是本轮私有节点上的辅助队列。`audit.py` 用于检查 GPU 特征与硬件差异。所有队列脚本只用于指定机器的本次调度。
- `prior.py` 在双 4080 节点从 D1/F1、F2/H4 和 2026-11-24 六策略锦标赛提取 `prior.npz`。`reader_ablation.py` 以原 C2 的筛选和计算次序回放，逐场对齐两端旧计数，导出 `reader.npz`。数据中不包含原始牌谱或玩家账户。
- `health.py` 打印节点进度、温度和近期吞吐量。`pack.py node70` 和 `pack.py node25` 分别在对应机器校验并打包，记录逐区块的座位结果、运行组、耗时和设备。区块一旦封存，合并分析程序会要求每个预定区块恰好出现一次。
- 目标对局与对照对局在每台设备所在节点都按 1 比 1 平衡分配，先在机器内做配对，再用同样权重合并。跨硬件重跑可能得到不同的动作，不能以不同机器上个别牌山的逐场一致性为前提。

## 常见口径

名次从 0 开始编码，文章中报告的平均顺位加 1。顺位改善是原策略顺位减去替换后顺位。每个牌山的四轮座是一个抽样单位。在同一桌同时出现的顺位差，与固定另三家分别替换主角的顺位差单独报告。按桌选择的留出收益仅针对事先给定的两个策略。
