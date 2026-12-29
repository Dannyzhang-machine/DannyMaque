# DannyMaque

**四人立直麻将 AI** · [English](README.md) · [下载七个模型](https://huggingface.co/Uppermachine/DannyMaque-models) · [结果复现](reproduction/README.md) · [实验环境与超参数](reproduction/experiment-settings.md)

这个项目从真人牌谱学习出牌，再通过自对弈改进策略。五个模型同桌训练，每个模型用自己的顺位计分更新。用同一组牌山轮换座位，可以比较计分规则怎样影响它们的打法，也可以把自己的模型放进比赛。

## 复现循环赛结果

在仓库根目录运行以下命令，可以从 1,316,016 场模拟对局复算 39 个策略的平均顺位和 Elo 评分，无需下载模型、真人牌谱或使用 GPU。

~~~bash
python -m pip install -r reproduction/requirements.txt
python reproduction/analysis/tournament.py --bootstrap
~~~

[复现说明](reproduction/README.md)还列出了各张数值图的生成命令和 Lean 证明的检查方法。下文介绍的五个 v2.1 策略来自单独的联赛训练。

## 先选一个模型

| 名称 | 文件 | 训练目标 |
|---|---|---|
| Defensive 2.1 | `S3.pt` | 最重视避四 |
| Cautious 2.1 | `J3.pt` | 偏向避四 |
| Balanced 2.1 | `AVG.pt` | 优化平均顺位 |
| Active 2.1 | `J3R.pt` | 偏向争一 |
| Aggressive 2.1 | `S3R.pt` | 最重视争一 |

另外两份权重负责局面判断。Rank 1.0 根据各局开始时的点数估计最终四家顺位的 24 种排列。Situation 3.0 用自己看得到的信息估计顺位、对手听牌和放铳风险。文件位置与校验值见[模型清单](models/README.md)。

## 下载和检查

使用 Python 3.11 或 3.12。七份模型权重均可直接下载，无需登录。在仓库根目录运行以下命令。

```bash
python -m pip install -r requirements.txt
python scripts/download_models.py --group latest --verify-sha256
python scripts/check_models.py
```

最后一步用合成输入在 CPU 上依次检查七份权重，不需要 Rust、显卡或真人牌谱。想让模型真正打几场，可以按[对局示例](README.md#play-a-duplicate-match)编译引擎，以 Balanced 挑战三家 Defensive。每个牌山种子打四场，挑战者轮坐四席。示例只用于确认流程正常。

## 单机四卡并行

四卡配置面向 **4 × NVIDIA A100 SXM**。GRP 和两阶段场况训练各启动四个分布式进程。五策略联训每轮仍打 625 场，四张卡分别负责 156、156、156、157 场，并行续打和计算 PPO 梯度，再由主卡统一更新。模型文件与普通版本通用。

```bash
python scripts/run_4gpu.py check
python scripts/run_4gpu.py --dry-run league --out runs/league --target 150
```

第一条检查实际可见的显卡、卡间访问、梯度求和与参数广播。第二条只打印启动计划，单卡机器也能查看。编译、训练、微调与比赛命令见[四卡运行指南](docs/four-gpu.md)。

## 训练与研究

- 从[牌谱处理](utils/data/README.md)、[顺位预测](utils/grp/README.md)、[场况模型](utils/value/README.md)和[模仿学习](utils/policy/README.md)开始，接着做[分叉推演与多策略联合训练](train/README.md)。
- 训练需要的初始模型、中间快照和依赖见[训练顺序](docs/training.md)。[Situation 3.0](utils/vh_v3/README.md)有单独的训练和真人牌谱微调流程。
- [比赛工具](tournament/README.md)包括同牌山评估、循环赛和 [GPU 加速引擎](tournament/sp_batch/README.md)。第 35 轮和第 150 轮的比赛见[同场对照](explanation/v22_pool_elo150/README.md)。
- [实验目录](explanation/README.md)、[分析和制图脚本](reproduction/README.md)、[Lean 证明](theory/README.md)与[早期训练版本](training/README.md)保留了各阶段的研究代码。部分脚本还需要原实验的中间结果、历史权重或外部牌谱。

## 署名与许可

基于本项目开发或分享时，请注明来源并链接到 [Dannyzhang-machine / DannyMaque](https://github.com/Dannyzhang-machine/DannyMaque)。本项目的研究代码和我们自行生成并发布的实验数据（包括逐场模拟对局结果）采用 [AGPL-3.0-or-later](LICENSE)。[第三方牌谱](reproduction/record_sources.json)按原提供方的条款使用。Hugging Face 上的七份模型采用 [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/deed.zh-hans)。第三方组件保留原有许可。软件引用信息见 [CITATION.cff](CITATION.cff)。
