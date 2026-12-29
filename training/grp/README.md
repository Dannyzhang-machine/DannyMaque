# GRP：半庄顺位预测（大局观模型）

> **已定版**：`models/grp/grp_v1_20261013.pt`，test perm_nll 2.4494（复现的 Mortal GRP 结构 2.4529）。

GRP 读取**每局开始时的点数局面**（场次、本场、供托、四家点数），预测这个半庄最后四家名次的 24 种排列概率。它不看手牌和牌河。局内场况由场况模型 V_g / V_h 负责（[training/value](../value/README.md)）。

它是整套系统的“点数 → 顺位价值”换算表。同样赢 8000 点，在东一局和在南四局落后 7000 时的价值完全不同。GRP 把每局开始的局面换算成期望顺位效用 Φ：

- 场况模型以本局开始时 GRP 的输出为先验，局终标签是下一局开始时 GRP 的分布（最后一局为真实名次）；
- 强化学习里每局的信号总量是 `Φ(下一局开始) − Φ(本局开始)`，最后一局用真实效用 U 代替，所以整场之和为 `U − Φ(东1)`。这与 Mortal 用 GRP 算每局奖励的方式相同。

效用 `u = (3, 1, -1, -3) / 3` 对应一至四位（`mjgrp/model.py` 的 `UTILITY_BY_RANK`）。之后按雀魂雀圣结算换效用时，GRP 输出的 24 排列分布本身可以复用，但训练里的效用 MSE 辅助损失用了这组数值，干净的做法是连 GRP 一起重训。设计依据见 v2 方案第 6 节 (`../../docs/design/mahjong-ai-technical-plan-v2.md`)。

## 模型

| 配置 | 结构 | 参数量 | 用途 |
|---|---|---|---|
| `configs/grp_transformer.json` | 因果 Transformer 3 层、宽 128、4 头，RMSNorm + RoPE + SwiGLU | 612,888 | 主线 |
| `configs/grp_mlp.json` | 3 个前馈块，只看当前一局 | 415,896 | 对照：检验历史是否有用 |
| `configs/grp_transformer_wide.json` | 4 层、宽 256、8 头 | 3,233,304 | 对照：检验是否欠拟合 |

- **输入**：每局一个 token，由 7 个整数组成。模型内部派生出 33 维特征：点数偏差、两两点差、当前名次（同点按座位）、庄家、本场、供托。另外加入场次嵌入和平台嵌入（天凤 / 雀魂）。派生特征在模型里计算，训练和推理共用同一份代码。
- **因果性**：第 t 局的预测只能看到第 0..t 局。单元测试会检查改动未来的局不影响过去的输出。
- **输出**：24 种排列的 logits，由此精确推出每家的一至四位概率与期望效用。不用四个独立输出头，因为那样可能出现“四家都 60% 一位”这种自相矛盾的结果。
- **损失**：`CE(真实排列) + 1.0 × MSE(期望效用, 真实效用)`。同一半庄的各局按 1/局数 加权，每个半庄总权重为 1。
- **校准**：训练后在独立的 `valid_calib` 上拟合一个温度，存进模型。

## 数据

`python -m mjgrp.preprocess` 用 sources.json 中 5 个有效归档的 SHA256 校验原始文件，然后并行抽取边界。2026-10-12 本机全量结果：

| 项目 | 数值 |
|---|---|
| 保留半庄 | 906,115（局边界 9,573,168 个，单场最多 < 64 局） |
| 拒收 | 1,487（1,470 场点数不连续，主要是缺 `reach_accepted`；17 场结算不守恒） |
| 去重 | 0 场内容重复（去掉昵称后的内容哈希） |
| 与 libriichi（Mortal 的 Rust 实现）逐场对拍 | 906,115 场的边界特征、名次、终局点数全部一致 |
| 耗时 | 92 秒（20 进程） |
| 输出 | `data/grp_v1.npz` 82.8 MB + `data/grp_v1.manifest.json` |

划分按时间留出，在每个平台内分别进行：

| 划分 | 天凤 | 雀魂 | 用途 |
|---|---|---|---|
| train | 337,496 场（2024-01-01 ～ 2025-11-13） | 478,007 场（2023-01-01 ～ 2024-10-22） | 训练 |
| valid_select | 9,332 场 | 13,262 场 | 早停与选型 |
| valid_calib | 9,418 场 | 13,294 场 | 温度校准 |
| test | 18,750 场（2025-12-19 ～ 2026-01-23） | 26,556 场（2024-11-24 ～ 2024-12-31） | 设计冻结后才看 |

`data/grp_v1.npz`（83 MB）和 manifest 直接放在 git 里，`git clone` 后就能训练，不需要单独下载数据。

6.6 GB 原始牌谱不进仓库。训练 GRP 用不到它们，后续模型需要时，在服务器上直接从 HuggingFace 下载：

```bash
cd training/data
HF_ENDPOINT=https://hf-mirror.com python3 scripts/download_data.py   # 国内服务器用镜像；不设则直连 huggingface.co
```

脚本固定数据版本，下载后逐个核对 SHA256，支持断点续传。下载完成后可以用 `python -m mjgrp.preprocess --verify-sha256` 重新生成 GRP 数据。生成的内容一致，但压缩文件哈希可能不同，manifest 会记录新的哈希。

## 在服务器上训练

环境：Ubuntu 24.04，NVIDIA GPU（默认只用 1 张），Python ≥ 3.10，PyTorch ≥ 2.4（带 CUDA）。

```bash
git clone https://github.com/Dannyzhang-machine/DannyMaque.git
cd DannyMaque/training/grp
python3 -m pip install -r requirements.txt     # 已有带 CUDA 的 torch 时，只会补装 numpy / zstandard
bash scripts/start_nohup.sh                    # 用 nohup 在后台跑完整流程，断开 SSH 不影响
tail -f runs/train_server.log                  # 看进度（Ctrl+C 只退出查看，不影响训练）
```

| 命令 | 作用 |
|---|---|
| `bash scripts/start_nohup.sh` | 后台启动全流程，PID 写入 `runs/train_server.pid`；已有训练在跑时拒绝重复启动 |
| `tail -f runs/train_server.log` | 总日志，每一步带时间戳 |
| `tail -n 3 runs/grp_transformer/metrics.jsonl` | 主线每个 epoch 的验证集指标 |
| `watch -n 2 nvidia-smi` | 看各卡占用 |
| `bash scripts/stop.sh` | 停掉整个进程组（含 torchrun 的各卡进程）；再次 `start_nohup.sh` 会从 `last.pt` 续训 |
| `bash scripts/evaluate_runs.sh` | 单独重新评估、汇总、导出、打包（训练流程最后会自动执行） |
| `NPROC=2 bash scripts/start_nohup.sh` | 主线改用 2 卡数据并行（一般不需要） |

`train_server.sh` 的步骤（任何一步失败都会停下，日志里写明原因）：

| 步骤 | 内容 | 成功标志 |
|---|---|---|
| 1 | 检查 GPU、bf16 支持和数据 SHA256 | “数据校验通过：906115 场” |
| 2 | 自动配置预览 | 打印每卡批量、学习率等 |
| 3 | 单元测试 | `OK (skipped=1)` |
| 4 | 小样本跑通测试：40 步 | 打印“完成。最佳 valid perm_nll …” |
| 5 | 主线：单卡训练，最多 40 个 epoch，验证集连续 6 个 epoch 不改善就提前停止 | `runs/grp_transformer/best.pt` |
| 6 | 对照训练：有两张卡时 MLP 和加宽版各占一张并行，否则依次跑 | 两个 `best.pt` |
| 7 | `evaluate_runs.sh`：温度校准 → valid_select 评估 → `runs/summary.md` 对比表 → 导出最佳模型到 `models/grp/grp_v2.pt`（第一版 `grp_v1_20261013` 已定版，不会被覆盖） → 打包 `grp_results_<时间>.tgz` | 日志最后一行“全部完成” |

**自动配置**（`mjgrp/autotune.py`，训练开始时自动执行，也可以单独运行 `python -m mjgrp.autotune` 预览）：

- 卡数：默认 1 张。GRP 只有 0.6M 参数，单卡一个 epoch 只要十几秒，多卡数据并行的通信开销得不偿失；有第二张卡时用它并行跑对照。需要多卡时设 `NPROC=2`。
- 精度：GPU 支持 bf16 就用 bf16，否则用 fp32。
- 每卡批量：用最长的半庄实测每个半庄占多少显存，按显存的 80% 算出上限；再受收敛上限约束：全局批量不超过 8192，每个 epoch 至少 100 步。
- 学习率：按 `1e-3 × sqrt(全局批量/1024)` 计算，上限 3e-3。
- 预热：总步数的 3%。
- CPU 线程：可用核数 ÷ 卡数。

GRP 每个半庄只占约 0.9 MB 显存（笔记本 RTX 5080 实测），一张 16 GB 卡就能放下约 1.4 万个半庄。批量实际受收敛上限约束，而不是显存。批量再大，一个 epoch 只剩几步，模型反而训不好。想改变上限，可以加 `--set train.global_batch_cap=16384`；配置里写具体数值时，自动配置不会覆盖。决策过程写在 `runs/<名称>/run_meta.json` 的 `autotune` 字段里。

中断后重新执行同一脚本即可：训练会从 `last.pt` 续训，最多损失一个 epoch（一个 epoch 约十几秒）。

**本机实测速度参考**（RTX 5080 Laptop，单卡）：约 9 万半庄/秒，一个 epoch 约 9 秒。服务器单卡训练主线预计几分钟到十几分钟（含对照与评估约半小时内）。

**常见问题**
- `torchrun` 卡在初始化：确认两张卡都可见（`nvidia-smi`），或设置 `NCCL_P2P_DISABLE=1` 后重试。
- 显存：整个数据集约 140 MB 放在每张卡上，模型很小，16 GB 卡绰绰有余。
- 只有一张卡：`NPROC=1 bash scripts/train_server.sh`，第 6 步的第二个对照需要手动改用 GPU 0。

训练完成后，`training/grp/grp_results_<时间>.tgz` 里有对比表、所有评估报告、日志、各训练的 `best.pt` 和导出的 `models/grp/grp_v2.*`。同学有仓库写权限时，可以直接 `git add models/grp && git commit && git push`；否则把 tgz 发回来。

## 指标怎么看

`eval_valid_select.json` 里的主要指标（越小越好）：

| 指标 | 含义 | 参照 |
|---|---|---|
| `perm_nll` | 真实最终排列的负对数似然，每半庄权重为 1 | 均匀猜测 ln24 = 3.178 |
| `rank_nll` | 每家名次的负对数似然 | 均匀 ln4 = 1.386 |
| `rank_ece` | 名次概率的校准误差：预测 30% 的情况实际是否约 30% | 越接近 0 越好 |
| `utility_mse` | 期望效用的均方误差 | 恒猜 0 为 0.556 |
| `by_round` | 按东场 / 南1–3 / 南4 / 西入分层的 NLL | 南4 应明显低于东场 |
| `boundary_cases` | 固定局面（如南4领先 300 点）的名次概率 | 人工检查是否合理 |

GRP 的上限受运气限制，东一局几乎只能猜接近均匀的分布，这是正常的。要比较的是三种结构之间的差距，以及校准是否良好。

## 打包进仓库

`evaluate_runs.sh` 会自动选择 valid_select 上 perm_nll 最小的训练；与主线差距小于 0.002 时选主线。选中的模型导出到仓库的 `models/grp/`。手动导出：

```bash
python -m mjgrp.export --run runs/grp_transformer --name grp_v2
```

导出会写出 `models/grp/<name>.pt`（约 2.5 MB，包含权重、结构、校准温度和数据哈希）以及 `<name>.json`（配置、指标、边界局面）。已定版的第一版是 `grp_v1_20261013`，见 models/grp/README.md。读取方法：

```python
from mjgrp.predict import GRPPredictor
grp = GRPPredictor.load("models/grp/grp_v1_20261013.pt")
out = grp.predict_events(mjai_events, platform="majsoul")   # 或 predict_boundaries(...)
out["expected_utility"][-1]   # 最近一局开始时四家的 Φ
```

## 本地开发

```bash
python -m unittest discover -s tests                      # 16 项测试（真实数据对拍需 GRP_REAL_DATA_TEST=1）
python -m mjgrp.train --config configs/grp_transformer.json --out-dir runs/_small \
    --set train.epochs=1 train.batch_games=128 --max-steps 20 --limit-train-games 3000   # 小样本跑通测试
```

笔记本只跑小样本跑通测试，不跑完整训练（2026-10-12 本机完整训练时出现过 NVIDIA 驱动超时和蓝屏）。

## 代码结构

| 文件 | 内容 |
|---|---|
| `mjgrp/extract.py` | 从 MJAI 牌谱抽取边界与名次，校验点数守恒和连续性 |
| `mjgrp/preprocess.py` | 并行扫描归档、去重、时间划分，写出 npz 与 manifest |
| `mjgrp/dataset.py` | 把数据整个装进显存，按半庄取批 |
| `mjgrp/model.py` | 特征层、Transformer / MLP、24 排列表与损失 |
| `mjgrp/autotune.py` | 探测 CPU/GPU，按实测显存自动决定批量、学习率、精度 |
| `mjgrp/train.py` | 训练（单卡 / torchrun 多卡 DDP、断点续训、早停） |
| `mjgrp/evaluate.py` | 指标、分层、可靠性曲线、温度校准、边界局面 |
| `mjgrp/report.py` | 汇总各训练、生成 `runs/summary.md`、选出最佳 |
| `mjgrp/export.py` | 导出到 `models/grp/` |
| `scripts/start_nohup.sh` / `stop.sh` | nohup 后台启动 / 停止整个进程组 |
| `scripts/train_server.sh` | 服务器全流程 |
| `scripts/evaluate_runs.sh` | 评估、汇总、导出、打包 |
| `mjgrp/predict.py` | 推理接口 |

**为什么用 Python 而不是 Rust**：GRP 只需对全部牌谱做一次预处理，用前缀判断跳过 99% 的事件行后，20 进程 92 秒就能完成。训练时数据整个放在显存里，没有数据加载瓶颈。后续需要逐个决策点编码的场况模型和出牌模型，编码量大几个数量级，才需要放到 Rust 里实现。
