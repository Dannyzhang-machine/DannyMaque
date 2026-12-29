# 场况模型

GRP 只看每局开始时的点数，管"局与局之间"；场况模型管"局内每一手"，把每局的顺位价值变化 ΔΦ 分摊到这一局的每个决策点。分两步：

| 步骤 | 模型 | 看什么 | 训练目标 | 定版 |
|---|---|---|---|---|
| 1 | 全局模型 V_g | 自己的信息 + 三家手牌（特权观测） | TD(λ)，局终用 GRP 自举 | `vg_v2_20261015`：局终 KL 0.2740（GRP 0.3077） |
| 2 | 自身视角模型 V_h / Q_h | 只看自己能看到的信息 | 冻结 V_g 的输出 | `vh_v2_20261016`：局终 KL 0.2886 |

两个模型在强化学习里是 critic 的起点，并会在自对弈牌谱上在线重训（[training/selfplay](../selfplay/README.md)）。完整指标、消融和 SHA256 见 models/value/README.md。

## v1 为什么失败（2026-10-13，已废弃）

v1 只用自身视角，直接拟合"半庄最终名次"，valid 上**比只看局开始点数的 GRP 还差**（perm NLL 2.4591 对 2.4475），各巡目成绩完全一样，说明没学到局内信息：

1. **在背答案**：每场牌局采 64 个样本，标签全是同一个最终名次；每个样本复用 2–4 次，混合缓冲区只装得下约 512 场。四家点数几乎能认出是哪一场。B0 训练到 0.14 epoch 时 train NLL 1.79，valid 却升到 2.97。
2. **目标太远、噪声太大**：东1局时离半庄结束还有十来局。
3. **没有站在 GRP 上**：点数到名次的映射要从观测里重新学一遍。

v1 的训练、评估与导出代码已删除（2026-10-25），需要时从提交 `74ca58d` 取回 `mjvalue/train.py`、`evaluate.py`、`report.py`、`export.py`、`predict.py`、`configs/value_b*.json`、`scripts/train_server.sh`、`scripts/evaluate_runs.sh`。

## 第一步：全局模型 V_g

| | v1 | V_g |
|---|---|---|
| 输入 | 自己的 v4 观测 + 本局事件 | 同左，**加三家手牌、赤宝、向听、听牌、振听**（特权观测 51 行，与 Mortal `GameplayLoader(oracle=True)` 的前 51 行逐元素一致；**不含牌山顺序、岭上牌、里宝牌**）+ 局况 10 维（局序、本场、供托、四家点数、亲家） |
| 输出 | 24 种排列 | 24 种排列 = **本局开始时 GRP 的对数概率 + 修正量**（修正量零初始化，第一步就等于 GRP）；Q(s, a) 用同一个先验 |
| 目标 | 半庄最终名次 | **TD(λ)**：局终标签 = GRP(下一局开始)，最后一局为真实名次；局内 y_t = (1−λ)·P̄(s_{t+1}) + λ·y_{t+1}，P̄ 来自 EMA 目标网络 |
| 采样 | 每场每座位 16 个点，复用 2–4 次 | **轨迹模式**：每场抽 2 局 × 2 个座位，保留整条轨迹；以轨迹为单位混合，**每条只用一次** |
| 选模型 | 最终名次 NLL | valid 上对局终标签的 KL（`end_kl_v`），同时监控 train/valid 差距 |

**为什么不看牌山**：看到牌山，摸牌就不再是随机事件，配牌之后整局几乎确定，运气与实力就分不开了。

**结果**：λ 扫描 0.5 / 0.8 / 0.95 差别很小，选 0.8。主训练在 2.58 epoch 时提前停止。12 巡以后局终 KL 比 GRP 低 19.4%；相邻决策点漂移 +0.0017（鞅检验，接近 0）；放铳弃牌 Q−V = −0.0997。两个事件注意力门训练后只有约 0.001，强制置零后 KL 小数点后 5 位不变，也就是 V_g 没有用到事件序列。

## 第二步：自身视角模型 V_h / Q_h

| | 输入 | 目标 |
|---|---|---|
| V_h(h) | 自己的信息 h | V_g(s) 的排列分布 |
| Q_h(h, a) | h + 人类实际动作 a | Q_g(s, a) 的排列分布 |

用 h 回归 V_g(s)，学到的是 E[V_g(s) | h]，所以下面两项在给定 h 时期望为 0：
- **信息运气** = U(V_g) − U(V_h)：对手手牌比"我能推断的"好还是坏；
- **自身视角优势** = U(Q_h) − U(V_h)：这一手比这个局面下的平均选择好多少。

**辅助损失：猜对手手牌**（"猜牌头"）。从逐牌特征预测三家每种牌的张数（0..4）和听牌，从全局向量预测三家是否听牌。标签就是特权观测，推理时不需要。权重 `loss_weights.belief`，默认 0.5。

**结构**：B1，事件 Transformer 4 层，融合门初值 0.1（`fuse_gate_init`，让事件分支从第一步就有梯度）。

**结果**：KL(V_g‖V_h) 0.0124；信息运气 rms 0.042、均值 ≈ 0；放铳弃牌的自身视角优势 −0.011（V_g 下 −0.10，放铳损失大部分属于信息运气）。消融（各 1 epoch）：去掉事件分支 KL 0.0129，与主模型相差不大，主模型的融合门从 0.1 降到 0.042，所以事件序列基本没用到；去掉猜牌头 KL 0.0130，但放铳弃牌的优势从 −0.011 变成 −0.006，对危险牌的识别变弱，所以保留。

**注意**：只用冻结 Q_h 的优势做奖励会被策略钻空子（π₀ 的 `awbc_gh` 变体比普通模仿差 0.036 名次，见 [training/policy](../policy/README.md)）。

## 输入：与软件里的 Mortal 完全相同

| 输入 | 内容 | 来源 |
|---|---|---|
| 观测 | libriichi v4 `(1012, 34)`，含单人期望值表（SP） | Mortal 的 `PlayerState::encode_obs(4, at_kan_select)` |
| 合法掩码 | 46 维 | 同上 |
| 特权观测（仅 V_g） | 51 行 | Mortal `encode_oracle_obs` 的前 51 行 |
| 局况（v2） | 10 维 | 本局开始时的局序、本场、供托、点数、亲家 |
| 事件 token（仅 B1） | 本局玩家视角事件，每个 8 个字段：类型、相对行动者、牌、手切/摸切、三张消耗牌、相对目标；以 BOS 开头 | 本目录 Rust 扩展；他家摸牌只记"有一次摸牌"，牌为"未知" |

决策点与动作标签的判定逐行沿用 Mortal `libriichi::dataset::gameplay`：同样的 46 维动作空间、杠选牌二段决策，以及"只有确实主动放弃鸣牌或荣和才记 pass"的规则。本机对拍天凤 40 场、雀魂 40 场，共 51,209 个决策点，观测、掩码、动作和局编号与软件自带 `libriichi.pyd` 的 `GameplayLoader` 逐个一致（f16 传输误差 < 2e-3）。单元测试保留了这项对拍（仅 Windows 本机有 pyd 时运行）。

Rust 扩展依赖 Mortal 上游的 libriichi，固定在提交 `0cff2b52`，与 `Mortal` 是同一版本。

## 模型结构

| 配置 | 结构 | 用途 |
|---|---|---|
| `vg_b1.json` | B1 + 特权观测 + 局况 + GRP 先验，15,201,349 参数 | V_g |
| `sv_b1.json` | B1 + 局况 + GRP 先验 + 猜牌头，15,260,252 参数 | V_h 主模型 |
| `sv_b0.json` / `sv_b1_nobelief.json` | 去掉事件分支 / 去掉猜牌头 | 消融 |

- **B0**：1×1 卷积压缩 + 16 个预激活残差块（宽 256，GroupNorm + SiLU + SE）。卷积分花色：三门数牌共享 1×3 卷积、各自填充，字牌逐点。
- **B1**：B0 + 事件分支：4 层因果 Transformer（宽 256、8 头，RMSNorm + RoPE + SwiGLU）。34 张牌 + 全局向量作为 query，经 2 层交叉注意力读取事件历史，门控残差融合。
- **V 头**：24 排列 logits 及辅助输出（ΔΦ、本局结果 7 类、点数变化）。**Q 头**：动作嵌入（46 个普通决策 + 34 个杠选牌）+ 该动作对应牌的逐牌特征 + 共享局面向量，输出 24 排列 logits、放铳 logit 和自己的 ΔΦ。训练时只监督人类实际选的动作；推理时一次算出全部合法动作。
- 训练后在 `valid_calib` 上为 V、Q 各拟合一个温度。

两个定版模型都是 B1，但消融说明事件分支几乎没用。以后重训（例如雀圣结算版）可以考虑直接用 B0，CPU 编码和训练都更省。

## 标签

| 标签 | 含义 |
|---|---|
| 局终标签（v2 主目标） | 下一局开始时 GRP 的 24 排列分布；最后一局为真实名次 |
| `perm` | 半庄最终四家名次的 24 种排列，相对座位（0=自己） |
| `dphi[4]` | 本局 ΔΦ = Φ(下一局开始) − Φ(本局开始)；最后一局用真实效用，所以各局之和等于 U − Φ(东1)（单元测试检查这个恒等式） |
| `outcome` | 本局结果 7 类（自己视角）：和了 / 放铳 / 被自摸 / 旁观他家荣和 / 流局得点 / 流局失点 / 流局无变化 |
| `dscore[4]` | 本局点数变化（含立直棒），单位万点 |
| `deal_in` | 自己这一手弃牌/加杠后，当前窗口是否立即被荣和（含抢杠）；其他动作屏蔽 |

GRP 在整个训练期间冻结，所用版本的 SHA256 记在 manifest 和每个 checkpoint 里。**换效用（例如雀圣结算）或换 GRP 后，要重新生成 `labels_v2.npz` 并从 V_g 开始重训。**

## 数据管线

6 亿个决策点每个都有约 34 KB 的观测，无法全部存盘。磁盘上只存牌谱，训练时由 Rust 多线程回放并编码：

1. **预处理**（`mjvalue.preprocess`，一次性）
   - 沿用 GRP 的去重与时间划分（同一个 `grp_v1.npz`），所以 GRP 从没见过场况模型的验证和测试牌局。
   - 每场牌谱去掉昵称后单独 zstd 压缩，按划分首尾相接写入 `data/games_<split>.bin`，附带可随机读取的索引。
   - 用冻结的 GRP 计算全部局边界的排列概率，写入 `data/labels_v2.npz`（约 0.6 GB）。
2. **样本流**（`mjvalue_rs.Stream`）：每个线程取一场牌局，四个座位分别完整回放。v2 用轨迹模式，以整条轨迹为单位进入混合缓冲区，每条只用一次；以 numpy 数组移交给 Python，后台线程异步拷贝到 GPU。

v4 观测的 SP 表很贵（本机每核约 600 样本/秒），服务器上 CPU 是瓶颈。日志每 100 步打印"等数据"占比。v2 不复用样本：复用加上同场同标签的样本，正是 v1 背答案的原因，**不要为了提速把复用加回去**。

## 在服务器上训练

前提：`training/value/data/` 已有预处理结果；没有时先运行 `python3 -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --out data`（需要原始牌谱，见 [training/data](../data/README.md)）。

```bash
cd training/value
bash scripts/start_nohup.sh vg      # 第一步 V_g
bash scripts/start_nohup.sh sv      # 第二步 V_h，脚本开头检查 V_g 是否达标
tail -f runs/train_vg_server.log    # 或 runs/train_sv_server.log
```

| 流程 | 步骤 |
|---|---|
| `train_vg_server.sh` | 检查 GPU 与磁盘 → 重建 Rust 扩展 → 生成 `labels_v2.npz` → 单元测试 → 40 步跑通 → λ 扫描（各 1 epoch）→ 按局终 KL 选 λ，主训练最多 6 epoch（连续 6 次评估无改善提前停止）→ 汇总 `runs/vg_summary.md`，打包 `vg_results_<时间>.tgz` |
| `train_sv_server.sh` | 环境与 Rust 扩展 → **检查 V_g**（`runs/vg_main/DONE`；局终 KL 比 GRP 低至少 1%，巡目 12+ 更低，valid−train < 0.02，相邻漂移 < 0.005）→ 测试与跑通 → 主训练 `runs/sv_main` 4 epoch → 消融各 1 epoch → 汇总打包 `sv_results_<时间>.tgz` |

| 命令 / 变量 | 作用 |
|---|---|
| `bash scripts/stop.sh` | 停止；再次 `start_nohup.sh` 会跳过已完成步骤，并从 `last.pt` 续训 |
| `SKIP_SWEEP=1 LAMBDA=0.8` | V_g 跳过扫描，直接用指定 λ |
| `NPROC=1` | 只用一张卡 |
| `TEACHER`、`MAIN_EPOCHS`、`SKIP_ABLATION=1` | V_h 的老师路径（默认 `runs/vg_main/best.pt`）、主训练轮数、跳过消融 |
| `FORCE=1` | 跳过 V_g 达标检查，只在仓库主人确认后使用 |

耗时参考（2 张 3090 Ti）：V_g 一个 epoch 约 2 小时，全流程约 20 小时；V_h 约 15 小时。实际以日志里的"样本/秒"为准。

**交回结果**：把 `*_results_<时间>.tgz` 发回给仓库主人，或推到自己的分支后开 PR。不要推 main，不要提交 `data/`、`runs/` 和编译产物；需要改代码时单独开 PR 并附日志。

**常见问题**
- Rust 或 crates 下载慢：设 `RUSTUP_DIST_SERVER=https://rsproxy.cn`，并在 `~/.cargo/config.toml` 写入：
  ```toml
  [source.crates-io]
  replace-with = "rsproxy-sparse"
  [source.rsproxy-sparse]
  registry = "sparse+https://rsproxy.cn/index/"
  [net]
  git-fetch-with-cli = true
  ```
- 拉取 libriichi（GitHub 上的 Mortal 仓库）失败：确认 `git clone https://github.com/Equim-chan/Mortal` 能用；`git-fetch-with-cli = true` 会让 cargo 使用系统 git 的代理设置。
- `valid-train` 持续超过 0.02（日志标"过拟合"）：记下步数，直接报告。
- `torchrun` 卡在初始化：确认 `nvidia-smi` 能看到全部卡，或设 `NCCL_P2P_DISABLE=1`。
- "失败牌局"不为 0：`metrics.jsonl` 的 `stream.failures` 会列出原因（单场回放失败会跳过）。比例明显大于 0.1% 时请报告。

## 指标怎么看

| 指标 | 含义 | 期望 |
|---|---|---|
| `end_kl_v` vs `end_kl_grp` | 对局终标签的 KL，与只看局开始的 GRP 对比 | 明显更低 |
| `by_turn` / `by_round` | 按巡目、场次分层的 KL | 越到后巡领先越多 |
| `final_nll_v` vs `final_nll_grp` | 对半庄最终排列的 NLL | 更低 |
| `drift_step` / `drift_end` | 鞅检验：相邻决策点期望效用的平均变化；最后一个决策点到局终标签的变化 | 都接近 0（`drift_end` 含选取偏差：最后一手之后多半有人和牌） |
| `train_valid_gap` | valid 与同样大小训练子集的差 | 小于 0.02 |
| `adv_dealin` / `adv_safe` | Q−V 的期望效用差，分放铳弃牌与安全弃牌 | 放铳的明显为负 |
| `kl_v` / `kl_q`（V_h） | 对 V_g / Q_g 的 KL；选模型看两者之和 | 越低越好 |
| `info_mean` / `info_rms`（V_h） | 信息运气的均值 / 均方根 | 均值 ≈ 0 |
| `belief.tenpai_acc` / `count_acc_held` | 猜三家是否听牌 / 实际持有的牌猜对张数的比例 | 明显高于基准 |

## 本地开发（Windows）

```powershell
powershell -ExecutionPolicy Bypass -File scripts/build_rust.ps1                     # 构建扩展
python -m mjvalue.preprocess --grp-model ../../models/grp/grp_v1_20261013.pt --stride 400 --out data_small   # 小样本数据
$env:VALUE_TEST_DATA="data_small"; python -m unittest discover -s tests              # 含与 libriichi.pyd 对拍
python -m mjvalue.train_vg --config configs/vg_b1.json --data data_small --out-dir runs/_small --max-steps 30   # 小样本跑通测试
```

笔记本只跑小样本跑通测试，不跑完整训练。

## 代码结构

| 文件 | 内容 |
|---|---|
| `mjvalue_rs/src/game.rs` | 单场回放（四家同步）：决策点与标签（同 Mortal）、轨迹抽样、玩家视角事件 token、特权观测、放铳与本局结果标签 |
| `mjvalue_rs/src/lib.rs` | `Stream` 多线程样本流（mmap 读压缩块、混合缓冲区），`process_game`、`tokens_for_events` |
| `mjvalue/preprocess.py` | 按 GRP 划分打包牌谱、计算全部局边界的 GRP 排列概率、写 manifest；`--labels-only` 只重算标签 |
| `mjvalue/model.py` | B0 / B1、V/Q 头、特权观测输入、局况向量、GRP 先验、猜牌头 |
| `mjvalue/td.py` | TD(λ) 目标、损失、评估指标（局终 KL、分层、鞅检验、优势） |
| `mjvalue/train_vg.py` | V_g 训练（轨迹流、EMA 目标网络、train/valid 差距监控） |
| `mjvalue/train_sv.py` / `selfview.py` | V_h / Q_h 训练与评估 |
| `mjvalue/data.py` | 样本流与标签查表 |
| `mjvalue/common.py`、`autotune.py` | 训练入口共用的工具（配置、分布式、优化器分组、学习率、原子保存）、精度选择；π₀ 与自对弈也用 |
| `scripts/` | 构建 Rust 扩展、V_g / V_h 服务器全流程（`train_vg_server.sh`、`train_sv_server.sh`）、后台启动 / 停止 |

## 许可

`mjvalue_rs` 链接 Mortal 的 libriichi（AGPL-3.0-or-later），所以这个扩展同样以 AGPL-3.0-or-later 发布（见 `mjvalue_rs/Cargo.toml`）。
