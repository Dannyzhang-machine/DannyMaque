# E3 冻结策略规则变体

在 Ubuntu 4080 节点的 `$HOME/DannyMaque` 运行。以下命令共用同一个工作目录和 Python。

```bash
cd $HOME/DannyMaque/explanation/v3_rules/rule_arena
PY=python3
bash build_rules_lib.sh
```

## 引擎与规则

补丁的三个文件路径都相对 `training/libriichi`。构建脚本用 rsync 把源树同步到 `rule_arena/_build/libriichi`，排除源目录下的 target，重新构建时恢复干净源码。随后在副本执行 `patch -p1`。Cargo 沿用原脚本的 `build --release --lib --manifest-path … --target-dir …` 和默认 features（`pymod`），目标目录是 `_build/target`。脚本用指定 Python 检查新库能否导入、构造参数能否正确接受和拒绝，再原子替换 `rule_arena/lib/libriichi.so`。

| 文件与函数 | 改动 |
|---|---|
| `src/arena/table.rs` · `Table::new`、`Table::run_games` | 新增只接受关键字的 `ron_rule`（standard、shared、double）和 `game_length`（4、8），构造时校验，两个 play 入口共用这套配置。 |
| `src/arena/game.rs` · `BatchGame::with_rules`、`tenhou_hanchan`、`run`，`Game::poll` | 将长度和荣和规则传到每场，开局时把荣和规则交给牌桌。原有终局、延长场及庄家连庄终止条件都读取 length。原半庄入口仍传 8 和 standard。 |
| `src/arena/board.rs` · `Board::into_state`、`into_state_with_rule`，`BoardState::handle_hora` | 将规则保存在每局 BoardState。原有 Board 入口默认 standard；非包牌荣和按规则分支。 |

设荣和原点数为 P，当前尚未分配的本场数为 H，供托为 K 点，金额算术均为 `i32`。父级比赛长度与局号均为 `u8`。

| 规则 | 每次非包牌荣和的结算 |
|---|---|
| standard | 放铳者支付 P + 300H，和牌者收到 P + 300H + K。 |
| shared | 其余三席每席支付 q = 100 × (⌈P/300⌉ + H)，和牌者收到 3q + K。向上取整后的全部款项都入和牌者账。 |
| double | 放铳者支付 2P + 300H，和牌者收到 2P + 300H + K。 |

一炮多响沿用从放铳者下家起的原有循环。每位和牌者各结算一次，首位领走供托和本场。shared 中另一名和牌者在本次结算里也是付款席。每笔四席净额为 K，桌上的供托同时减少 K，全桌守恒。`Game::commit` 会把终局剩余供托发给第一名，区块保留 D1 的四席总分 100,000 校验。

standard 对账调用 Table 时省略两个新参数。默认长度仍为 8，荣和使用原整数公式，包牌、自摸、流局、终局、牌山哈希输入及轮换顺序沿用原实现。给定相同行动，结算应逐位相同。D1 非对角每批 40 场、E3 每批 100 场，实机推理的批大小和 GPU 数值差异可能使行动分叉。

## 启动、进度与续跑

设计稿随代码放在 [E3_rule_variants/README.md](E3_rule_variants/README.md)。服务器首次启动时，脚本将它复制到论文的 `paper/data_summaries/20261204_rules_games/E3_rule_variants/README.md`；续跑时保留已有结果说明。

```bash
bash launch_e3.sh 2 4
"$PY" -B status_e3.py --minutes 10
tail -f ../results/E3/logs/gpu0_w0.log
cat ../results/E3/logs/pids.txt
"$PY" -B check_standard.py
```

默认每张卡 2 个进程，每进程 4 个 Rayon 线程，PyTorch 每进程 1 个 CPU 线程。两个位置参数也可分别以 `WORKERS_PER_GPU`、`RAYON` 环境变量提供。启动器将每个进程限制在一张物理卡，进程内使用 `--gpu 0`。每个进程先显式加载本目录的扩展并打印绝对路径，再读取 v2 配置和构造引擎。在服务器上优先使用 D1 的 `training/selfplay_v2_20261119` 推理包，仅有普通源码布局时使用 `training/selfplay`。

六个策略为 it240、saint3、S42、pi0、Clone_Furo、Clone_Menzen。每格用 `SEED=2026112900` 起的 100 个种子与 D1 的 `KEY=0x56323131`。每块 25 个种子，非对角每种子实际打四场，依次让焦点坐东南西北；对角实际打一场，写盘时沿轮换维复制四份，从四个不同座位取焦点。因此每个变体有 144 块、12,600 场，三个改规则的变体共 37,800 场，另有 12,600 场 standard 对账。

首次全量启动时，所有进程先等待 standard 的 `it240__S42/0000.npz` 落盘，随后按 shared、double、east、standard 其余块的顺序领任务。每个进程先取按 worker 编号分给自己的块，再尝试其他未上锁的块；上一变体末尾在算的块可以与下一变体重叠。对账在第一个块落盘后即可运行，按同种子、同轮换逐场比较四席点数，并报告焦点平均顺位差。对角重复只计一场。

完整区块通过原子替换写入 `../results/E3/<variant>/parts/<base>__<opp>/<start:04d>.npz`，字段与 D1 相同。文件锁随进程退出自动释放；进程全部退出后重新运行同一启动命令即可续跑。进度统计最近时间窗内完成区块的 `unique_games` 总和除以窗口秒数，正在计算的块要到落盘才计入。

单独在指定卡上运行特定变体可用以下命令。多进程手动启动时分别传从 0 开始的 worker 编号和相同的 worker 总数。

```bash
RAYON_NUM_THREADS=4 MJ_GRAPH_FIXED_BATCH=32 "$PY" -B arena_rules.py --variant shared double --gpu 1 --worker-id 0 --workers 1
```

## 分析

```bash
"$PY" -B analyze_e3.py --variants D1_standard standard shared double east
```

脚本默认从 `explanation/v2/results/D1/parts` 取同 36 格的前 100 个种子，按种子验证每块边界。可用 `--d1` 指向其他 D1 parts 或合并的 `D1_all.npz`。可用 `--e3` 指定 E3 结果根目录。以上完整命令要求全部 576 个 E3 块均存在。只检查 D1 可运行：

```bash
"$PY" -B analyze_e3.py --variants D1_standard --d1 ../data/D1_all.npz --out /tmp/e3-d1-check
```

**2026-12-05 实际运行**：对账 `it240__S42/0000` 100/100 场逐场一致，standard 只跑了 3/144 块就停止。正式分析用 D1 作对照：

```bash
"$PY" -B analyze_e3.py --d1 ../data/D1_all.npz --variants D1_standard shared double east
```

没有 `standard` 时，配对差 `paired_vs_standard` 以 `D1_standard` 为基准。结果见 `paper/data_summaries/20261204_rules_games/E3_rule_variants/`。

对每个种子，取焦点策略在四个座位的平均顺位（顺位取 1 至 4），用 2.5 减去这个均值，得到该牌山的 ρ。36 格合起来得到形状 (6, 6, 100) 的数据。统一估计量来自 `../common/kappa.py`，仅在 30 个非对角格上拟合单评分。所有规则、格子共用同一套牌山重采样权重（10,000 次，共享模块默认种子 2026112900）。对同一次抽样分别求两种规则的交互占比后作差，取差值的 2.5% 和 97.5% 分位数。单格差和各策略对其余五个对手的等权平均差也用这套配对权重。Hodge 指标是反对称部分的循环能量占比。

风格率逐个实际座位累计，涵盖焦点席、三个对手席和自对局四席。分母是该策略参与的座位局数（每次开局计一局，包括连庄）。和牌、放铳、副露、立直分别读取 `style_keys` 中的 `horas, houjuus, fuuros, riichis`。一炮多响按每名和牌者给原放铳者累计一次放铳，shared 的分摊者不因此增加放铳数。副露与立直按发生相应事件的局数累计。

正式输出位于 `paper/data_summaries/20261204_rules_games/E3_rule_variants/`。`summary.json` 和 `table.md` 包含指标、评分、配对差与区间、风格率；`e3_matrices.png` 用同一零中心色标画四个引擎变体。D1 单跑时仅绘制 D1 对照。

## 东风战观测的已知限制

`Game::poll` 按长度 4 判断东四局庄家终止、南入和最远南四局。记分、场风、局号、座风、本场和供托仍反映实际牌桌。策略没有收到比赛总长度或变体标识。

`state/obs_repr.rs` 的 `ObsEncoderContext::encode_obs` 把 v4 全场进度编码为 `(min(场风序号, 1) × 4 + 场内局号) / 7`（两项均从 0 起）。所以东四局仍显示 3/7，南入显示 4/7 起，和训练时的半庄相同。`state/update.rs` 的 `PlayerState::start_kyoku` 在全部东场置 `is_all_last=false`，南场仅在南四局置真。因此东四及延长的南一至南三都会漏报。v4 没有独立的 all-last 观测通道；`state/agent_helper.rs` 的九种九牌和和牌规则辅助逻辑在被调用时也沿用半庄判断。冻结策略在 east 下的结果包含这一观测限制。
