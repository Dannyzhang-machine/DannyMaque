# E7 局部扰动检验

检验 it240 在自己遇到的局面里换一手后，半庄终局顺位能改善多少。两份 `configs/*.json` 分别定义四家 it240 自对局（A）和 it240 对三家 S42（B）。`e7.py` 提供抽根、进度查询和统计，`launch_e7.sh` 在服务器生成牌谱、启动 worker 并在结束后汇总。[实验设计](../pending/E7_local_perturbation/README.md)

## 运行

```bash
cd ~/DannyMaque/explanation
PY=python3
E7=v3_rules/local_perturbation
RES=v3_rules/results/E7
bash "$E7/launch_e7.sh" 2
tail -f "$RES/logs/launch.log"
"$PY" "$E7/e7.py" status --out "$RES/A_self/roots" --expect 1000
```

A 从 1450000000 起取 125 个种子，B 从 1451000000 起取 63 个，每个种子轮换四席。每卡默认 2 个 worker，每个 worker 先做 A 再做 B。两桌预算分别为 1000、500 根，`--max-roots` 是整桌预算，脚本按 worker 均分并考虑各自的局数。用相同参数和 worker 数重启即可续跑。日志在 `$RES/logs/gpu*_w*.log`。进度速度以最近十分钟写完的“根 × 候选 × 牌山”次数除以十分钟计算。

有生成好的牌谱时，可在独立输出目录运行小规模逐位对账。脚本比较每次续打的四席终局点数和顺位。GPU 对账沿用启动器的固定批大小设置。

```bash
MJ_GRAPH_FIXED_BATCH=32 "$PY" "$E7/e7.py" sample --table A_self --games "$RES/A_self/games" \
    --out "$RES/check_A" --device cuda:0 --worker-id 0 --workers 1 \
    --max-roots 2 --walls 4 --roots-per-batch 2 --check
"$PY" "$E7/e7.py" summarize --roots "$RES/A_self/roots" "$RES/B_s42/roots" \
    --out ../paper/data_summaries/20261204_rules_games/E7_local_perturbation
```

## 2026-12-05 实际运行

- 正式运行没有用 `launch_e7.sh`，原因有三：
  - 它默认每卡 2 个 worker，生成牌谱时会触发 CUDA Graph 的假 OOM。
  - 一个 worker 出错会让整个进程池退出。
  - 它设置了 `MJ_GRAPH_FIXED_BATCH`，这个开关可能改变数值。
- 实际用的是服务器 `v3_rules/results/E7/configs/` 下的两个脚本：
  - `gen_games.sh`：每卡 1 个 worker，失败自动重试。
  - `run_e7.sh 10`：每卡 5 个 worker，带重试，`RAYON_NUM_THREADS=2`。另外打开了 `MJ_HAND_ANALYSIS_CACHE=65536 MJ_GPU_SP_LIBRARY=auto MJ_OVERLAP_GRAPH_INPUT=1`，抽查 8 根，结果逐位相同。
- 瓶颈在 CPU 上的 Rust 规则模拟，GPU 利用率很低。
- 结果见 `paper/data_summaries/20261204_rules_games/E7_local_perturbation/`。

## 抽样与文件

按种子交错排列半庄。自对局跟踪轮换后的原始 0 号位，S42 桌跟踪 it240。摸牌、吃、碰后检查全部 46 个动作的掩码，至少两项合法就进入抽样框。每半庄均匀无放回抽至多两根，记录实际抽取数除以候选根数。it240 的贪心首选和概率最高的其余四个合法动作共用 64 个牌山。跨根合批保留每桌各座位原引擎。

每个已完成半庄在 `roots/<seed>_<arm>_<rotation>.json` 保存根列表，空局为 `[]`。每根的 `index` 是决策前缀之后的首个事件下标。`scores_now` 按绝对座位排列，已扣除本局已接受立直的供托。`rank_now` 和 `ranks` 均从 0 开始。`any_riichi` 表示至少一个对手已立直。`candidates[0]` 为 `a_star`，`probs` 为原合法动作分布中的概率，`ranks`、`scores` 的两维依次为候选、牌山，值仅取焦点座位。牌山种子可由 `stable(seed, arm, rotation, index, w, "e7")` 重建。

读牌器目录包含 `L0.pt`、`L0_bag.pt`、`L1.pt` 且局面可比较两种不同基础牌时，记录与 `decisions.sample` 一致的 `band`、`delta_eff`、`risk_diff_range`，其余根这三项为 `null`。启动器自动检查 `runs/fix_4080/ai_models`。

## 统计

汇总使用 NumPy、SciPy 和 Matplotlib。每根等权，正值表示改动提高顺位。以 ρ = 1.5 − 零基名次计分。前后半牌山各选一次最优动作（允许保留首选，并列时优先保留），用另一半估计配对收益，两次评估的平均值即 G。按种子整块重采样 10000 次，给出百分位双侧区间及单侧上界。两桌差按命令行顺序相减，独立重采样。

每根用配对单侧 t 检验和 Bonferroni 合成一个 p 值，再在每桌所有根上做一次 BH（FDR 10%）。分组沿用整桌判定。偏离曲线只纳入存在该概率名次的根。平坦比例以替代动作总数为分母，要求配对差的双侧 95% t 区间完整落在 [−0.05, 0.05]。输出为 `summary.json`、中文 `table.md` 和含 G 分布与代价曲线的 `e7.png`。
