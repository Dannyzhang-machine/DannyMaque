# 批量单人牌效与四人对局

面向冻结的 v4 模型，支持无条件 B0 策略和 Mortal 的贪心对局。在独立进程加载私有 `fast.so`，不替换训练、软件或常规评测使用的 `libriichi.so`。不改权重文件。训练反向传播、按条件输入权重的策略、随机抽样和逐动作 logits 记录仍走原引擎。

## 分叉续打与单卡推理服务

两台服务器的 5% 阈值版在 `~/DannyMaque/training/sp_threshold_20261223/`。双 3090 Ti 的旧合批版在 `~/DannyMaque/training/sp_prefetch_20261223/`，两台服务器均保留 `~/DannyMaque/training/sp_service_20261223/`。[分叉脚本](../../../explanation/v16_mahjong_space/space.py)调用 [FrozenArena](arena.py) 和 [推理服务](inference_service.py)。服务器用与本机配套的 `arena/{board,sim,mod}.rs` 构建私有扩展，包含 `PrefixCache._sp_roots`。在独立目录以 `MAQUE_ROOT=$PWD python build.py --only rust` 使用其中的私有源树重建。只在构建时指定这个目录，运行时模型仍从项目根目录加载。

每卡一个进程和一个模型池。CPU 提前回放牌谱、构造候选任务、并行编码。每卡最多四批独立分叉同时推进，超过 512 KiB 的特征包可提前复制进锁页内存，用独立 CUDA 流上传。策略推理和 GRP 估值仍在 GPU 上。多卡之间只协调块编号，不传观测。按块保存原始牌谱和数组，完整性核对见 [check_pipeline.py](../../../explanation/v16_mahjong_space/check_pipeline.py)。

调度器优先处理最早的请求，从已经就绪的队列取同一模型的短请求，单次最多合并四份，不等新请求。每份牌效计算图在独立的观测切片展开，动作返回时按原请求长度拆分。分叉起点需要对数概率，单独执行。日志中 `cross_thread` 是跨线程合批次数，`merged` 是减少的提交数，`saved_rows` 仅计合批直接节约的补零行。可分别用 `SPB_COALESCE=0` 和 `SPB_PREFETCH=0` 关闭跨线程合批和提前锁页上传。调度窗口由脚本的 `--prefetch` 控制。

```python
with FrozenArena(specs, gpu=0) as arena:
    arena.start_service(workers=4)  # 每卡启动一次，最多四批并发
    cache = arena.prepare_branches(hands, positions)
    actions, log_probs, legal = arena.root_policy(cache)
    results = arena.run_branches(cache, jobs, batch=4096)
```

`hands` 是逐场 JSON 行列表，`positions` 是三元组（场下标、含端点的事件下标、决策席）。`jobs` 是四元组（位置下标、动作或 -1、牌山种子、四席模型下标）。[branch.rs](branch.rs) 在每个模型的就绪队列中按编码行数提交，所有应答到齐才推进该分叉。仅在原有单批内复用完全相同的玩家状态，未增加跨块缓存。

脚本默认 `SPB_POLICY_PACK=1`，预排冻结 B0 分花色卷积的 BF16 权重，合并输入类型与布局转换。3090 Ti 使用 64/128 行图，4080 系列使用 64/256 行图。实测 16 行会改变动作，3090 Ti 的 256 行也有偏差。排查时可用 `--sizes 64`、`SPB_POLICY_PACK=0`、`SPB_BRANCH=0`（同步续打）或 `SPB_BRANCH_CACHE=0`。不改训练路径。

## 在 4080 使用

4080 单卡上实测，8 个模型、560 场半庄从 170.63 秒降到 35.21 秒，逐场统计一致。切换到 35 个常驻模型时，建议先试每批 2,240 场。这个规模的预热后实测为 18.64 场/秒，峰值 PyTorch 保留显存 3,926 MiB。环境与采样见本地测速记录 (`../../../server_archives/20261222_sp_batch/README.md`)。

目录为 `~/DannyMaque/training/sp_batch_20261222`，已编译。保持大批量、跨阵容共用常驻模型。每张卡一个进程，每个进程内串行调用接口，先用 5 个 Rayon 线程。一次只传 4 场会让 GPU 大量补零。以下示例演示评测程序如何传入自己的阵容与牌山。

```python
from arena import FrozenArena

# specs 为 ["policy:/.../it00200.pt", "mortal:/.../model.pth", ...]
# seats[i] 为第 i 场东南西北四席在 specs 中的下标，seeds[i] 为 (wall, key)
with FrozenArena(specs, gpu=1) as arena:
    for seats, seeds in batches:
        games = arena.play_with_stats(seats, seeds)
        # 每场依次返回四家终局点数、从 0 起的名次、局数、流局数、四家统计。
        # 返回顺序与输入相同。调用者保存原始结果。
```

## 构建与回归测试

两台服务器都已在 `~/DannyMaque/training/sp_batch_20261222/` 独立编译。构建依赖项目的 `training/libriichi`、`training/selfplay_v2_20261119` 及其模型。使用对应的 PyTorch 环境、Rust 2024 工具链及 Cargo.lock 的离线依赖，确保 nvcc 在 PATH。不要跨环境直接覆盖 PyO3 动态库。Linux CUDA 库支持 sm_86、sm_89，另附 compute_86 PTX。

```bash
export MAQUE_ROOT="$HOME/DannyMaque"
export PATH="$HOME/.cargo/bin:/usr/local/cuda/bin:$PATH"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=5
unset MJ_GPU_SP_LIBRARY
python build.py
mkdir -p logs
python bench.py --gpu 1 --panel --mixed --walls 140 --warm 0 --save logs/base > logs/base.log
python bench.py --gpu 1 --panel --mixed --walls 140 --warm 0 --sp --save logs/new > logs/new.log
python compare.py logs/base logs/new
python bench.py --gpu 1 --panel --mixed --walls 70 --warm 0 --verify
python scale.py --gpu 1 --save logs/scale
python scale.py --gpu 1 --original --walls 140 --save logs/scale_ref
cmp logs/scale.140.json logs/scale_ref.140.json
```

`--panel --mixed` 取 π₀、M-DQN、it240、M-Deep 和本机四条 v9 末轮线，共 70 种四人组合，每个牌山轮座四次。140 个牌山对应 560 场。用不带 `--panel` 的模式可只测四个模型。`scale.py` 用本机 32 个 v9 快照和 3 个参照模型进行容量测试。所有测速种子只用于工程测试。

## Windows 本机

在已配置 MSVC x64、CUDA 13 和 Rust 的终端中，进入本目录并激活 Danny 环境。使用本机的 `training/selfplay` 和项目模型。编译结果是独立的 `fast.pyd` 与 `dp3.dll`，含 sm_120。实测本机 5080 Laptop 的 8 场对照及 5,067 个输入与原版一致。

```powershell
$env:PYTHONUTF8 = '1'
$env:RAYON_NUM_THREADS = '4'
python -B build.py
python -B bench.py --gpu 0 --walls 2 --warm 0 --verify
```

## 两卡合并运行

双 3090 Ti 服务器的目录为 `~/DannyMaque/training/sp_batch_20261222/`。用 `python3`，每张卡一个常驻进程和 5 个 Rayon 线程。每个进程绑定 3 个性能核、4 个能效核。同一批 4,480 场实测双进程 28.32 场/秒，四进程 18.77 场/秒。35 个模型建议先用每个任务 4,480 场（1,120 个牌山 × 4 席）的设置，双卡同时处理 8,960 场，实测 32.19 场/秒。原始记录与限制 (`../../../server_archives/20261222_sp_fleet/README.md`)。以下命令使用独立的工程测速种子。

```bash
cd ~/DannyMaque/training/sp_batch_20261222
SPB_PRECAST=0 SPB_SHARED_STREAM=1 SPB_DEPTH=2 python3 -u fleet.py \
  --gpus 0 1 --cores 0,1,2,6,7,8,9/3,4,5,10,11,12,13 --threads 5 \
  --walls 560 --chunks 4 --bundle 2 --out logs/bench_new
```

主进程按整组牌山分配任务。每个子进程常驻自己的模型池，CPU 线程推进牌局并构建牌效计算图，绑定的 GPU 执行牌效和策略前向。任务队列只传阵容和牌山，子进程将四家统计写入各自的编号文件，主进程按编号恢复顺序。输出目录必须为新路径。Linux 可在 `groups` 指定每个进程的 CPU 核心，Windows 不传该参数。

```python
from fleet import Fleet

if __name__ == "__main__":
    with Fleet(specs, "runs/group_test", gpus=[0, 1], per_gpu=1, threads=5,
               groups=[[0,1,2,6,7,8,9], [3,4,5,10,11,12,13]]) as workers:
        summary = workers.run(batches)
```

`batches` 是依次产生 `(seats, seeds)` 的可迭代对象。每批含多个不同阵容，至少准备与子进程数相同的批数。上述核编号适用于本次双 3090 Ti 的 245K。执行 `fleet.py` 命令行会使用合成测速阵容，不能用作论文对局。

## 计算分工

- Rust 保留对局、合法动作和役种判定。[shape.rs](shape.rs) 按两组花色复用向听和进张掩码，特殊手型在可能打平时回到原向听表。[dag.rs](dag.rs) 共享同一手牌各弃牌候选的后继状态，分别编码普通五和赤五。仅用于原版 v4 中不考虑手变和主动向听倒退的设置。
- [compact.rs](compact.rs) 编码每行默认值与例外项。[dp.cu](dp.cu) 在 GPU 展开观测。四向听以上复用项目已有的进张内核。三向听及以下按听牌、弃牌、一向听等层次从后往前计算，多个巡目并行，输出听牌概率、和牌概率和期望得点。保留原有计分与并列弃牌优先级，关闭乘加收缩。特殊状态回退到原版。
- [pipeline.rs](pipeline.rs) 按模型收集就绪局面，同一局面的应答到齐才推进牌局。两个缓冲区配合 CUDA 流工作，动作编号回传 CPU。[accelerate.py](accelerate.py) 在 SM86 上默认启用共享 CUDA 流并关闭权重预转换，其余已测设备保留原设置。默认使用 64 行固定推理批量。

## 对照选项

双 3090 Ti 首次沿用 4080 的多流、权重预转换配置时，一卡出现停滞，另一卡有两场结果偏离。改用 `SPB_PRECAST=0 SPB_SHARED_STREAM=1 SPB_DEPTH=2` 后，双卡 1,120 场逐场与原版一致。未将异常归因于单一因素。

`SPB_CPU=1` 使用原 Rust 牌效并保留新调度与观测展开。`SPB_PRECAST=0` 关闭权重预转换。`SPB_PIPELINE=0` 回到同步调度。`SPB_DEPTH=1` 只保留一次在途提交。`SPB_QUANTUM` 控制排队阈值，默认 64。`--verify` 在每次决策比较原版和新版的整张输入矩阵及合法动作掩码。`--profile --sp` 记录各 CUDA 流的累计计时，重叠部分不能直接相加当作总耗时。
