"""自对弈强化学习训练入口（单卡学习者）。

    python -m mjselfplay.train_rl --config configs/rl_default.json
    python -m mjselfplay.train_rl --config configs/rl_default.json --set ppo.advantage=mc   # 对照：标准回报

前提：π₀（行为克隆出牌模型，models.policy_init）、定版 V_g（models.vg）与 V_h（models.vh，在线重训的起点）、冻结 GRP；
在线重训混入的人类轨迹缓存（critic.human_dir，python -m mjselfplay.human_replay build）。

一次迭代：
1. 从对手池抽 opponents_per_iter 个对手，每个对手打 seeds_per_iter / opponents_per_iter 个种子（每个种子 4 局，学习者轮流坐四个座位）；
   种子切成 play_threads 份，几个线程同时对局（每个线程一套引擎实例，可以分在几张卡上：play_devices）；
2. 牌谱 → 训练批（labels.encode_logs / attach_model_outputs）；
3. 优势（advantage.compute_advantage；主方案 gae，critic 默认 V_g）→ PPO 若干 epoch；
   有第二张卡时（ppo.second_device），打分时 V_g / V_h 在第二张卡上与出牌模型同时算，PPO 每个小批拆成两半各在一张卡上算、
   梯度相加后更新：与在一张卡上算整个小批等价（每一半都除以整个小批的点数）；
4. 场况模型在线重训（critic.OnlineCritics）：PPO 之后把这一批轨迹交给第二张卡上的后台线程，与下一次对局并行；
   下一次打分之前同步权重；
5. 每 snapshot_every 次迭代存快照并加入对手池；每 eval_every 次迭代对留出的评估对手做 duplicate 1v3（学习者贪心）。

分叉推演（branch.enabled，rl_v3）：第 3 步之前，在学习者不确定的局面上把每个候选动作推演到本局结束（branch），
这些局面用推演给出的全部候选的优势（ppo 的推演项），其余局面照旧用 GAE；见 branch 的模块说明。
策略权重的指数滑动平均（ppo.ema_decay）每次迭代更新一次，存为 ema_last.pt 与 snapshots/itXXXXX_ema.pt。
--hours：训练到这么多小时就停（存好断点），之后 --resume 接着练，用于"小段训练、评估、有效再续"。
--deadline：到这个时刻（Unix 秒）就停；服务器脚本在内存保护退出（退出码 75）后自动续训时沿用同一个截止时刻。

大批量（rl_v4，ppo.accum）：一次优化器更新累积 accum 个小批的梯度（有效批 = minibatch × accum），与把整批一次算完等价
（每个小批都除以整个有效批的点数）。同时估计梯度噪声尺度（ppo.noise_scale，McCandlish et al. 2018 的 B_simple）：
用小批与有效批两种批大小的梯度范数估计 |G|² 与 tr(Σ)，B_simple = tr(Σ) / |G|²；有效批远小于它，说明每次更新仍以噪声为主。
诊断（mjselfplay.trace）：各阶段的墙钟与 CPU 时间、线程栈采样、内存快照，以及崩溃或卡死时所有线程的 Python 栈，写在 <out>/trace/。

输出目录：metrics.jsonl（每次迭代一行，评估记录带 "eval"；对齐 align、打法 play、重训 critic 见 monitor / critic）、
snapshots/、critics/（与出牌模型快照同步的 V_g / V_h）、last.pt 与 critics_last.pt（续训）、run_meta.json。
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import import_deps, trace
from .advantage import compute_advantage, normalize
from .branch import (
    DEFAULT_BRANCH,
    Brancher,
    BranchReplayBuffer,
    branch_replay_loss,
    branch_targets,
    compare_gae,
    select_positions,
    summarize_compare,
)
from .critic import DEFAULT_CRITIC, OnlineCritics
from .engines import PolicyEngine, load_policy
from .evaluate import duplicate_eval
from .labels import _take, attach_model_outputs, encode_logs, load_grp
from .league import League, OpponentSpec
from .monitor import alignment, play_style
from .ppo import ppo_loss, split_pg_gradients, summarize_split
from .rollout import play, play_tables, run_slots, split_seeds
from .settlement import SYM_RANK, TableRoster, TableSchedule

import_deps()
from mjvalue.model import ValueConfig, ValueModel  # noqa: E402
from mjvalue.selfview import load_teacher  # noqa: E402
from mjvalue.common import atomic_save, load_config  # noqa: E402

HERE = Path(__file__).resolve().parents[1]
TRAIN_KEY = 0x7273  # 训练 rollout 的牌山 key（评估用另一个，见 evaluate.EVAL_KEY）

DEFAULTS = {
    "models": {
        "policy_init": "../../models/policy/pi0.pt",
        "reference": None,  # KL 约束的参照策略；None = policy_init（π₀）
        "vg": "../../models/value/vg_v2_20261015.pt",
        "vh": "../../models/value/vh_v2_20261016.pt",
        "grp": "../../models/grp/grp_v1_20261013.pt",
    },
    "league": {"opponents": [], "snapshot_weight": 0.35, "self_weight": 0.15, "keep_snapshots": 8,
               "snapshot_temperature": 1.0, "snapshot_epsilon": 0.0,
               # self_epsilon 为 None：纯自对弈时学习者坐四个座位（rl_v1）；给定时其余三席是当前权重的 ε-贪心副本（rl_v2）
               "self_temperature": 1.0, "self_epsilon": None, "max_cached": 4},
    # 每次 play 同时开 seeds_per_iter / opponents_per_iter × 4 局：局数越多，每一步送给 GPU 的批越大，
    # 而对局的步数（GPU 调用次数）基本不变，所以吞吐近似随并发局数线性增长。encode_threads：编码线程，0 = 全部核。
    # play_threads：同时跑几场对局（libriichi 一场对局在等模型时其余核空着，两场交错能用满更多的核）；
    # play_devices：对局线程用的卡（列表或 "cuda:0,cuda:1"），按线程轮流分配，空 = 与学习者同一张卡。
    # self_play_seats：纯自对弈每局取几个学习者座位进训练批。取 1 时自对弈的样本数与其他对手相同，
    # 对手池的比例就是训练批里的比例；取 4（默认，与 rl_v1 相同）时一次迭代的样本数变成 4 倍，编码、打分、PPO 与内存都跟着翻倍
    "rollout": {"seeds_per_iter": 128, "opponents_per_iter": 2, "temperature": 1.0, "seed_base": 0, "encode_threads": 0,
                "play_threads": 2, "play_devices": [], "self_play_seats": 4,
                # rl_v6 多目标 4 席对局调度（multi_settlement=False 时保持 legacy OneVsThree 不变）
                "multi_settlement": False, "tables_per_iter": 0,
                "anchor_frac_start": 0.20, "anchor_frac_end": 0.05, "anchor_anneal_iters": 500,
                "hetero_frac": 0.50, "snapshot_table_frac": 0.25, "snapshot_seats_per_table": 1,
                "anchor_learner_seats": 1, "anchor_duplicate": True},
    "ppo": {"advantage": "gae", "gae_lambda": 0.8, "critic": "vg", "normalize": True, "clip": 0.2, "kl_coef": 0.05, "ent_coef": 0.0,
            "epochs": 2, "minibatch": 512, "lr": 1e-5, "weight_decay": 0.0, "grad_clip": 1.0, "chunk": 1024,
            # second_device：打分与 PPO 用的第二张卡。auto = 在线重训那张卡（与学习者不同卡时）；none = 只用一张卡。
            # 打分与 PPO 时在线重训已经同步完、第二张卡空着
            "second_device": "auto",
            # 策略权重的指数滑动平均：每次迭代 ema ← d·ema + (1−d)·θ；0 = 不用
            "ema_decay": 0.0,
            # accum：几个小批累积一次更新（有效批 = minibatch × accum）；noise_scale：记录梯度噪声尺度（accum > 1 时才有）
            "accum": 1, "noise_scale": True,
            # split_noise：有分叉推演时，在推演过的局面上分别算 GAE 项与推演项的梯度（ppo.split_pg_gradients），
            # 记录两者各自的梯度噪声与方向是否一致；split_max_rows：最多用多少个局面（约占 PPO 时间的几个百分点）
            "split_noise": True, "split_max_rows": 8192,
            # rl_v6：KL 参照策略（"pi0" | "ema" | "none"）；多结算目标下用 "ema" 或 "none"，不拉回对称 π₀
            "kl_ref": "pi0",
            # rl_v6：策略辅助头损失系数（belief_head / dealin_head 开启时生效）
            "aux_belief_coef": 0.0, "aux_dealin_coef": 0.0,
            # rl_v6：ppo.critic="vg" 时可设 False 跳过 V_h 打分省 GPU1 时间
            "eval_vh": True},
    # min_ram_gb：一次迭代结束时系统可用内存低于它就存好断点退出（重跑 --resume 续训），不等到被系统杀掉
    # memory_every：每隔几次迭代做一次内存快照（Python 对象按类型计数，要遍历所有对象，约 1 秒）
    "schedule": {"iterations": 2000, "snapshot_every": 25, "eval_every": 50, "eval_seeds": 1000, "eval_block": 25,
                 "eval_seed_start": 1_000_000, "keep_logs": False, "min_ram_gb": 8.0, "memory_every": 10,
                 # 卡死看门狗：一次迭代超过这么多分钟没有进到下一次，就把所有线程的栈写进 trace/faulthandler.log 并退出（退出码 1），
                 # 由服务器脚本续训。0 = 只写栈不退出。评估很长的配置（eval_every 小、eval_seeds 大）不要开
                 "hang_exit_minutes": 0},
    # Training uses all qualifying actions. Old fixed-width configs override these values.
    "branch": dict(DEFAULT_BRANCH, max_cands=None, k=8),
    "critic": DEFAULT_CRITIC,
    "seed": 20261014,
}


def memory_gb() -> tuple[float, float]:
    """(本进程常驻内存, 系统可用内存)，单位 GB；没有 psutil 时读 /proc（Linux），都没有返回 NaN。"""
    try:
        import psutil  # noqa: PLC0415

        return psutil.Process().memory_info().rss / 2**30, psutil.virtual_memory().available / 2**30
    except ImportError:
        try:
            rss = int(Path("/proc/self/statm").read_text().split()[1]) * 4096 / 2**30
            avail = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                         if line.startswith("MemAvailable")) / 2**20
            return rss, avail
        except (OSError, StopIteration, ValueError):
            return float("nan"), float("nan")


def release_memory() -> float:
    """gc + malloc_trim(0)，返回之后的本进程常驻内存（GB）；不是 glibc（Windows 本机）时只做 gc。

    第 551 次迭代起（对局改成每次迭代新开几个线程）常驻内存每次迭代涨约 0.06 GB，与评估、快照无关。
    glibc 给每个线程分一块堆（arena），线程里 np.stack 等大块临时数组释放后留在各自的堆里不还给系统，
    这是多线程 Python 常见的“假泄漏”。rl_server.sh 同时设 MALLOC_ARENA_MAX 限制堆的个数。
    """
    import ctypes  # noqa: PLC0415
    import gc  # noqa: PLC0415

    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass
    return memory_gb()[0]


RAM_EXIT = 75  # 内存保护退出的退出码（EX_TEMPFAIL）：服务器脚本见到它就续训


def _sq_norm(tensors) -> float:
    return float(sum((t.float() ** 2).sum() for t in tensors)) if tensors else 0.0


def noise_scale(g_small_sq: float, b_small: float, g_big_sq: float, b_big: float) -> tuple[float, float]:
    """两种批大小下梯度范数平方的均值 → (|G|² 的无偏估计, tr(Σ) 的无偏估计)（McCandlish et al. 2018 附录 A）。"""
    if b_big <= b_small:
        return float("nan"), float("nan")
    g2 = (b_big * g_big_sq - b_small * g_small_sq) / (b_big - b_small)
    sig = (g_small_sq - g_big_sq) / (1.0 / b_small - 1.0 / b_big)
    return g2, sig


def _resolve(p) -> Path | None:
    if p is None:
        return None
    p = Path(p)
    return p if p.is_absolute() else (HERE / p).resolve()


def load_selfview(path: Path, device) -> ValueModel:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    if ckpt.get("kind") != "selfview_vh":
        raise ValueError(f"{path} 不是自身视角模型 V_h 的 checkpoint（kind={ckpt.get('kind')}）")
    model = ValueModel(ValueConfig(**ckpt["config"])).to(device).eval()
    model.load_state_dict(ckpt["model"])
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def _device(name) -> torch.device:
    """带编号的设备（"cuda" → "cuda:0"），比较两个设备是不是同一张卡时才不会出错。"""
    d = torch.device(str(name).strip())
    return torch.device("cuda", torch.cuda.current_device()) if d.type == "cuda" and d.index is None else d


def save_policy(policy, path: Path, iteration: int, extra: dict | None = None):
    atomic_save({"model": policy.state_dict(), "config": policy.cfg.to_dict(), "kind": "policy_rl",
                 "iteration": iteration, **(extra or {})}, path)


def load_config_with_sections(path, overrides):
    """与 mjvalue.common.load_config 相同的覆盖语法，但节名是本文件的 DEFAULTS。"""
    config = json.loads(json.dumps(DEFAULTS))
    if path is not None:
        user = json.loads(Path(path).read_text(encoding="utf-8"))
        for key, value in user.items():
            if key not in config:
                raise SystemExit(f"{path} 中有未知配置节 {key}")
            if isinstance(value, dict):
                unknown = set(value) - set(config[key])
                if unknown:
                    raise SystemExit(f"{path} 中有未知配置项 {key}.{sorted(unknown)}")
                config[key].update(value)
            else:
                config[key] = value
    return load_config(None, overrides, config)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, default=None, help="默认 runs/<配置文件名>")
    parser.add_argument("--set", nargs="*", default=[])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    parser.add_argument("--max-iters", type=int, default=0, help="小样本跑通测试：迭代次数上限")
    parser.add_argument("--hours", type=float, default=0.0, help="训练到这么多小时就停（存好断点）；0 = 不限")
    parser.add_argument("--deadline", type=float, default=0.0, help="到这个时刻（Unix 秒）就停（存好断点）；0 = 不限")
    parser.add_argument("--no-trace", action="store_true", help="不写 <out>/trace/ 诊断")
    args = parser.parse_args(argv)

    config = load_config_with_sections(args.config, args.set)
    mc, rc, pc, sc, bc = config["models"], config["rollout"], config["ppo"], config["schedule"], config["branch"]
    t_start = time.time()
    device = _device(args.device if torch.cuda.is_available() else "cpu")
    out = args.out_dir or HERE / "runs" / (args.config.stem if args.config else "rl_default")
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    hang_exit = float(sc["hang_exit_minutes"])
    tracer = trace.install(None if args.no_trace else out,
                           **({"hang_minutes": hang_exit, "hang_exit": True} if hang_exit > 0 else {}))
    rng = random.Random(config["seed"])
    torch.manual_seed(config["seed"])
    autocast = torch.bfloat16 if device.type == "cuda" and torch.cuda.is_bf16_supported() else None

    kl_ref_mode = str(pc["kl_ref"]).strip().lower()
    if kl_ref_mode not in ("pi0", "ema", "none"):
        raise SystemExit(f"ppo.kl_ref 应为 pi0 / ema / none（是 {pc['kl_ref']}）")
    eval_vh = bool(pc["eval_vh"])
    train_vh = bool(config["critic"]["train_vh"])
    need_vh = eval_vh or (bool(config["critic"]["refresh"]) and train_vh) or pc["critic"] == "vh" or pc["advantage"] == "skill"

    paths = {k: _resolve(v) for k, v in mc.items()}
    if kl_ref_mode == "pi0":
        paths["reference"] = paths["reference"] or paths["policy_init"]
    required_keys = ["policy_init", "vg", "grp"]
    if kl_ref_mode == "pi0":
        required_keys.append("reference")
    if need_vh:
        required_keys.append("vh")
    missing = [f"{k}: {paths[k]}" for k in required_keys if paths[k] is None or not paths[k].exists()]
    if missing:
        raise SystemExit("缺少前置模型：\n  " + "\n  ".join(missing))
    policy = load_policy(paths["policy_init"], device)
    reference = None
    if kl_ref_mode == "pi0":
        reference = load_policy(paths["reference"], device)
        for p in reference.parameters():
            p.requires_grad_(False)
    critics = None
    if config["critic"]["refresh"]:
        critics = OnlineCritics(paths["vg"], paths["vh"] if train_vh else None, config["critic"], config["seed"], HERE, device)
        print(f"场况模型在线重训：{critics.device}，人类轨迹 {config['critic']['human_fraction']:.0%}", flush=True)
    second = str(pc["second_device"]).strip().lower()
    if second == "auto":
        second_dev = _device(critics.device) if critics is not None else None
    else:
        second_dev = None if second in ("", "none") else _device(second)
    if second_dev is not None and (second_dev == device or second_dev.type != "cuda"):
        second_dev = None
    score_dev = second_dev or device
    vg = load_teacher(paths["vg"], score_dev)
    vh = load_selfview(paths["vh"], score_dev) if (need_vh and paths["vh"] is not None) else None
    grp = load_grp(paths["grp"], device)
    if second_dev is not None:
        print(f"第二张卡 {second_dev}：打分时算 V_g / V_h，PPO 每个小批算一半", flush=True)
    league = League.from_config(config["league"], HERE)
    league.validate()
    optimizer = torch.optim.AdamW(policy.parameters(), lr=pc["lr"], weight_decay=pc["weight_decay"])
    ema = None
    if pc["ema_decay"] > 0 or kl_ref_mode == "ema":
        ema = copy.deepcopy(policy).eval()
        for p in ema.parameters():
            p.requires_grad_(False)
    if kl_ref_mode == "ema":
        reference = ema

    start = 0
    last_path = out / "last.pt"
    if args.resume and last_path.exists():
        ck = torch.load(last_path, map_location=device, weights_only=False)
        policy.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        league.load_state(ck["league"])
        rng.setstate(ck["rng"])
        start = ck["iteration"]
        if ema is not None and "ema" in ck:
            ema.load_state_dict(ck["ema"])
        crit_path = out / "critics_last.pt"
        if critics is not None and crit_path.exists():
            critics.load_state_dict(torch.load(crit_path, map_location=critics.device, weights_only=False))
            critics.sync(vg, vh)
        print(f"从 {last_path} 续训：第 {start} 次迭代")
    (out / "run_meta.json").write_text(json.dumps({"config": config, "paths": {k: str(v) for k, v in paths.items()},
                                                   "device": str(device), "torch": torch.__version__,
                                                   "cuda_graph": device.type == "cuda" and not os.environ.get("MJ_NO_CUDA_GRAPH")},
                                                  ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if device.type == "cuda" and os.environ.get("MJ_NO_CUDA_GRAPH"):
        print("注意：MJ_NO_CUDA_GRAPH 已设，对局推理不用 CUDA Graph（对局与推演会慢很多、线程互相抢 GIL）", flush=True)
    multi_set = bool(rc["multi_settlement"])
    if multi_set:
        print(f"多目标自对弈（rl_v6）：优势 {pc['advantage']}，KL 参照 {kl_ref_mode}，"
              f"每次迭代 {rc['tables_per_iter'] or rc['seeds_per_iter']} 桌，"
              f"外部锚点 {[o.name for o in league.external_opponents()]}，评估对手 {[o.name for o in league.eval_opponents()]}",
              flush=True)
    else:
        print(f"自对弈：优势 {pc['advantage']}，每次迭代 {rc['seeds_per_iter']} 个种子 × 4 局，"
              f"对手池 {[o.name for o, _ in league.train_pool()]}，评估对手 {[o.name for o in league.eval_opponents()]}", flush=True)

    total = sc["iterations"] if not args.max_iters else min(sc["iterations"], start + args.max_iters)
    per = max(1, rc["seeds_per_iter"] // rc["opponents_per_iter"])
    n_slots = max(1, int(rc["play_threads"]))
    pd = rc["play_devices"]
    play_devices = [_device(d) for d in (pd.split(",") if isinstance(pd, str) else pd) if str(d).strip()]
    # 只有一张卡（本机）时，配置里的 cuda:1 退回学习者那张卡
    play_devices = [d if d.type != "cuda" or (device.type == "cuda" and d.index < torch.cuda.device_count()) else device
                    for d in play_devices] or [device]
    slot_devices = [play_devices[k % len(play_devices)] for k in range(n_slots)]
    # 学习者的推理引擎每个对局线程一个，只建一次：CUDA Graph 读的是参数所在的显存，PPO 原地更新权重后图仍然有效。
    # 别的卡上的线程用学习者的副本，每次 PPO 之后原地拷一次权重
    replicas = {d: copy.deepcopy(policy).to(d).eval() for d in set(slot_devices) if d != device}
    for m in replicas.values():
        for p in m.parameters():
            p.requires_grad_(False)
    learners = [PolicyEngine(replicas.get(d, policy), d, name="learner", temperature=rc["temperature"])
                for d in slot_devices]
    # 几乎贪心的自对弈（league.self_epsilon）：对手三席用当前权重的另一套引擎实例（每个线程一个），权重与学习者共用、随 PPO 原地更新
    self_greedy = league.self_epsilon is not None
    self_opps = ([PolicyEngine(replicas.get(d, policy), d, name="self", temperature=league.self_temperature,
                               epsilon=league.self_epsilon) for d in slot_devices] if self_greedy else None)
    # PPO 在第二张卡上的那一半：可训练的副本，梯度加回主卡，主卡更新后再把权重拷回来
    twin = copy.deepcopy(policy).to(second_dev) if second_dev is not None else None
    brancher = None
    branch_replay = BranchReplayBuffer(int(bc["replay_iters"])) if bc["enabled"] and int(bc["replay_iters"]) > 0 else None
    if bc["enabled"]:
        from mjeval.config import SYMMETRIC  # noqa: PLC0415

        bdevs = list(dict.fromkeys(slot_devices))
        brancher = Brancher(bc, paths["grp"], {d: replicas.get(d, policy) for d in bdevs}, league, SYMMETRIC,
                            vg_models=vg)
        mode_note = (f"halving k0={bc['k0']}/k1={bc['k1']} H={bc['max_turns']} anchor={bc['anchor_frac']:.0%} backend={bc['backend']}"
                     if bc["halving"] or bc["max_turns"] > 0 else f"每个候选 {bc['k']} 次")
        print(f"分叉推演：{len(brancher.workers)} 个线程（{', '.join(map(str, bdevs))}），{mode_note}，"
              f"每次迭代最多 {bc['budget_jobs']} 次 / {bc['max_seconds']:.0f} 秒", flush=True)
    table_schedule = (TableSchedule(
        anchor_frac_start=rc["anchor_frac_start"], anchor_frac_end=rc["anchor_frac_end"],
        anchor_anneal_iters=rc["anchor_anneal_iters"], hetero_frac=rc["hetero_frac"],
        snapshot_table_frac=rc["snapshot_table_frac"], snapshot_seats_per_table=rc["snapshot_seats_per_table"],
        anchor_learner_seats=rc["anchor_learner_seats"],
    ) if multi_set else None)
    nprng = np.random.default_rng(config["seed"] + start)

    def _rotate_roster(roster: TableRoster, shift: int) -> TableRoster:
        if shift % 4 == 0:
            return roster
        idx = [(s - shift) % 4 for s in range(4)]
        roles = tuple(roster.seat_roles[i] for i in idx)
        sw = roster.seat_weights[idx].copy()
        sp = tuple(roster.snapshot_paths[i] for i in idx)
        l_seats = tuple(s for s in range(4) if roles[s] == "learner")
        return TableRoster(roster.kind, roles, sw, l_seats, roster.anchor_name, sp)

    def play_task(task, slot):
        j, spec, s, k, log_dir = task
        tp = time.time()
        self_play = spec.kind == "self" and not self_greedy  # 学习者坐全部四个座位
        if spec.kind == "self":
            opp = self_opps[slot] if self_greedy else None
        else:
            opp = league.engine(spec, slot_devices[slot], slot=slot)
        with tracer.span("play.py_vs_py", opponent=spec.name, seeds=k):
            g, rank = play(learners[slot], opp, seed_start=s, seed_count=k, key=TRAIN_KEY, log_dir=log_dir,
                           self_play=self_play, self_play_seats=rc["self_play_seats"])
        return g, rank, {"opponent": spec.name, "games": len(g), "start": tp, "sec": time.time() - tp, "slot": slot}

    def play_tables_task(task, slot):
        chunk_idx, items, log_dir, seed_off = task
        tp = time.time()
        with tracer.span("play.tables", games=len(items)):
            g, outcomes = play_tables(learners[slot], items, key=TRAIN_KEY, log_dir=log_dir, league=league,
                                      device=slot_devices[slot], slot=slot, seed_offset=seed_off)
        return g, outcomes, {"opponent": f"tables_{chunk_idx}", "games": len(g), "start": tp, "sec": time.time() - tp, "slot": slot}

    def tick() -> float:
        """阶段计时点：先等 GPU 上排队的计算做完，计时才是这一阶段真实的耗时（每个阶段只同步一次，开销可忽略）。"""
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return time.time()

    phase_rss: dict[str, float] = {}

    def mark(phases: dict, name: str, sync: bool = True):
        """记一个阶段的开始时间与此刻的进程常驻内存：相邻两个阶段的内存差能看出泄漏在哪一段。"""
        phases[name] = tick() if sync else time.time()
        phase_rss[name] = memory_gb()[0]

    greedy = None  # 评估用的贪心学习者引擎，第一次评估时建
    split_hist: list[dict] = []  # 分项诊断（split_pg_gradients）本段训练至今的每次结果
    vs_sum: dict[str, dict] = {}  # compare_gae 的累计量
    exit_code = 0
    for it in range(start, total):
        tracer.heartbeat()
        t0 = time.time()
        # phases：各阶段的开始时间（Unix 秒），与 scripts/profile_server.sh 的资源采样按时间对齐
        phases = {"play": t0}
        phase_rss.clear()
        phase_rss["play"] = memory_gb()[0]
        logs, log_specs, plays, counts, by_opp = [], [], [], {}, {}
        if multi_set:
            n_tables = int(rc["tables_per_iter"] or rc["seeds_per_iter"])
            rosters = table_schedule.sample_batch(
                n_tables, rng, it, external_opponents=league.external_opponents(), snapshots=league.snapshots
            )
            seed0 = rc["seed_base"] + it * n_tables
            game_items: list[tuple[TableRoster, int]] = []
            for ti, roster in enumerate(rosters):
                sd = seed0 + ti
                if roster.kind == "anchor" and rc["anchor_duplicate"]:
                    for rot in range(4):
                        game_items.append((_rotate_roster(roster, rot), sd))
                else:
                    game_items.append((roster, sd))
            chunks_t = []
            parts = min(n_slots, len(game_items))
            base_c, extra_c = divmod(len(game_items), max(1, parts))
            pos_c = 0
            for ci in range(parts):
                sz = base_c + (ci < extra_c)
                if sz:
                    chunks_t.append((ci, game_items[pos_c:pos_c + sz], out / "logs" / f"it{it:05d}_t{ci}", seed0 + pos_c))
                    pos_c += sz
            self_spec_dummy = OpponentSpec("self", "self", "")
            opp_ranks: dict[str, list[float]] = {}
            for _task, (g, outcomes, info) in zip(chunks_t, run_slots(chunks_t, n_slots, play_tables_task)):
                logs += g
                log_specs += [self_spec_dummy] * len(g)
                plays.append(info)
                for gl, (_sc, rks) in zip(g, outcomes):
                    for ls in gl.learner_seats:
                        opp_ranks.setdefault(gl.opponent, []).append(float(rks[ls]) + 1.0)
            by_opp = {k: [float(np.mean(v))] for k, v in opp_ranks.items() if v}
        else:
            specs = league.sample(rng, rc["opponents_per_iter"])
            parts = -(-n_slots // len(specs))  # 每个对手的种子切几份，让每个线程都有活
            tasks = []
            for j, spec in enumerate(specs):
                seed0 = rc["seed_base"] + (it * rc["opponents_per_iter"] + j) * per
                for c, (s, k) in enumerate(split_seeds(seed0, per, parts)):
                    tasks.append((j, spec, s, k, out / "logs" / f"it{it:05d}_{j}_{c}"))
            for (j, spec, *_), (g, rank, info) in zip(tasks, run_slots(tasks, n_slots, play_task)):
                logs += g
                log_specs += [spec] * len(g)
                plays.append(info)
                if spec.kind != "self" or self_greedy:
                    counts[j] = counts.get(j, 0) + np.asarray(rank, float)
            for j, r in counts.items():
                by_opp.setdefault(specs[j].name, []).append(float((r * np.arange(1, 5)).sum() / r.sum()))
        t_play = time.time() - t0

        mark(phases, "encode", sync=False)
        with tracer.span("encode_logs"):
            b, _, st, log_texts = encode_logs(logs, grp, device, threads=rc["encode_threads"], return_texts=True)
        mark(phases, "critic_sync")
        crit_stats = {}
        if critics is not None:  # 上一批的重训和这次对局并行；打分之前同步
            crit_stats = critics.sync(vg, vh)
            atomic_save(critics.state_dict(), out / "critics_last.pt")
        mark(phases, "attach")
        attach_model_outputs(b, policy=policy, reference=reference, vg=vg, vh=vh, temperature=rc["temperature"],
                             autocast_dtype=autocast, chunk=pc["chunk"],
                             top_k=(bc["max_cands"] or b["mask"].shape[1]) if brancher else 0,
                             eval_vh=eval_vh)
        mark(phases, "advantage")
        keep = b["mask"].sum(-1) > 1
        raw = compute_advantage(b, pc["advantage"], pc["gae_lambda"], pc["critic"])
        align, style = alignment(b, vg.perm_utility_self.to(device)), play_style(b)
        adv = normalize(raw, keep) if pc["normalize"] else raw
        branch_stats = {}
        if brancher is not None:
            mark(phases, "branch")
            sel = select_positions(b, bc, nprng)
            limit = None
            if bc["time_frac"] > 0:  # 推演最多占整次迭代的 time_frac：之前已用 T 秒时最多 T·f/(1−f) 秒
                f = min(float(bc["time_frac"]), 0.9)
                limit = min(float(bc["max_seconds"]), (time.time() - t0) * f / (1.0 - f))
            with tracer.span("branch.run"):
                res = brancher.run(logs, log_specs, b, sel, it, max_seconds=limit, texts=log_texts)
            scale = float(raw[keep].std()) if pc["normalize"] else 1.0
            branch_stats = {"uncertain": sel["n_uncertain"], "selected": int(len(sel["rows"])), "done": res["done"],
                            "control_selected": sel.get("control_selected", 0),
                            "explore_selected": sel.get("explore_selected", 0),
                            "jobs": res["jobs"], "errors": res["errors"], "seconds": res["seconds"],
                            "seconds_limit": limit, "stakes": sel.get("n_stakes"),
                            "critical_south": sel.get("n_critical_south"),
                            "early_stopped": res.get("early_stopped", 0),
                            "round2_positions": res.get("round2_positions", 0),
                            "anchor_positions": res.get("anchor_positions", 0),
                            "leaf_count": res.get("leaf_count", 0),
                            "leaf_full_bias": res.get("leaf_full_bias", float("nan")),
                            "leaf_full_corr": res.get("leaf_full_corr", float("nan")),
                            "leaf_full_mae": res.get("leaf_full_mae", float("nan")),
                            "leaf_full_n": res.get("leaf_full_n", 0),
                            **branch_targets(b, sel, res, scale)}
            branch_stats["vs_gae"] = compare_gae(b, raw, scale)
            for k, v in branch_stats["vs_gae"].items():
                acc = vs_sum.setdefault(k, dict.fromkeys(v, 0))
                for f2, x in v.items():
                    acc[f2] += x
            if res["error_examples"]:
                branch_stats["error_examples"] = res["error_examples"]
            # PPO 项（GAE）的权重：推演过的局面为 gae_weight_on_rolled（rl_v3 为 0：只用推演项）；
            # 不确定但没推演到的局面在 gae_on_uncertain 为 False 时为 0（只计 KL）；其余为 1
            uncertain = torch.from_numpy(sel["uncertain"]).to(device)
            pg_w = torch.ones(keep.shape[0], device=device)
            if not bc["gae_on_uncertain"]:
                pg_w[uncertain] = 0.0
            pg_w[b["roll_mask"]] = float(bc["gae_weight_on_rolled"])
            b["pg_w"] = pg_w
            branch_stats["pg_frac"] = float((pg_w * keep).sum() / keep.float().sum().clamp(min=1))
            if res["jobs"] and res["errors"] > 0.05 * res["jobs"]:
                print(f"!! 推演失败 {res['errors']}/{res['jobs']}：{res['error_examples'][:1]}", flush=True)
            del sel, res
        del log_texts
        mark(phases, "ppo")
        t_label = phases["ppo"] - t0 - t_play

        policy.train()
        if twin is not None:
            twin.train()
        n = b["action"].shape[0]
        agg = {}
        accum = max(1, int(pc["accum"]))
        eff = pc["minibatch"] * accum
        want_gns = accum > 1 and pc["noise_scale"]
        gns = {"g_small_sq": [], "g_big_sq": [], "b_small": [], "b_big": []}
        params = [p for p in policy.parameters() if p.requires_grad]
        use_w = int(getattr(policy.cfg, "settlement_dim", 0)) > 0 and "w_self" in b
        use_aux = ((float(pc["aux_belief_coef"]) > 0.0 or float(pc["aux_dealin_coef"]) > 0.0)
                   and (bool(getattr(policy.cfg, "belief_head", False)) or bool(getattr(policy.cfg, "dealin_head", False))))
        split = {}
        if brancher is not None and pc["split_noise"]:
            rows = torch.nonzero(b["roll_mask"] & keep).squeeze(1)
            rows = rows[torch.randperm(len(rows), device=rows.device)[:int(pc["split_max_rows"])]]
            with tracer.span("ppo.split_noise", rows=len(rows)):
                split = split_pg_gradients(policy, b, adv, rows, temperature=rc["temperature"], minibatch=pc["minibatch"],
                                           take=_take, autocast=autocast)
            if split:
                split_hist.append(split)
        with tracer.span("ppo"):
            for ep in range(pc["epochs"]):
                perm = torch.randperm(n, device=device)
                for s0 in range(0, n, eff):
                    big = perm[s0:s0 + eff]
                    denom = keep[big].sum().clamp(min=1).float()  # 每个小批都除以整个有效批的点数，累加即有效批的平均
                    optimizer.zero_grad(set_to_none=True)
                    prev, small_sq, small_n = None, [], []
                    for m0 in range(0, len(big), pc["minibatch"]):
                        idx = big[m0:m0 + pc["minibatch"]]
                        idx_cpu = idx.cpu()
                        h = len(idx) // 2
                        halves = ([(policy, idx_cpu)] if twin is None or len(idx) < 2
                                  else [(policy, idx_cpu[:h]), (twin, idx_cpu[h:])])
                        # 先把两半的数据都拷到各自的卡上，再发起前向：跨卡拷贝要等源卡上排着的计算做完，
                        # 放在第一张卡的前向之后，两张卡就成了先后算
                        parts = []
                        for m, sub in halves:
                            d = next(m.parameters()).device
                            parts.append((m, d, _take(b, sub, d), adv[sub.to(device)].to(d), denom.to(d)))
                        losses, ppo_stats = [], {}  # 不能叫 total：外层的 total 是总迭代数，结束时存快照要用
                        for m, d, c, a, dn in parts:
                            with torch.autocast(d.type, dtype=autocast, enabled=autocast is not None):
                                if use_aux:
                                    logits, aux = m(c["obs"], c["mask"], c["kan_select"],
                                                    w=c["w_self"] if use_w else None, return_aux=True)
                                elif use_w:
                                    logits, aux = m(c["obs"], c["mask"], c["kan_select"], w=c["w_self"]), None
                                else:
                                    logits, aux = m(c["obs"], c["mask"], c["kan_select"]), None
                            loss, stats = ppo_loss(logits.float(), c, a, temperature=rc["temperature"], clip=pc["clip"],
                                                   kl_coef=pc["kl_coef"], ent_coef=pc["ent_coef"], denom=dn,
                                                   branch_weight=bc["weight"], aux=aux,
                                                   aux_belief_coef=float(pc["aux_belief_coef"]),
                                                   aux_dealin_coef=float(pc["aux_dealin_coef"]))
                            losses.append(loss)
                            for k, v in stats.items():
                                ppo_stats[k] = ppo_stats.get(k, 0) + v.to(device)
                        if twin is not None:
                            twin.zero_grad(set_to_none=True)
                        torch.autograd.backward(losses)  # 两张卡的反向同时进行
                        if len(halves) > 1:
                            with torch.no_grad():
                                for p, q in zip(policy.parameters(), twin.parameters()):
                                    if q.grad is not None:
                                        g = q.grad.to(device)
                                        p.grad = g if p.grad is None else p.grad.add_(g)
                        for k, v in ppo_stats.items():  # 各小批的统计量都按有效批归一，加起来才是有效批上的值
                            agg.setdefault(k, {}).setdefault((ep, s0), []).append(v)
                        if want_gns:
                            with torch.no_grad():
                                cur = [p.grad for p in params]
                                if all(g is not None for g in cur):
                                    kn = float(keep[idx].sum())
                                    delta = cur if prev is None else [g - q for g, q in zip(cur, prev)]
                                    scale = float(denom) / max(kn, 1.0)  # 这个小批自己的平均梯度 = 增量 × 有效批点数 / 小批点数
                                    small_sq.append(_sq_norm(delta) * scale * scale)
                                    small_n.append(kn)
                                    prev = [g.clone() for g in cur]
                    if want_gns and len(small_sq) > 1:
                        gns["g_small_sq"].append(float(np.mean(small_sq)))
                        gns["b_small"].append(float(np.mean(small_n)))
                        gns["g_big_sq"].append(_sq_norm([p.grad for p in params if p.grad is not None]))
                        gns["b_big"].append(float(denom))
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), pc["grad_clip"])
                    optimizer.step()
                    if twin is not None:
                        with torch.no_grad():
                            for p, q in zip(policy.parameters(), twin.parameters()):
                                q.copy_(p)
            # 可选短窗口分叉回放（replay_iters > 0）
            if branch_replay is not None and len(branch_replay) > 0:
                rb = branch_replay.sample_batch(pc["minibatch"], device, nprng)
                if rb is not None:
                    optimizer.zero_grad(set_to_none=True)
                    with torch.autocast(device.type, dtype=autocast, enabled=autocast is not None):
                        if use_w and "w_self" in rb:
                            r_logits = policy(rb["obs"], rb["mask"], rb["kan_select"], w=rb["w_self"]).float()
                        else:
                            r_logits = policy(rb["obs"], rb["mask"], rb["kan_select"]).float()
                    r_loss = float(bc["replay_weight"]) * branch_replay_loss(r_logits, rb, clip=pc["clip"])
                    r_loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), pc["grad_clip"])
                    optimizer.step()
                    if twin is not None:
                        with torch.no_grad():
                            for p, q in zip(policy.parameters(), twin.parameters()):
                                q.copy_(p)
            if branch_replay is not None:
                branch_replay.push(b)
        # 每个有效批的统计量 = 其各小批之和；迭代的统计量 = 各有效批的平均
        agg = {k: [torch.stack(parts).sum() for parts in v.values()] for k, v in agg.items()}
        noise = {}
        if gns["g_big_sq"]:
            g2, sig = noise_scale(float(np.mean(gns["g_small_sq"])), float(np.mean(gns["b_small"])),
                                  float(np.mean(gns["g_big_sq"])), float(np.mean(gns["b_big"])))
            noise = {"g2": g2, "trace_sigma": sig, "b_simple": sig / g2 if g2 > 0 else float("inf"),
                     "b_small": float(np.mean(gns["b_small"])), "b_big": float(np.mean(gns["b_big"])),
                     "g_small_sq": float(np.mean(gns["g_small_sq"])), "g_big_sq": float(np.mean(gns["g_big_sq"])),
                     "steps": len(gns["g_big_sq"])}
        policy.eval()
        with torch.no_grad():
            for m in replicas.values():
                m.load_state_dict(policy.state_dict())  # 原地拷贝：副本上录好的 CUDA Graph 仍然有效
            if ema is not None:
                for e, p in zip(ema.state_dict().values(), policy.state_dict().values()):
                    if e.is_floating_point():
                        e.lerp_(p, 1.0 - pc["ema_decay"])
                    else:
                        e.copy_(p)
        mark(phases, "submit")
        if critics is not None:
            critics.submit(b)
        if not sc["keep_logs"]:
            shutil.rmtree(out / "logs", ignore_errors=True)
        mark(phases, "record", sync=False)

        # 信息运气与摸牌运气的大小：U(V_g) − U(V_h) 与 u_end − U(V_g)
        info_luck_rms = (float((b["u_vg"] - b["u_vh"])[keep].pow(2).mean().sqrt())
                         if "u_vh" in b else float("nan"))
        record = {
            "iteration": it + 1, **st,
            "opponent_avg_rank": {k: float(np.mean(v)) for k, v in by_opp.items()},
            "adv_raw_mean": float(raw[keep].mean()), "adv_raw_std": float(raw[keep].std()),
            "info_luck_rms": info_luck_rms,
            "chance_luck_rms": float((b["u_end"] - b["u_vg"])[keep].pow(2).mean().sqrt()),
            "align": align, "play": style, "critic": crit_stats, "branch": branch_stats,
            **{k: float(torch.stack(v).mean()) for k, v in agg.items()},
            "sec_play": t_play, "sec_label": t_label, "sec_total": time.time() - t0,
            "phases": phases, "plays": plays, "phase_rss_gb": dict(phase_rss), "grad_noise": noise,
            "split_grad": split,
        }
        record["rss_gb"], record["ram_available_gb"] = memory_gb()
        if record["ram_available_gb"] < 12:
            print(f"!! 系统可用内存只剩 {record['ram_available_gb']:.1f} GB：调小 rollout.seeds_per_iter 或 critic.pool_shards", flush=True)
        del b, c  # 整批观测（服务器上约 6 GB）在下一次对局前释放；重训线程手里只有抽出的紧凑小批
        # 把 glibc 各线程堆里已释放的内存还给系统；trim 后的常驻内存仍逐次上涨，说明是真泄漏而不是碎片
        record["rss_trim_gb"] = release_memory()
        if sc["memory_every"] and (it + 1) % sc["memory_every"] == 0:
            with tracer.span("memory_snapshot"):
                tracer.memory(it + 1)
        refresh_note = (f" / 上一批重训 {crit_stats['seconds']:.0f}s（主线程空等 {crit_stats['main_wait_seconds']:.0f}s）"
                        if crit_stats.get("seconds") else "")
        if crit_stats.get("oom_retried") or crit_stats.get("oom_skipped"):
            refresh_note += f"（显存不足：重试 {crit_stats['oom_retried']} 批、跳过 {crit_stats['oom_skipped']} 批）"
        if noise:
            print(f"   梯度噪声尺度 B_simple {noise['b_simple']:,.0f}（有效批 {noise['b_big']:,.0f}、{noise['steps']} 次更新）",
                  flush=True)
        if split_hist and (it + 1) % 10 == 0:  # 分项诊断：本段训练至今累计
            ss = summarize_split(split_hist)
            vs = summarize_compare(vs_sum)
            print(f"   分项（{ss['iterations']} 次迭代累计）：B_simple GAE {ss['gae']['b_simple']:,.0f} / 推演 {ss['roll']['b_simple']:,.0f}"
                  f"  扣噪声余弦 {ss['cos']:+.3f}  |  GAE − 推演（按动作）"
                  + "  ".join(f"{k} {v['diff']:+.4f}±{1.96 * v['diff_se']:.4f}（{v['n']}）" for k, v in vs.items()), flush=True)
        if branch_stats.get("cands_mean"):
            bs = branch_stats
            drift_note = (f"  叶子漂移 bias={bs['leaf_full_bias']:+.4f} corr={bs['leaf_full_corr']:.3f} (n={bs['leaf_full_n']})"
                          if bs.get("leaf_full_n", 0) > 0 else "")
            print(f"   推演 {bs['positions']}/{bs['uncertain']} 个不确定局面、{bs['jobs']} 次（失败 {bs['errors']}）"
                  f" {bs['seconds']:.0f}s  |A| {bs['adv_abs_mean']:.4f}  首选优势 {bs['top_adv_mean']:+.4f}"
                  f"  首选非最好 {bs['top_not_best']:.2f}  拆半遗憾 {bs['split_regret']:+.4f}"
                  f"  推演项 {record.get('branch_obj', float('nan')):+.4f}  PPO 项占 {bs['pg_frac']:.2f}{drift_note}", flush=True)
        vh_gap = align["vh"]["end_gap"] if "vh" in align else float("nan")
        print(f"it {it + 1}/{total}  对局 {st['games']}  样本 {st['samples']}  学习者平均顺位 {st['avg_rank']:.3f}"
              f"  A({pc['advantage']}) {record['adv_raw_mean']:+.4f}±{record['adv_raw_std']:.4f}"
              f"  KL(π‖ref) {record['kl_ref']:.4f}  熵 {record['entropy']:.3f}  clip {record['clip_frac']:.3f}"
              f"  局末差 V_g {align['vg']['end_gap']:+.4f} V_h {vh_gap:+.4f}"
              f"  和了 {style['win']:.3f} 放铳 {style['deal_in']:.3f} 立直 {style['riichi']:.3f} 副露 {style['call']:.3f}"
              f" 12巡听牌 {style['tenpai_turn12']:.3f}"
              f"  用时 对局 {t_play:.0f}s / 标签 {t_label:.0f}s / 共 {record['sec_total']:.0f}s"
              f"{refresh_note}  内存 {record['rss_gb']:.1f} GB（可用 {record['ram_available_gb']:.0f} GB）", flush=True)

        mark(phases, "snapshot_eval", sync=False)
        if (it + 1) % sc["snapshot_every"] == 0:
            snap = out / "snapshots" / f"it{it + 1:05d}.pt"
            save_policy(policy, snap, it + 1)
            if ema is not None:
                ema_snap = out / "snapshots" / f"it{it + 1:05d}_ema.pt"
                save_policy(ema, ema_snap, it + 1, {"ema_decay": pc["ema_decay"]})
                league.add_snapshot(ema_snap if multi_set else snap)
            else:
                league.add_snapshot(snap)
            if critics is not None:
                critics.save_snapshot(out / "critics", it + 1, atomic_save)
        # 最后一次评估只在真正训练完（schedule.iterations）时做；--max-iters 截断的跑通测试不评估
        if (it + 1) % sc["eval_every"] == 0 or it + 1 == sc["iterations"]:
            if greedy is None:  # 只建一次：每个引擎有自己的锁页缓冲区和 CUDA Graph，每次评估都新建会占着内存不放
                w_eval = SYM_RANK if int(getattr(policy.cfg, "settlement_dim", 0)) > 0 else None
                greedy = [PolicyEngine(replicas.get(d, policy), d, name="learner_greedy", temperature=0.0, w=w_eval)
                          for d in slot_devices]
            record["eval"] = {}
            for spec in league.eval_opponents():
                champs = [league.engine(spec, d, slot=k) for k, d in enumerate(slot_devices)]
                r = duplicate_eval(greedy, champs, seed_start=sc["eval_seed_start"],
                                   n_seeds=sc["eval_seeds"], block=sc["eval_block"], log_root=out)
                record["eval"][spec.name] = r
                st = r["style"]
                print(f"== 评估 vs {spec.name}：平均顺位 {r['avg_rank']:.4f} ± {r['ci95']:.4f}（{r['games']} 局）"
                      f"  和了 {st['win']:.3f} 放铳 {st['deal_in']:.3f} 立直 {st['riichi']:.3f} 副露 {st['call']:.3f}"
                      f"  副露局 和了 {st['open']['win']:.3f} 放铳 {st['open']['deal_in']:.3f} 平均 {st['open']['delta']:+.0f} 点",
                      flush=True)
        phases["end"] = time.time()
        record["phase_rss_gb"]["end"] = memory_gb()[0]
        with (out / "metrics.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        atomic_save({"model": policy.state_dict(), "config": policy.cfg.to_dict(), "kind": "policy_rl",
                     "iteration": it + 1, "optimizer": optimizer.state_dict(), "league": league.state(),
                     "rng": rng.getstate(), **({"ema": ema.state_dict()} if ema is not None else {})}, last_path)
        if ema is not None:
            save_policy(ema, out / "ema_last.pt", it + 1, {"ema_decay": pc["ema_decay"]})
        if args.hours and time.time() - t_start > args.hours * 3600:
            print(f"到达时间上限 {args.hours:g} 小时：第 {it + 1} 次迭代后停（--resume 续训）", flush=True)
            break
        if args.deadline and time.time() > args.deadline:
            print(f"到达截止时刻：第 {it + 1} 次迭代后停", flush=True)
            break
        if it + 1 < total and record["ram_available_gb"] < sc["min_ram_gb"]:
            print(f"!! 系统可用内存 {record['ram_available_gb']:.1f} GB < {sc['min_ram_gb']} GB：存好断点后退出"
                  f"（退出码 {RAM_EXIT}），重跑同一条命令续训", flush=True)
            exit_code = RAM_EXIT
            break
    finished = it + 1 if start < total else start
    if critics is not None:  # 最后一批的重训
        critics.sync(vg, vh)
        atomic_save(critics.state_dict(), out / "critics_last.pt")
        critics.save_snapshot(out / "critics", finished, atomic_save)
    if finished >= sc["iterations"]:
        (out / "DONE").write_text(f"iterations {total}\n", encoding="utf-8")
    tracer.memory(finished)
    tracer.close()
    print("完成。")
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == "__main__":
    main()
