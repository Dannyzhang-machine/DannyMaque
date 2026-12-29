"""出牌模型的自对弈强化学习（v2 最后一步）。

整体流程（一次迭代）：

    对手池抽对手 → libriichi 对战（1v3，每个种子 4 局、学习者轮流坐四个座位）→ mjai 牌谱
    → mjvalue_rs 编码学习者座位的轨迹（v4 观测 + 特权观测 + 事件）→ 冻结 GRP 给局况与局终标签
    → 冻结 V_g / V_h 给价值 → 优势（mc / gae / skill 可切换）→ PPO + KL(π‖π₀) 更新出牌模型
    → 定期存快照进对手池；定期对留出的评估对手做 duplicate 1v3

包内模块：

- engines   对局用的推理封装：我们的出牌模型（PolicyEngine）与 Mortal 系权重（MortalOpponent），
            接口与 libriichi 的 Python agent 约定一致（react_batch）
- league    对手池：按比例抽对手、历史快照、只用于评估的留出对手
- rollout   libriichi 对战 → 牌谱清单（学习者座位、对手、种子）
- labels    自对弈牌谱 → 训练批：编码、GRP 标签、V_g / V_h / π₀ 的输出
- advantage 三种优势估计
- ppo       PPO 截断目标 + KL(π‖π₀) + 熵
- evaluate  duplicate 1v3 评估，按种子块配对的置信区间
- train_rl  训练入口
"""

from __future__ import annotations

import importlib.util
import sys
import threading
from pathlib import Path

TRAINING = Path(__file__).resolve().parents[2]
REPO = TRAINING.parent
MORTAL_DIR = REPO / "utils"
LOCAL_LIBRIICHI = Path(__file__).resolve().parent  # scripts/build_libriichi.sh 把 libriichi 放在这里


def import_deps():
    """复用同级的 mjvalue（数据、价值模型）、mjpolicy（出牌模型）、mjgrp（GRP）。"""
    for sub in ("value", "policy", "grp"):
        root = str(TRAINING / sub)
        if root not in sys.path:
            sys.path.insert(0, root)
    import mjvalue  # noqa: PLC0415

    mjvalue.import_mjgrp()


# 几个对局线程可能同时第一次加载 libriichi（rollout.play、League.engine → Mortal 网络定义）。不加锁时扩展模块会被初始化两次，
# 第二次初始化日志时 panic（SetLoggerError，rl_v5 3090 第 3 段），另一个线程还可能拿到 sys.modules 里没初始化完的模块
_LOAD_LOCK = threading.RLock()


def load_libriichi():
    """libriichi（Mortal 的 Rust 库，与 mjvalue_rs 固定在同一上游提交）。

    查找顺序：已导入的 → 本包目录里构建的（服务器：scripts/build_libriichi.sh）→ 软件里的 libriichi.pyd（Windows 本机）。
    """
    with _LOAD_LOCK:
        return _load_libriichi()


def _load_libriichi():
    if "libriichi" in sys.modules:
        return sys.modules["libriichi"]
    candidates = sorted(LOCAL_LIBRIICHI.glob("libriichi*.so")) + sorted(LOCAL_LIBRIICHI.glob("libriichi*.pyd"))
    candidates.extend(sorted((REPO / "train" / "mjselfplay").glob("libriichi*.pyd")))
    candidates.extend(sorted((REPO / "train" / "mjselfplay").glob("libriichi*.so")))
    for path in candidates:
        if path.exists():
            spec = importlib.util.spec_from_file_location("libriichi", path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["libriichi"] = module
            spec.loader.exec_module(module)
            return module
    raise ImportError("找不到 libriichi：在 training/selfplay 目录运行 bash scripts/build_libriichi.sh")


def load_mortal_model_module():
    """软件里的 Mortal 网络定义（Brain / DQN），按文件加载，不把软件目录加入 sys.path。"""
    with _LOAD_LOCK:
        return _load_mortal_model_module()


def _load_mortal_model_module():
    if "mortal_model" in sys.modules:
        return sys.modules["mortal_model"]
    load_libriichi()  # mortal_model 导入 libriichi.consts
    spec = importlib.util.spec_from_file_location("mortal_model", MORTAL_DIR / "mortal_model.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["mortal_model"] = module
    spec.loader.exec_module(module)
    return module
