"""场况模型（自身视角价值模型 V/Q）。

只看玩家当时看得到的信息，估计“按人类这样继续打下去，这个半庄最后四家名次会怎样”：

- V(s)：决策前局面的最终排列分布（24 类）及辅助量；
- Q(s,a)：同一局面提交动作 a 后的最终排列分布、当前窗口放铳概率、本局 ΔΦ。
  A = E[U|Q(s,a)] − E[U|V(s)] 用于之后筛选/加权人类操作（交叉拟合，见 README）。

包内模块：

- preprocess  按 GRP 的去重与划分把原始牌谱打成压缩块，并用冻结的 GRP 计算每局 Φ
- data        Rust 扩展 mjvalue_rs 的多线程样本流 + 标签查表 + 预取到 GPU
- model       B0（局面卷积）/ B1（局面卷积 + 事件 Transformer 交叉注意力融合）与损失
- autotune    实测 CPU 编码吞吐、GPU 训练吞吐与显存，决定批量、学习率、线程数与样本复用次数
- train       训练入口（单卡 / torchrun 多卡 DDP、断点续训、早停）
- evaluate    指标、GRP 基线对比、分层、温度校准、优势值合理性检查
- report / export / predict
"""

import sys
from pathlib import Path

DATA_SCHEMA_VERSION = 1


def load_ext():
    """导入 Rust 扩展；缺失时给出构建命令。"""
    try:
        from . import mjvalue_rs  # noqa: PLC0415
    except ImportError as error:
        raise ImportError("缺少 Rust 扩展 mjvalue_rs：在 training/value 目录运行 bash scripts/build_rust.sh"
                          "（Windows: powershell scripts/build_rust.ps1）") from error
    if mjvalue_rs.SCHEMA_VERSION != DATA_SCHEMA_VERSION:
        raise ImportError(f"mjvalue_rs schema {mjvalue_rs.SCHEMA_VERSION} 与 Python {DATA_SCHEMA_VERSION} 不一致，请重新构建")
    return mjvalue_rs


def import_mjgrp():
    """复用同级 training/grp 的 mjgrp（GRP 数据、模型、排列表）。"""
    grp_root = Path(__file__).resolve().parents[2] / "grp"
    if str(grp_root) not in sys.path:
        sys.path.insert(0, str(grp_root))
    import mjgrp  # noqa: PLC0415

    return mjgrp
