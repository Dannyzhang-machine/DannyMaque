"""出牌模型 π₀：模仿人类出牌（行为克隆）。

输入输出与软件里的 Mortal 相同：libriichi v4 观测 (1012, 34) + 46 维合法掩码 → 46 维动作打分。
π₀ 的打分是“鳳凰卓/王座间的人类在这个局面选每个合法动作的概率”的对数（温度校准后），
软件对合法动作做 softmax 得到的百分比因此就是这个概率，而不是把 Q 值硬转成概率。

包内模块：

- model     结构（与场况模型共用的分花色残差卷积主干 + 逐动作打分头）、损失
- metrics   按决策类型分层的准确率 / NLL、立直率与鸣牌率对比、置信度校准
- train_bc  训练入口（单卡 / torchrun 多卡 DDP、断点续训、早停、温度校准）
- engine    推理封装，`react_batch(obs, masks, invisible_obs)` 与软件里 MortalEngine 的调用方式相同

数据直接复用场况模型的预处理结果与 Rust 样本流（training/value/data、mjvalue_rs）。
"""

import sys
from pathlib import Path


def import_mjvalue():
    """复用同级 training/value 的 mjvalue（数据、Rust 样本流、主干网络组件）。"""
    value_root = Path(__file__).resolve().parents[2] / "value"
    if str(value_root) not in sys.path:
        sys.path.insert(0, str(value_root))
    import mjvalue  # noqa: PLC0415

    mjvalue.import_mjgrp()
    return mjvalue
