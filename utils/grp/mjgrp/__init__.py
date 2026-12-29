"""GRP: 半庄最终顺位预测（Game Rank Predictor）。

输入每局开始时的公开边界（场次、本场、供托、四家点数），输出四家最终名次的 24 种排列概率。
包内模块：

- extract     从一份完整 MJAI 牌谱抽取边界序列与最终名次，并做一致性校验
- preprocess  并行扫描原始归档，去重、按时间划分，写出紧凑的 npz 数据集
- model       模型结构（因果 Transformer 主线 + 只看当前局的 MLP 对照）
- train       训练入口，支持 torchrun 多卡 DDP
- evaluate    验证/测试指标、校准与边界局面检查
- predict     推理接口，供后续 π / V_full 计算顺位势函数使用
"""

DATA_SCHEMA_VERSION = 1
