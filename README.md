# DannyMaque · 赤枢

立直麻将 AI 研究项目与配套桌面决策辅助软件（**赤枢 / ChiShu**）。

> **许可提示**：本项目代码与安装包采用 **PolyForm Noncommercial License 1.0.0**（严格禁止一切商业用途），随附自训模型权重采用 **CC BY-NC-ND 4.0**（署名、非商业、禁止未经授权的衍生再分发）。详情见 [LICENSE](LICENSE) 与 [software/THIRD_PARTY.md](software/THIRD_PARTY.md)。

---

## 快速下载（Windows 安装包与模型）

请前往 [**Releases (`v1.0.0`)**](https://github.com/Dannyzhang-machine/DannyMaque/releases/tag/v1.0.0) 下载：

| 发布文件 | 说明 | 大小 |
|---|---|---:|
| **`DannyMaque-Setup-v1.0.0.exe`** | **Windows 一键安装包**（已内置 Release 版主程序、WinDivert 2.2.2 驱动、独立推理组件及三份主力自训模型） | ~130 MB |
| `rl_it240_20261124.pt` | 主力强化学习出牌策略模型 $\pi^\dagger$（已内置在安装包中） | 54.4 MB |
| `saint3_it200_20261124.pt` | 备选出牌策略模型 Saint-3（可下载后在软件设置中切换） | 54.4 MB |
| `vh_v2_20261016.pt` | 自身视角场况与读牌模型 $V_h$（已内置在安装包中） | 58.3 MB |
| `grp_v1_20261013.pt` | 半庄终局顺位先验模型 GRP（已内置在安装包中） | 2.35 MB |
| `SHA256SUMS.txt` | 所有发布文件的 SHA-256 校验值 | — |

---

## 仓库结构

本项目采用模块化规划，目前先发布桌面端软件、核心架构源码与自训模型权重，训练管线与研究实验代码将在后续整理发布：

```text
DannyMaque/
├── LICENSE                      # 非商业开源协议（PolyForm NC 1.0.0 + 模型 CC BY-NC-ND 4.0）
├── README.md                    # 项目总览（本文件）
├── software/                    # 赤枢桌面端：使用文档、核心机制源码、打包配置与许可证
│   ├── README.md                # ★ 完整安装使用指南、手动配置步骤与系统设计思路详解
│   ├── THIRD_PARTY.md           # 第三方组件来源与许可说明
│   ├── licenses/                # Akagi / Mortal / WinDivert 原始许可证全文
│   ├── configs/
│   │   └── config.example.toml  # 默认配置模板
│   ├── core/                    # 精选核心源码（展示关键实现思路，非完整桌面工程）
│   │   ├── windivert.rs         # WinDivert 2.2.2 进程级透明流量重定向
│   │   ├── auto_discard.rs      # 16:9 牌桌几何映射 + 实采拟人延迟/离散 + HTTP POST
│   │   ├── codex_fake_model.rs  # 零 Token 内置 Codex 本地假模型 + Computer Use 适配
│   │   ├── human_telemetry.rs   # 只读人类点击特征采集（时间 / 位置 / 轨迹）
│   │   └── chishu_models.py     # 自训模型（π / V_h / GRP）PyTorch + CUDA Graph 推理封装
│   ├── scripts/
│   │   └── setup-model.ps1      # Python 模型推理环境初始化脚本
│   └── packaging/
│       └── DannyMaque.iss       # Inno Setup 6 Windows 安装包构建脚本
└── training/                    # （规划中）后续发布自训策略/场况/GRP 训练与评估代码
```

---

## 下一步阅读

- **安装、首次手动配置、日常使用与完整设计思路**：请直接阅读 [**software/README.md**](software/README.md)。
- **版权与非商业约束**：请先确认 [**LICENSE**](LICENSE) 与 [**software/THIRD_PARTY.md**](software/THIRD_PARTY.md)。
