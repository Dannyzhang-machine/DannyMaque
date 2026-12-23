# DannyMaque · 赤枢

立直麻将 AI 研究项目与配套桌面决策辅助软件（**赤枢 / ChiShu**）。

> **许可提示**：本项目代码与安装包采用 **PolyForm Noncommercial License 1.0.0**（严格禁止一切商业用途），随附自训模型权重采用 **CC BY-NC-ND 4.0**（署名、非商业、禁止未经授权的衍生再分发）。详情见 [LICENSE](LICENSE) 与 [software/THIRD_PARTY.md](software/THIRD_PARTY.md)。

---

## 快速下载（Windows 安装包与模型）

请前往 [**Releases (`v1.0.2` · 最新)**](https://github.com/Dannyzhang-machine/DannyMaque/releases/latest) 下载：

| 发布文件 | 说明 | 大小 |
|---|---|---:|
| **`DannyMaque-Setup-v1.0.2.exe`** | **Windows 一键安装包**（已内置 Release 版主程序、WinDivert 2.2.2 驱动、独立推理组件及全部 4 份「牛刀小试」自训模型；v1.0.2 新增极简模式、浅色彩虹渐变 UI、客户端发包闭环确认与自动补点、虚拟机渲染延迟与持续按压优化） | ~164 MB |
| `NiuDaoXiaoShi_v1.pt` | **牛刀小试模型（默认主力策略 $\pi^\dagger$）**——当前自训综合最强版本，6 模型 48,000 局循环赛第 1 名（均顺 `2.4752`，放铳率 `12.27%`） | 54.4 MB |
| `NiuDaoXiaoShi_Saint3_v1.pt` | **牛刀小试·雀圣守备版**——针对雀圣三星避四规则训练，段位分第 1 名（放铳率 `10.69%`），可在设置中一键切换 | 54.4 MB |
| `NiuDaoXiaoShi_Situation_Vh.pt` | **牛刀小试·场况与读牌模型 $V_h$**——终局顺位概率、动作后预计顺位、三家听牌概率与放铳估计 | 58.3 MB |
| `NiuDaoXiaoShi_Prior_GRP.pt` | **牛刀小试·顺位先验模型 GRP**——半庄开局顺位先验分布 | 2.35 MB |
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
│   │   ├── auto_discard.rs      # 16:9 牌桌几何映射 + 拟人延迟/离散 + 发包闭环确认与自动补点
│   │   ├── codex_fake_model.rs  # 零 Token 内置 Codex 本地假模型 + Computer Use 持续按压适配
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
