# 第三方组件与许可声明

本项目（赤枢 · DannyMaque）的原创代码与自训模型权重分别采用 **PolyForm Noncommercial License 1.0.0** 与 **CC BY-NC-ND 4.0**（见根目录 [LICENSE](../LICENSE)）。软件在运行与构建过程中使用或参考了以下第三方开源组件，各组件均保留其原始许可证：

## 1. Akagi（Apache License 2.0）

- 上游项目：[shinkuan/Akagi](https://github.com/shinkuan/Akagi)
- 涉及部分：本地 MITM 代理框架、雀魂/天凤协议桥接、mjai 事件流结构、游戏内 16:9 画布标定坐标参考。
- 原始许可证与声明保存于：[licenses/Akagi-Apache-2.0.txt](licenses/Akagi-Apache-2.0.txt)、[licenses/Akagi-NOTICE.txt](licenses/Akagi-NOTICE.txt)。

## 2. WinDivert 2.2.2（LGPL-3.0 / GPL-2.0 双重许可）

- 上游项目：[basil00/Divert v2.2.2-A](https://github.com/basil00/Divert/releases/tag/v2.2.2)
- 涉及文件：官方签名驱动 `WinDivert.dll` 与 `WinDivert64.sys`，由赤枢在运行时通过 `LoadLibraryW` 动态加载，仅用于 Windows 下的雀魂桌面端进程级透明流量重定向。
- 原始许可证全文保存于：[licenses/WinDivert-LICENSE.txt](licenses/WinDivert-LICENSE.txt)。

## 3. Mortal / libriichi（AGPL-3.0）

- 上游项目：[Equim-chan/Mortal](https://github.com/Equim-chan/Mortal)
- 涉及部分：安装包内推理子进程兼容层（`mortal_model.py`、`mortal_engine.py`、`libriichi.pyd`），用于复用 v4 观测编码与 46 维动作空间接口，并通过独立子进程 stdin/stdout 与桌面主程序通信。
- 原始许可证全文保存于：[licenses/Mortal-AGPL-3.0.txt](licenses/Mortal-AGPL-3.0.txt)。

## 4. 自训模型权重（CC BY-NC-ND 4.0）

- 发布包内置及 Release 附带的「牛刀小试」系列权重 `NiuDaoXiaoShi_v1.pt`、`NiuDaoXiaoShi_Saint3_v1.pt`、`NiuDaoXiaoShi_Situation_Vh.pt`、`NiuDaoXiaoShi_Prior_GRP.pt` 为本项目自行训练的权重文件，受根目录 [LICENSE](../LICENSE) 第二部分（CC BY-NC-ND 4.0）保护，严禁商业使用及未经授权的衍生再分发。
- 安装包及公开仓库**不包含**任何第三方未核实来源的外部权重文件。

## 5. 界面素材说明

- 安装包桌面界面中用于手牌展示的 37 张静态 SVG 牌面图标来源于 Akagi-NG 发行包中的静态矢量资源（不含脚本）；公开源码仓库不包含该部分静态资源。
