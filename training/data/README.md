# 牌谱数据工程

本目录负责原始牌谱的下载、SHA256 校验、来源审计、严格解析和玩家视角样本；各模型的训练代码在同级的 `grp/`、`value/` 等目录。

**正式训练实际用的数据路径**
- 下载：`scripts/download_data.py`（固定版本 + SHA256），原始归档放在 `pretrain_data/raw/`（不进 git）。
- GRP：`training/grp` 的 `mjgrp.preprocess` 从这些归档抽取局边界，得到 906,115 场去重牌局和按平台、按时间的划分（`grp_v1.npz`）。
- 场况模型、π₀、强化学习的人类轨迹：`training/value` 的 `mjvalue.preprocess` 沿用同一划分打包牌谱，训练时由 Rust 扩展回放编码，与 Mortal `GameplayLoader` 逐样本一致。

下文"解析与样本"一节的 `mahjong_data` 导出格式（JSONL 观测 / 动作 / 标签）是早期的数据基础与接口验证工具，后来的模型没有用它训练；它的严格回放、隐藏信息隔离和来源审计结论仍然有效。

## 命令

在 PowerShell 中进入本目录，使用已有 Python 3.12：

```powershell
Set-Location .\training\data
python -m pip install -r requirements.txt
python scripts/download_data.py
python -m mahjong_data validate pretrain_data/raw/tenhou-houou-2026.tar
python -m mahjong_data prepare pretrain_data/raw/tenhou-houou-2026.tar --limit 256 --output pretrain_data/processed/starter-new
python -m unittest discover -s tests -v
python scripts/check_mortal_compat.py
python scripts/verify_prepared.py
python scripts/inventory_archives.py
```

当前机器已有 `zstandard`，无需重复安装。下载支持 SHA256 校验、固定远端版本、`.part` 断点续传和最多 4 个独立文件并行。复用已经核实的完整文件不再次联网；不要同时启动两个下载进程下载同一个文件。最终完整有效清单是 `pretrain_data/download-manifest.json`，隔离清单是 `quarantine-manifest.json`；`download-manifest-*.json` 保留分批下载历史，其中历史路径可能已移入隔离目录，不能当作当前有效清单。完成的有效原始分片保留在 `pretrain_data/raw/`。

解析默认只导出 256 场，避免立即展开数亿行数据。`--limit` 是扫描的场数，拒收或重复牌谱不补成伪样本。新导出目录必须为空，既有成果不会被覆盖。全分片的 `validate` 流式读取压缩牌谱，不展开全部牌谱到磁盘。对源目录扫描时忽略 `.part` 和元数据文件，并在报告记录跳过路径；校验模式的 `samples_collected=false` 表示没有导出样本，实际动作数另在 `observed_actions` 中统计。

## 数据来源与高手筛选

下载主来源是 [nikketryhard/tenhou-houou-mjai](https://huggingface.co/datasets/nikketryhard/tenhou-houou-mjai)，对应转换项目 [NikkeTryHard/tenhou-to-mjai](https://github.com/NikkeTryHard/tenhou-to-mjai)。`sources.json` 固定 revision、每个归档字节数与上游 SHA256，`pretrain_data/source/` 保存当时的数据卡与 API 元数据。

已完整下载天凤鳳凰卓 2024、2025、2026 分片，以及雀魂王座间 2023、2024 分片，共 6,579,845,120 字节（约 6.58 GB / 6.13 GiB），全部与固定上游 SHA256 一致，实际有 907,602 个牌谱文件。原始候选不代表全库都已解析、规则验证、内容去重或完成高手段位筛选。实测清单如下，日期仅依据归档成员文件名：

| 分片 | 完整字节数 | 牌谱文件数 | 文件名日期范围 |
| --- | ---: | ---: | --- |
| 天凤鳳凰 2024 | 1,318,901,760 | 184,424 | 2024-01-01 ～ 12-31 |
| 天凤鳳凰 2025 | 1,279,897,600 | 178,897 | 2025-01-01 ～ 12-31 |
| 天凤鳳凰 2026 | 87,377,920 | 12,188 | 2026-01-01 ～ 01-23 |
| 雀魂王座 2023 | 1,777,274,880 | 243,752 | 2023-01-01 ～ 12-31 |
| 雀魂王座 2024 | 2,116,392,960 | 288,341 | 2024-01-01 ～ 12-31 |

数据检查发现上游 `majsoul-throne-2025.tar` 来源标注有实质问题：首 64 场实际上都是天凤 2024 命名，去昵称后的完整 MJAI 内容 SHA256 与天凤 2024 首 64 场全部相同，不是卡片声称的雀魂 UUID。完整归档 184,424 个成员全部为 2024 天凤文件名，与天凤 2024 归档成员数相同；没有把首 64 场的内容比较扩大宣称为全库内容比较。该归档记录在 `sources.json/quarantined_files`，完成文件保存在 `pretrain_data/quarantine/`，**不计入有效候选容量，不作雀魂 2025 数据，不混入默认训练目录**。保留原文件和 `pretrain_data/source/*prefix-audit.json` 证据，不自动改名冒充其它来源。替代的 2023 王座归档先做 HTTP Range 前缀核验：真实 `230101_...` UUID 格式，前 4 场完整重放成功，才加入下载列表。

鳳凰卓不是“所有玩家均十段”，王座间不是“所有玩家均魂天”。所选 MJAI 数据没有逐玩家段位或原始时间点段位标签，不能进行已验证的十段/魂天筛选，也不能声称它是纯十段/魂天数据。目录名和数据卡仅作为来源/牌桌条件记录。该批数据是较高水平牌桌数据候选，后续若要求纯指定段位，需另接可靠段位元数据，并区分“任一玩家达到条件”与“四位玩家全部达到条件”。

也找到用户提到的 Kaggle 候选 [Japanese Mahjong Board States](https://www.kaggle.com/datasets/trongdt/japanese-mahjong-board-states)。公开卡片声明所有玩家段位 ≥ 7 且 R > 2000，本次公开 API `view` 的 `totalBytes=36,132,478,254`（约 36.1 GB），以 N×511 的 NPZ 棋盘状态和出牌监督为主，排除了已立直玩家的出牌；不能把这一筛选称为十段/魂天，也不能把这个格式直接当作 MJAI。另有 [Tenhou 4-player Riichi Mahjong Dataset](https://www.kaggle.com/datasets/hphphp123321/tenhou-4-player-riichi-mahjong-dataset)，本次公开 API `totalBytes=51,874,291,712` 的 SQLite/压缩 JSON，需要独立适配。两份原始 API 卡片已保存到 `pretrain_data/source/kaggle-*.json`。本轮选择完整 MJAI 事件流作为主要下载对象，便于复用现有软件和后续强化学习状态维护；没有下载上述几十 GB 的 NPZ/SQLite 集。

MJAI 数据卡许可标记为 `other`；转换工具的 Apache-2.0 不授予第三方牌谱的权利，原数据权利仍归天凤/原权利人。这里保留出处、原数据卡和第三方条款说明；公开分发或商业使用前，需要按 [天凤牌谱页面](https://tenhou.net/sc/) 的实际条款核实用途。Kaggle 的卡片许可声明也不应自动覆盖原始记录。

## 解析与样本

支持四人麻将完整 MJAI JSONL、gzip、zstd，以及含独立牌谱的 tar；不提取 tar 路径到文件系统。严格检查完整的 `start_game` / `end_game`、局开始/结束、实际手牌消耗、副露来源、吃碰杠牌型、立直支付与分数连续性。支持红五、吃、碰、大明杠、暗杠、加杠、立直、多人和牌、流局。未知事件、三麻、截断数据和无法忠实重放的记录整场拒收，错误进入报告，不静默忽略。

原始牌谱包含全部人的隐藏手牌，绝不能直接送入在线决策模型。样本在**人类动作发生前**截取，只包含当前行动者自己的手牌、公开牌河/副露、宝牌指示牌、立直与当时分数。其他玩家手牌/摸牌、里宝牌、原始昵称、后续事件和结果不会进入观察。叫走的弃牌在可见牌数中不会重复计数；红牌身份保留。

`pretrain_data/processed/starter/{train,validation,test}/` 有三个按 `sample_id` 对应的文件：

- `observations.jsonl.gz`：可观测输入与牌局、事件位置。
- `actions.jsonl.gz`：人类实际动作；和牌结算字段不混入动作目标。
- `targets.jsonl.gz`：未来结果的**候选监督标签**，与输入分文件保存。

标签包括本局和牌、是否本局放铳、本局流局、分数变化、终局分数和座次打破平分的名次。它们供后续比较和设计“判断牌局模型”，并不是用户已经指定的最终预测目标。`chosen_discard_dealt_in` 只标记**人类实际选出的那张弃牌**是否立即被荣和，不是该状态所有候选牌的风险，也不是概率。不能把单次 0/1 标签当作校准好的放铳率。

目前只采样档案中实际发生的动作，没有凭空补造“所有玩家选择不鸣牌/不和牌”的 `none` 标签。`ryukyoku` 在档案中可能是系统终局事件，不一律作为人类主动九种九牌行为。规则状态重放也不是完整规则引擎：`discard_tile_candidates` 仅是持有牌候选，不是已验证的合法动作掩码。

牌谱内容去除昵称后做稳定 SHA256 作为 `game_id`；相同牌谱即使档案文件名/昵称变化也会去重。以整个牌局 ID 确定 80%/10%/10% 划分，同场不同座位、不同局和全部动作不会跨集合。`game_id`、`sample_id`、源文件名仅作索引和划分，不能当作模型输入特征。`scripts/verify_prepared.py` 实际核对三个文件流逐行对应、样本唯一、牌局集合互斥，并给压缩文件做 SHA256。正式训练（GRP 及之后的模型）改用按平台、按时间的留出划分，见 [training/grp](../grp/README.md)；玩家留出还没有做。

## 与现有模型接口

软件对 bot 的外部协议保持 JSONL：stdin 每行一个 MJAI 事件数组，stdout 每行一个动作对象；无动作输出 `{"type":"none"}`。使用下列命令把首场真实牌谱投影成座位 0 的匿名视角，供接口学习和离线重放：

```powershell
python -m mahjong_data project pretrain_data/raw/tenhou-houou-2026.tar --player 0 --output pretrain_data/source/player0-new.jsonl
```

这不是 `observable-mjai-v1` 的手工 JSON 特征与 Mortal 张量已经完全等价的声明。当前软件已有 `libriichi.pyd`，实际探测 v4 的 `obs_shape=(1012,34)`、`ACTION_SPACE=46`。`mahjong_data/mortal_adapter.py` 可以直接复用该二进制的 `PlayerState.update`、`encode_obs(4, False)`，产生现有模型的原生观测与合法掩码，先对完整源事件做玩家视角投影。

`scripts/check_mortal_compat.py` 已将 8 场真实完整牌局、4 个座位共 36,580 次事件更新送入这个实际编码器，核实 5,613 个决策状态均返回正确观测/掩码形状。它不加载权重、不训练模型。此适配器需要现有 Windows Python 3.12 ABI 兼容的二进制与 NumPy，额外依赖见 `requirements-mortal-adapter.txt`，不能把 `.pyd` 当作跨平台 Python 文件复制使用。中间标签里的 `tile_token37` 是本工程的牌身份词表，**不能当作 Mortal 全部 46 类动作索引**。与 Mortal `GameplayLoader` 的动作索引、杠选牌、pass 规则等的逐样本对齐后来在 `training/value` 的 Rust 扩展里完成（天凤、雀魂各 40 场，51,209 个决策点逐个一致）。

## 早期验证记录（2026-10-04 ～ 10-12）

2026 分片 SHA256 已通过。归档实际有 12,188 场，与数据卡的近似场数不同；文件名日期实际覆盖 2026-01-01 至 01-23，不能将年份文件名理解为完整全年。报告采用实测场数。全分片严格重放：12,178 场通过，10 场拒收，通过部分含 13,073,589 事件、129,070 局。10 场均出现下一局分数与重放相差 1000 分；抽查是四人立直流局中最后一位缺少 `reach_accepted`。这些记录保留原样、隔离报告，未根据后续结果自动补造在线事件。

前 256 场导出均通过：281,173 事件，2,754 局，143,371 个实际动作样本，其中 133,332 次出牌。训练/验证/测试分别 205/31/20 场，112,830/18,454/12,087 个样本；压缩产物约 11.9 MB。报告见 `pretrain_data/validation-report.json`、`pretrain_data/processed/starter/report.json`、`pretrain_data/mortal-compatibility-report.json`。大分片后续可以使用相同 CLI 独立审计和导出。

另外四个大分片各自完成前 64 场解析导出，均没有拒收；合计准备了 512 场去重牌局、552,205 事件、5,422 局、281,860 个动作样本（其中 261,857 次出牌），共约 23.4 MB 的样本与清单。跨来源试验样本内容 ID 没有重复，三个集合合计为 406/58/48 场；全部观察、动作、未来目标文件通过逐行 ID 对齐、集合互斥与文件 SHA256 检查。小样本通过率不能解释成全部 907,602 文件均通过规则重放；全量结果见 GRP 预处理：保留 906,115 场，拒收 1,487 场（1,470 场点数不连续，17 场结算不守恒）。

原生 Mortal 适配累计验证 20 场×4 座，共 89,592 次事件更新、13,720 个实际决策编码。最终汇总见 `pretrain_data/completion-summary.json`，全量归档成员与源标注检查见 `archive-inventory.json`。错误归档隔离容量另为 1,530,920,960 字节，不计入 6.58 GB 的有效候选原始数据。

整体训练方案见 docs/design/mahjong-ai-technical-plan-v2.md；最早的两阶段路线草稿保存在 docs/design/history/TRAINING_PLAN-v0.md。
