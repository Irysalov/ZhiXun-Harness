# ZhiXun-Harness
智训引擎Harness框架

**当前 SDK 适配版**位于 [`SDK/submission/`](SDK/submission/)，默认只使用平台累计下发的新数据，将新到达样本稳定三分为训练、selection 和 gate；基线旧 train/validation 均不参与默认决策。单轮入口 `runner.py` 依次调用 System state、Experience、Strategy、Improver、Target、Verifier 和 Successor 模块；各模块输入、输出与运行方式见[SDK 版本说明](SDK/版本说明.md)，当前实验见[关键实验说明](SDK/关键实验说明.md)第 11 节。以下保留 2026-11-17 以前的本地规则版说明，供旧实验复现。

## 旧版归档：SDK 接入前的本地规则版

当前已完成本地规则驱动的 A/B/C 多轮闭环：三套公开 A 原档案转换与基线样本对照、十轮累计快照、更新前预测、分级警告与 Train/NoTrain、训练池构造、原检查点续训、独立开发 gate、晋升/回滚与非 gate 经验回流。当前默认的 `prepare-monitor-stream` 将原基线 train/validation 之外的新样本全部作为监测兼候选训练数据；selection/gate 只从原 validation 固定划分。每轮模拟快照重发此前下发的新行；合法旧历史与本轮实际训练池分开记录，旧行默认完整回放。旧 `prepare-stream` 的整组角色研究流保留供历史实验复现。真实公开数据上的默认流 A/B/C 十轮已顺序完成并保存决定与回执；其阈值和收益尚未经过独立标定。`stream --decision-mode` 支持原生规则、`refined` 和四组检测信号消融；`--pool-mode` 选未训新行，`--history-mode` 选合法旧行。各对照组须用独立运行目录，结果见[近期任务说明](docs/近期任务说明.md)。Docker 镜像暂存工具将赛事原基线必需文件按 SHA 复制到忽略目录 `bundle/`。现已取得官方 `contest_harness` SDK 1.0.2；当前镜像尚未安装它，也没有 `/app/harness.py` 与 `contest_submission.py` 正式入口。PyTRiO Qwen3.8-27B、SwanLab 与隐藏 B 评测尚未接入，**不能把本地模拟视为正式提交兼容性或得分证明**。接入差异见[官方 SDK 接入核对](docs/官方SDK接入核对.md)，当前本地流程见[公开 A 闭环与镜像说明](docs/公开A闭环与镜像说明.md)及[程序与流水线说明](docs/程序与流水线说明.md)。项目文档：

- [项目蓝本](docs/项目蓝本.md)（第 4 节是最终目标简图和模块分工；不代表全部已实现）
- [Harness 当前版本讲解](docs/Harness当前版本讲解.md)（从数据进入到下一轮继承的通俗讲解；随代码整体更新）
- [近期任务说明](docs/近期任务说明.md)（漂移检测、警告选样与十批下发的短版进展）
- [关键决策方案调研](docs/关键决策方案调研.md)（按流水线顺序列出 13 项决策的依据、备选方案与待验证条件）
- [工作记录](docs/工作记录.md)
- [数据集来源与使用边界](docs/数据集来源与使用边界.md)
- [第一步本地运行说明](docs/第一步本地运行说明.md)
- [第二步多轮回放说明](docs/第二步多轮回放说明.md)
- [第三、四步本地累计流说明](docs/第三四步本地累计流说明.md)
- [公开 A 闭环与镜像说明](docs/公开A闭环与镜像说明.md)
- [程序与流水线说明](docs/程序与流水线说明.md)
- [官方 SDK 接入核对](docs/官方SDK接入核对.md)（1.0.2 协议、现有代码差异与下一步实现顺序）

## 目录

| 路径 | 用途 | 保留方式 |
| --- | --- | --- |
| `configs/tasks/` | A/B/C 任务契约与初始检查点摘要 | 版本控制 |
| `src/zhixun_harness/` | `core` 单轮/回放/累计流编排与状态、`integrations` 本地平台模拟、`tasks` 原包适配、`data` 来源/审计/快照/训练池、`analysis` 指标与漂移证据、`strategy` 固定/回放/当前批次规则、`improver` 计划校验、`verifier` 门控、`experience` 事件/检索/摘要、`registry` 继承 | 版本控制；主模块按 RSI 综述职责命名 |
| `docker/`、`pyproject.toml` | Linux 镜像与 Python 依赖 | 版本控制 |
| `bundle/` | 逐 SHA 核验的赛事基线必需文件与固定版本 Linux NumPy/SciPy wheel，供断网构建 | 本地暂存；Git 忽略，Docker 构建时纳入 |
| `tests/` | 任务接口、累计流、漂移检测与回滚测试 | 版本控制 |
| `docs/` | 蓝本、程序与流水线说明、逐步运行说明、数据来源和按序工作记录 | 版本控制 |
| `SDK/` | 官方 1.0.2 压缩包、说明与原样解压文件；正式镜像待从此安装 SDK | 本地原件；尚未打入当前镜像 |
| `visualization/` | 本地探索性实验绘图脚本及 `figures/` 图片 | 版本控制；不进入当前镜像 |
| `runs/final/` | 已验证的 A/B/C 单轮产物和活跃状态 | 本地保留，Git/Docker 忽略 |
| `runs/current/` | W-0012 模块整理后的 A/B/C 单轮复测产物；后续源码注释更新已改变代码摘要 | 本地历史记录，Git/Docker 忽略 |
| `runs/step2-complete/` | 第二步 A/B/C 各三轮的 Linux 最终回放与经验摘要 | 本地验收记录，Git/Docker 忽略 |
| `runs/step34-smoke/` | 第三、四步本地来源清单和 A/B/C 原包一轮协议烟测 | 本地验收记录，Git/Docker 忽略 |
| `runs/public-{A,B,C}-v*/` | 公开 A 新数据十轮本地模拟的状态、候选、决定和回执 | 本地验收记录，Git/Docker 忽略 |
| `runs/monitor-stream-v1/` | 新默认流的三任务模拟平台登记和后续运行组 | 本地生成，Git/Docker 忽略 |

`.venv/`、`*.egg-info/`、`__pycache__/` 和其他 `runs/` 试跑目录都是可再生成物。Windows 本地环境按运行说明重建；正式运行以 Linux Docker 为准。三个原始基线包、完整公开 A 原档案及转换产物保存在仓库外，不能搬入源码目录；镜像只暂存运行必需的原基线文件。
