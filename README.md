# ZhiXun-Harness
智训引擎Harness框架

当前已完成本地规则驱动的 A/B/C 多轮闭环：三套公开 A 原档案转换与基线样本对照、整批次/整设备的数据角色预锁定、累计快照、更新前预测、Train/NoTrain、原检查点续训、独立开发 gate、晋升/回滚与非 gate 经验回流。A/B/C 均用真实公开新数据跑完十轮本地模拟；Docker 镜像暂存工具将赛事原基线必需文件按 SHA 复制到忽略目录 `bundle/`。赛事目前未说明另有 SDK 软件包；尚需按平台运行说明核对镜像启动、逐轮输入输出及提交方式。PyTRiO Qwen3.8-27B、SwanLab 与隐藏 B 评测尚未接入，**不能把本地模拟视为正式提交兼容性或得分证明**。详细流程见[公开 A 闭环与镜像说明](docs/公开A闭环与镜像说明.md)及[程序与流水线说明](docs/程序与流水线说明.md)。项目文档：

- [项目蓝本](docs/项目蓝本.md)（第 4 节先看最终目标简图，再查完整模块图与逐模块设计；不代表当前代码已实现）
- [工作记录](docs/工作记录.md)
- [数据集来源与使用边界](docs/数据集来源与使用边界.md)
- [第一步本地运行说明](docs/第一步本地运行说明.md)
- [第二步多轮回放说明](docs/第二步多轮回放说明.md)
- [第三、四步本地累计流说明](docs/第三四步本地累计流说明.md)
- [公开 A 闭环与镜像说明](docs/公开A闭环与镜像说明.md)
- [程序与流水线说明](docs/程序与流水线说明.md)

## 目录

| 路径 | 用途 | 保留方式 |
| --- | --- | --- |
| `configs/tasks/` | A/B/C 任务契约与初始检查点摘要 | 版本控制 |
| `src/zhixun_harness/` | `core` 单轮/回放/累计流编排与状态、`integrations` 本地平台模拟、`tasks` 原包适配、`data` 来源/审计/快照/训练池、`analysis` 指标与漂移证据、`strategy` 固定/回放/当前批次规则、`improver` 计划校验、`verifier` 门控、`experience` 事件/检索/摘要、`registry` 继承 | 版本控制；主模块按 RSI 综述职责命名 |
| `docker/`、`pyproject.toml` | Linux 镜像与 Python 依赖 | 版本控制 |
| `bundle/` | 逐 SHA 核验的赛事基线必需文件与固定版本 Linux NumPy wheel，供断网构建 | 本地暂存；Git 忽略，Docker 构建时纳入 |
| `tests/` | 第一阶段的契约与回滚测试 | 版本控制 |
| `docs/` | 蓝本、程序与流水线说明、逐步运行说明、数据来源和按序工作记录 | 版本控制 |
| `runs/final/` | 已验证的 A/B/C 单轮产物和活跃状态 | 本地保留，Git/Docker 忽略 |
| `runs/current/` | W-0012 模块整理后的 A/B/C 单轮复测产物；后续源码注释更新已改变代码摘要 | 本地历史记录，Git/Docker 忽略 |
| `runs/step2-complete/` | 第二步 A/B/C 各三轮的 Linux 最终回放与经验摘要 | 本地验收记录，Git/Docker 忽略 |
| `runs/step34-smoke/` | 第三、四步本地来源清单和 A/B/C 原包一轮协议烟测 | 本地验收记录，Git/Docker 忽略 |
| `runs/public-{A,B,C}-v*/` | 公开 A 新数据十轮本地模拟的状态、候选、决定和回执 | 本地验收记录，Git/Docker 忽略 |

`.venv/`、`*.egg-info/`、`__pycache__/` 和其他 `runs/` 试跑目录都是可再生成物。Windows 本地环境按运行说明重建；正式运行以 Linux Docker 为准。三个原始基线包、完整公开 A 原档案及转换产物保存在仓库外，不能搬入源码目录；镜像只暂存运行必需的原基线文件。
