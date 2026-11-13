# ZhiXun-Harness
智训引擎Harness框架

已完成第一步本地单轮 Harness，以及第二步的任务基线包 `public/train` 多轮**接口回放**：A/B/C 工业模型只读接入、分批预测与模拟标签开放、累计训练池、非 gate 经验检索/摘要、固定规则调参、独立门控和状态继承。当前每轮都训练一个候选，回放参数只根据前轮 selection 历史选择；本轮批次指标尚不驱动本轮 Train/NoTrain 或方案。初始检查点已见过全部基线包公开 train，回放结果不代表真实漂移泛化。赛事 **A 包**是气体 UCI、XJTU-SY 和 NASA C-MAPSS 三个公开数据集链接；最终评测 **B 包**赛前隐藏，其已下发批次直接带标签。正式轮次重发此前全部数据，先输出本轮模型或不上线决定才给下一批；当前 `replay` 尚未实现该平台协议，PyTRiO Qwen 接口也待接入。当前完成度和模块调用见[程序与流水线说明](docs/程序与流水线说明.md)。项目文档：

- [项目蓝本](docs/项目蓝本.md)（第 4 节先看最终目标简图，再查完整模块图与逐模块设计；不代表当前代码已实现）
- [工作记录](docs/工作记录.md)
- [数据集来源与使用边界](docs/数据集来源与使用边界.md)
- [第一步本地运行说明](docs/第一步本地运行说明.md)
- [第二步多轮回放说明](docs/第二步多轮回放说明.md)
- [程序与流水线说明](docs/程序与流水线说明.md)

## 目录

| 路径 | 用途 | 保留方式 |
| --- | --- | --- |
| `configs/tasks/` | A/B/C 任务契约与初始检查点摘要 | 版本控制 |
| `src/zhixun_harness/` | `core` 单轮/回放编排与状态、`tasks` 原包适配、`data` 审计/回放池、`analysis` 指标、`strategy` 固定/回放规则、`improver` 固定计划、`verifier` 门控、`experience` 事件/检索/摘要、`registry` 继承 | 版本控制；主模块按 RSI 综述职责命名 |
| `docker/`、`pyproject.toml` | Linux 镜像与 Python 依赖 | 版本控制 |
| `tests/` | 第一阶段的契约与回滚测试 | 版本控制 |
| `docs/` | 蓝本、程序与流水线说明、两步运行说明、数据来源和按序工作记录 | 版本控制 |
| `runs/final/` | 已验证的 A/B/C 单轮产物和活跃状态 | 本地保留，Git/Docker 忽略 |
| `runs/current/` | W-0012 模块整理后的 A/B/C 单轮复测产物；后续源码注释更新已改变代码摘要 | 本地历史记录，Git/Docker 忽略 |
| `runs/step2-complete/` | 第二步 A/B/C 各三轮的 Linux 最终回放与经验摘要 | 本地验收记录，Git/Docker 忽略 |

`.venv/`、`*.egg-info/`、`__pycache__/` 和其他 `runs/` 试跑目录都是可再生成物。Windows 本地环境按运行说明重建；正式运行以 Linux Docker 为准。三个原始基线包和公开原始数据保存在仓库外，不能搬入源码目录。
