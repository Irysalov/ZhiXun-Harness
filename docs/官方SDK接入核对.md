# 官方 SDK 1.0.2 接入核对（旧版）

**状态（2026-11-17）**：已取得并只读核对 `SDK/contest-harness-sdk-1.0.2.tar.gz`、使用说明、模板与接口代码；已原样解压到同目录。当前 Harness 仍只支持本地模拟平台，镜像尚未安装 SDK，本文不代表正式平台验收。压缩包 SHA256：`c676c8beeef69cece9cbec5a633d05dbb9832eb22b6f761913f2315bd1f85133`。

## 1. 接入时谁负责什么

官方 SDK 负责标准输入/输出协议、读取本轮公开文件、校验父产物、向宿主调用已绑定的模型、上传候选、保存原生状态和提交本轮选择。我们的程序继续负责数据审计、漂移与性能诊断、训练方案、原工业模型续训、候选比较和经验整理。SDK 示例中的 `model.bin` 和固定预测值只是协议演示，不能作为工业模型方案。

| 环节 | SDK 1.0.2 的实际接口 | 当前 Harness 的对应能力与差距 |
| --- | --- | --- |
| 固定入口 | `/app/harness.py describe/train/predict`；导入 `contest_submission.py`，检查 `train`、`predict` 和支持的任务类型。 | Dockerfile 目前只启动 `python -m zhixun_harness`；需安装 SDK、放入官方模板，并新增正式选手模块。 |
| 本轮任务 | `rnd.dataset_key` 是 A/B/C；`rnd.task["task"]` 是 `classification`/`regression`；另有指标方向、公开数据路径、模型名和限额。 | 本地 `TaskSpec` 固定 A/B/C 包和初始 SHA；正式入口须以当轮合同和父产物为准，再按 A/B/C 选工业模型代码。不能仅用 `regression` 区分 B 与 C。 |
| 数据 | `rnd.data.training_rows()`、`validation_rows()` 从 `/data` 只读 JSONL 按序读取；隐藏评分数据不挂载。 | 本地从自制累计快照与原包读取。正式入口须只使用当轮公开投影，按 ID 审计累计重发；能否直接复用当前 selection/gate 划分，需核对官方 validation 的身份和隔离条件。 |
| 父模型 | `rnd.parent.path("checkpoint.npz")` 从 `/previous` 校验声明文件及摘要；父产物可能另声明代码路径。 | 当前 `train_candidate()` 根据本地路径区分初始/后续检查点；正式入口须始终使用 SDK 校验过的父检查点。原训练器的 `--from-baseline` 和 `--resume` 在代码中都走续训语义，但仍须核对每轮报告血缘。 |
| 模型调用 | `rnd.model(messages, ...)` 或 `rnd.transport()` 经宿主模型网关调用；每轮 `finish()` 必须引用真实 `call_id`。宿主会自动加官方任务提示。 | 当前只有固定 Python 规则。正式入口须读取绑定的 `rnd.model_name`，接目标 Qwen3.8-27B 的结构化方案与记录；即使选择 NoTrain/保留父模型，也必须完成至少一次真实调用。不得把官方提示重复放入消息。 |
| 候选与门控 | 从 `/workspace` 的新目录调用 `rnd.submit_candidate()`；返回候选 ID 和平台公开验证摘要，之后用 `rnd.finish(selected_artifact_id=...)` 选择候选、父产物或允许的历史产物。 | 本地 `verifier/gate.py` 使用固定开发 gate 并直接更新本地 Champion。正式入口须把平台返回的测量作为实际提交依据，保留本地 selection 仅作候选搜索；不能把本地 gate 数字冒充平台测量。 |
| 跨轮状态 | `/state` 只读；`rnd.state_workspace()` 复制到 `/workspace`，修改后 `rnd.save_state()`；`rnd.history()` 返回本任务已完成记录。 | 当前状态存在本地 `runs/` 绝对路径。正式入口须保存可迁移的 ID、SHA、规则版本和经验索引，不把本机路径带到下一轮；引用的历史 ID 必须真实读过。 |
| 预测 | `predict(sample, model_dir)` 接收单条样本；SDK 在读取下一行前写出并刷新 `outputs`。`sample.dataset_key` 来自预测上下文，`model_dir` 是 `/model` 根目录，检查点路径由产物清单或 `CONTEST_ARTIFACT_PATH` 给出。 | 现有 CLI 可预测 JSONL，但正式回调要按 A/B/C 载入对应模型，按 `sample.inputs` 逐条返回分类概率或非负数值；不能等待整个输入结束。 |

目录边界为 `/app`、`/data`、`/previous`、`/state`、`/model` 只读，`/workspace` 和 `/tmp` 可写。候选最多 64 个普通文件、总计 64 MiB。密钥仅在平台配置，镜像、源码、日志、提示词和实验记录中均不保存。SDK 推荐的镜像入口与当前 Dockerfile 不同；不能把当前约 674 MB 的本地镜像视为正式可提交版本。

## 2. 实施顺序

1. 先固定 SDK 包 SHA，在镜像中离线安装原包、放入官方入口模板；`describe` 必须如实声明分类和回归支持。正式模块只做协议适配，不复制 SDK 示例的假模型逻辑。
2. 用 SDK 自带的离线宿主替身为 A/B/C 各测一轮：读取当轮投影、校验父检查点、调用模拟模型、从父模型真实续训、上传 `checkpoint.npz`、根据返回测量保留或选择候选、保存状态、完成 `round_ack`。另测 NoTrain、训练失败、无效模型输出和重启路径；失败时如已有真实调用 ID，可以有依据地保留父模型，不能凭空补回执。
3. 将本地规则和后续 Qwen 计划生成接到同一工业训练流程。平台绑定目标模型时通过 `rnd.model_name` 和 `rnd.model()` 使用宿主网关；预算到位前只能做模拟调用测试，不能声称完成真实 Qwen 验收。
4. 在 Linux/AMD64、4 核 8 GiB、无 GPU、断网且只读根文件系统的容器中复测 SDK 与工业模型，再用有限的正式试运行确认宿主提供的父产物、公开投影、测量摘要和预测上下文。

## 3. 已做的核验与限制

官方包自带的 15 项离线测试在当前 Windows Python 下有 14 项通过；唯一未通过的是启动子进程并通过标准输入/输出完成一轮训练的测试。加 `-X utf8` 后该测试在读取子进程 stderr 时还出现 Windows 解码错误，因此暂不能判断是 SDK 协议缺陷还是 Windows 进程/编码差异。当前机器找不到 Docker CLI，也没有 WSL 发行版，本轮无法完成 Linux 复测；不能据 Windows 的这项结果推断平台 Linux 会失败。没有运行 `tests/test_live.py`，也没有进行收费模型调用。

官方压缩包没有附带许可证文件。它由赛事方提供用于接入；后续发布源码或镜像时应在来源声明中说明该包来源和版本，第三方再分发条件以主办方说明为准。未修改官方 SDK 源文件、原工业基线或原检查点。
