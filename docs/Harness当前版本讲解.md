# Harness 当前版本讲解（旧版，2026-11-17）

**版本提示**：本文是 2026-11-17 的 SDK 接入前本地规则版说明；其中原 train/validation 默认参与训练或门控的做法只供旧实验复现。当前 SDK 适配版默认只使用新数据稳定三分，详见[SDK 版本说明](../SDK/版本说明.md)。下文“当前”指本文记录的旧版。

**版本**：2026-11-17，本地规则驱动、公开 A 十轮模拟。本文是**当前程序的说明书**：以后功能变化时整体修改相关章节，不在末尾逐次追加旧版本。官方 SDK 1.0.2 已取得但尚未接入本程序；正式协议差异见[官方 SDK 接入核对](官方SDK接入核对.md)。目标蓝图见[项目蓝本](项目蓝本.md)，短版进展见[近期任务说明](近期任务说明.md)，逐次工作留痕见[工作记录](工作记录.md)。

## 1. 先认识我们在运行什么

工业模型负责实际预测：A 识别六类气体，B 预测轴承剩余分钟，C 预测发动机剩余循环。Harness 是外围的自动训练程序：看新数据和旧模型的表现，决定要不要续训，训练出候选，再决定能否用候选替换旧模型。当前这个判断由**固定 Python 规则**完成；PyTRiO 指定 Qwen3.8-27B 还没有接入。我们没有修改三个赛事基线包的模型结构、损失函数或原始检查点。

先掌握几个贯穿全文的词：

| 词 | 本项目里的意思 |
| --- | --- |
| 当前模型 / 父模型 / Champion | 这一轮开始时已经获准使用的工业模型。第一轮是赛事给的 `checkpoint.npz`；后来可能是上轮门控通过的候选。 |
| 候选模型 | 从当前模型继续训练得到的新检查点，尚未获准替换当前模型。 |
| 累计快照 | 平台本轮给的文件，包含到目前为止已经下发的全部新样本，不只是本轮新增。 |
| 本轮新增 | 把累计快照与上轮比较，ID 第一次出现的样本。历史行重发不算新样本。 |
| 更新前预测 | 旧模型在接触本轮新样本训练之前，先做一次预测并保存结果，用于判断其真实退化情况。预测请求不含标签。 |
| selection（筛选集） | 从原 validation 固定切出，交给训练器报告验证表现；将来多候选时可用来选择方案。 |
| gate（上线检查集） | 从原 validation 的剩余部分固定切出；训练器和调参规则不用它，最后由独立程序比较旧模型与候选。多轮重复使用，因此只是开发门控。 |
| 合法旧历史 | 原基线 train，加上此前通过上线门控、确实参与过已采纳候选训练的新行。即使下一轮少抽或不抽某些旧行，它们仍保留在合法历史中。 |
| 父模型实际训练池 | 当前在用模型上次续训真正吃到的行；K-S 用它作输入参考。它可能小于合法旧历史。 |
| 训练池 | 本轮实际交给训练器的行：从合法旧历史按回放规则选出的旧行，加上按新行规则选出的未训行；不是把累计快照逐轮相加。 |
| 状态与回执 | `state/<任务>.json` 记当前模型和已完成轮次；平台回执证明本轮决定已提交。二者用于重启恢复。 |

## 2. 一次完整循环，先看全貌

```mermaid
flowchart TB
  A["取得当前累计数据和在用模型"] --> B["检查数据；找本轮新行"]
  B --> C["在用模型先预测新行；计算误差与输入变化"]
  C --> D["读历史；固定规则决定训练或保持"]
  D -->|训练| E["从合法旧历史选旧行，再选未训新行构造训练池"]
  E --> F["从父检查点续训一个候选"]
  F --> G["用固定 gate 比较父模型与候选"]
  D -->|保持| H["记录决定和原因"]
  G --> H
  H --> I["通过才换模型；提交本轮决定"]
  I -->|平台确认后| A
```

图中**没有**“每到一批就必定训练”。没足够证据时是 `NoTrain`；训练后没通过门控是保持原模型；可恢复的本轮错误记作 `FallbackKeep`。这三种都要保存事件和提交决定，才能取得下一批。第十轮结束时，当前活跃检查点是本地模拟的最终模型；正式平台导出和评分接口尚未接通。

举个不涉及具体分数的例子：第一轮收到 100 条，旧模型先预测这 100 条，决定保持并提交；第二轮收到 160 条累计数据，其中原来的 100 条原样重发，只有 60 条是本轮新增。若第二轮只是轻度性能警告且 K-S 同时告警，规则可以选第二轮进入训练；若第三轮仍连续警告，可选第二、三轮的未训新行一起续训。训练成功后还要在原 validation 留出的 gate 上和旧模型比较。比较不过，第四轮仍使用第二轮训练前的旧模型及其原训练池；第二、三轮那些未被采用的行仍可能继续作为监测对象。这里的数字只解释数据流，不是赛事实际批次量。

以下按综述的组成部件来讲，每节都回答**输入是什么、程序怎么处理、输出什么、下一步谁使用**。其中 `AI system` 是全部 Harness 与工业模型；`System state` 是它在两轮之间保存的状态。`Target` 是被改进的工业模型，不是大模型训练师。

**先认文件格式**：`JSONL` 是“一行一个 JSON 对象”，样本行通常有 `id`、`inputs`、`answer`、`meta`；预测行有 `id` 和 `outputs`。`JSON` 是整个文件只有一个对象，保存清单、证据、方案或决定。`checkpoint.npz` 是原工业模型的检查点，不是 JSON。下文的 `本轮目录/` 指 `work-<任务>/<任务>/round-XX-<摘要>/`；`平台目录/` 指 `platform-<任务>/`。函数间传递的 Python 字典会明确标为“内存对象”，不冒充独立文件。

## 3. 运行前：数据和任务怎样准备

### 3.1 三套任务不能混用

[`tasks/specs.py`](../src/zhixun_harness/tasks/specs.py) 先读 `configs/tasks/A.json`、`B.json` 或 `C.json`，确定应使用哪一个赛事原包、特征数、任务类型、主指标和初始检查点 SHA。`preflight()` 只读核对原包的模型代码、配置、公开 train/validation、初始检查点和 `baseline-info.json`；同时核对 NumPy 1.26.4、SciPy 1.15.3。B 额外检查是**分钟 RUL 回归**，防止误用旧的 B 三分类配置。找不到或被改动的原包不能静默当作合法父模型。

- **谁调用、读什么**：CLI [`__main__.py`](../src/zhixun_harness/__main__.py) 和 `core/stream.py` 调用 `load_spec()`、`preflight()`；读取本仓库 `configs/tasks/<任务>.json`（JSON）与只读原包的 `baselines/configs/<任务>.json`、`baseline-info.json`（JSON）、`checkpoint.npz`、源码及 `public/{train,validation}.jsonl`（JSONL）。
- **怎样处理、交给谁**：`load_spec()` 生成内存 `TaskSpec`，固定 A/B/C 各自的包路径、特征数、类别/单位和主指标；`preflight()` 比对配置、代码和检查点摘要。它们把任务定义、原包默认训练参数及来源摘要交给 `core/stream.py`、`analysis/*`、`strategy/*` 和 `tasks/baseline.py`，不生成新的任务配置文件。依据是三个赛事原包的 `TASK.md` 与训练/预测协议，Harness 的任务 JSON 只负责定位和校验。

| 任务 | 模型看到什么、预测什么 | 本项目用什么判断性能 | 数据分组 |
| --- | --- | --- | --- |
| A 气体 | 128 个数值特征，输出六类气体分数。 | Macro-F1 为主、Accuracy 辅助；越高越好。 | 原始来源 batch、类别和行号。 |
| B 轴承 | 每个振动快照提取 34 个特征，输出剩余寿命分钟数。 | RMSE 为主、MAE 辅助；越低越好。 | 完整轴承及其连续快照。 |
| C 发动机 | 3 个工况量加 21 个传感器值，输出剩余寿命循环数。 | RMSE 为主、MAE 辅助；越低越好。 | FD 工况、整台发动机和循环。 |

工业模型的训练损失仍由各原包 `baselines/model.py` 实现：A 的分类分支用交叉熵，B/C 的回归分支用平方误差。Harness 不把 Macro-F1 或 RMSE 直接当反向传播损失；它们用于监测和候选放行。对应依据是三个原包各自的 `TASK.md`、`baselines/data.py`、`model.py`、`train.py` 与 `predict.py`，而不是外部 RSI 框架提供的工业模型。

### 3.2 原始公开数据如何变成模拟批次

[`data/public_sources.py`](../src/zhixun_harness/data/public_sources.py) 核对赛事给的 UCI、XJTU-SY、C-MAPSS 原始档案。[`prepare_public.py`](../src/zhixun_harness/data/prepare_public.py) 分别调用 [`prepare_gas.py`](../src/zhixun_harness/data/prepare_gas.py)、[`prepare_bearing.py`](../src/zhixun_harness/data/prepare_bearing.py)、[`prepare_cmapss.py`](../src/zhixun_harness/data/prepare_cmapss.py)，生成各任务 `all.jsonl`。它逐 ID 比较原基线已见 train/validation 的输入与答案，并保存档案和转换文件的 SHA。转换正确只证明格式与已见样本可复现，**不自动授予正式平台训练权限**。

| 脚本/关键函数 | 上游输入（格式） | 本地规则与下游输出（格式） |
| --- | --- | --- |
| `public_sources.py:inspect_public_sources()` | 仓库外赛事原档案。 | 核对大小、SHA/压缩包完整性；`prepare_public()` 使用来源清单，原档案不进入镜像。来源是赛事给出的三个公开数据链接。 |
| `prepare_public.py:prepare_public()` 与 `prepare_{gas,bearing,cmapss}.py` | 原档案或已解压的 B 轴承 CSV、`TaskSpec`、原包 `public/{train,validation}.jsonl`。 | 分任务重建输入和标签，逐 ID 核对原包已见行；写 `<转换根>/<任务>/all.jsonl`（样本 JSONL）和 `manifest.json`（来源、SHA、核对结果的 JSON），由 `public_stream.py` 读取。转换公式以原包任务说明为准；无法据此推定平台授权范围。 |
| `public_stream.py:prepare_monitor_stream()` | 上述 `all.jsonl`/`manifest.json`，以及原包 train/validation 的 ID 和设备组。 | 排除基线已见行，按下表安排首次到达时间；写 `<流根>/<任务>/round-01.jsonl` 至 `round-10.jsonl`（累计样本 JSONL）和 `manifest.json`（每轮路径、SHA、行数的 JSON），交给 `LocalPlatform.create()`。 |

[`data/public_stream.py`](../src/zhixun_harness/data/public_stream.py) 再把原 train/validation 已见组从完整公开数据里排除，给剩余新行指定十轮首次到达时间：

| 任务 | 本地模拟开放方式 | 为什么如此处理 |
| --- | --- | --- |
| A | 原 batch3 放第 1 轮；batch4+5 放第 2 轮；batch6、7、10 各拆两轮；batch8、9 各一轮。拆半按 ID 稳定哈希，不按标签挑样本。 | 尊重原 batch 先后，避免极小批或极大批独占一轮。 |
| B | 三根新轴承各按快照序号切成十段，每轮各到达一段。 | 单根轴承内部保留从早到晚的寿命顺序；它们仍全部属于监测/可训练新数据。 |
| C | 108 台新发动机每台只在一轮首次到达；优先平衡四个 FD 工况和行数。 | 不把同一发动机序列拆到不同到达轮；不同发动机没有可靠的全局时间先后。 |

输出为每个任务的 `manifest.json` 和 `round-01.jsonl` 至 `round-10.jsonl`。每个文件是**截至该轮全部已到达新行**。例如 A 第 1 轮 1,586 行，第 2 轮 1,944 行；第 2 轮只有 358 行真正新增，前 1,586 行只是重发。十轮最终 A/B/C 分别为 12,221/505/24,221 条新行。原 train/validation 都没有写进这些快照。`platform-prepare --stream-manifest` 检查十个文件顺序和 SHA，再交给本地平台模拟器。

这套公开 A 十批是**演练数据**。真正赛事 B 包如何分批尚未公布，本地程序预先生成的未来文件也在磁盘上，模拟器只通过接口按轮开放；不能据此声称已经实现系统级未来数据隔离。

## 4. AI system / System state：接一轮、记住上一轮

| 脚本/关键函数 | 接收谁的什么 | 实际规则；输出给谁 |
| --- | --- | --- |
| [`integrations/local_platform.py`](../src/zhixun_harness/integrations/local_platform.py) 的 `create()` / `receive_round()` | `public_stream.py` 的十份累计 `round-XX.jsonl`，在 `平台目录/manifest.json`（JSON）中登记路径和 SHA；`平台目录/state.json`（JSON）保存已提交轮次。 | `receive_round()` 只返回当前未提交轮次的路径/SHA（内存字典）给 `core/stream.py`；没有提交就重复返回同一轮。文件早已存在于本机，限制的是模拟接口的读取顺序。 |
| [`core/state.py`](../src/zhixun_harness/core/state.py) 的 `task_lock()` / `load_or_initialize()` | `core/stream.py` 给出任务 ID、`TaskSpec` 和预检结果；读取 `work-<任务>/state/<任务>.json`（JSON）及其中指向的 `checkpoint.npz`。 | 持任务文件锁，首次登记原检查点，之后核对活跃检查点 SHA；把活跃 Champion 和已完成轮次返回给 `core/stream.py`。同一轮已完成时只核对、重交原决定，不重新训练。 |
| [`data/audit.py`](../src/zhixun_harness/data/audit.py) 的 `read_public()` 与 [`data/snapshot.py`](../src/zhixun_harness/data/snapshot.py) 的 `inspect_snapshot()` | `core/stream.py` 传当前累计样本 JSONL、上轮状态中保存的逐 ID 摘要，以及 `TaskSpec`。 | 校验唯一 ID、有限数值、答案、特征形状和任务元数据；逐 ID 分出首次出现、原样重发、修改、丢失，返回清单字典，由 `core/stream.py` 写 `本轮目录/snapshot.json`（JSON）。修改或丢失不能静默进入训练；与原 train 同 ID 却内容不同也拒绝。新行交 `tasks/baseline.py` 作更新前预测。 |
| `data/audit.py:split_validation()` | 原包 `public/validation.jsonl`（样本 JSONL），由 `core/stream.py` 读取。 | A 在同一原批次内逐类按 `source_index` 前半/后半分开；B 最大的一根验证轴承整根给 gate；C 各 FD 工况内按整机 ID 稳定哈希，约 30% 整机给 gate。返回两份样本列表，由 `core/stream.py` 写 `本轮目录/selection.jsonl`、`gate.jsonl`（样本 JSONL）及 `data_roles.json`（JSON）。selection 给训练器，gate 只给 Verifier。 |

此处的任务锁、来源摘要和重试身份参考 [RSI-Anything 共享 runner](https://github.com/Gen-Verse/RSI-Anything/blob/8ba44cd73ec6f57b151ec06e2f71a0726adfb687/src/rsi_anything/workflow/runner.py) 的组织思想；具体清单和恢复代码由本项目实现，样本格式遵循赛事原包。

**为什么要锁和算 SHA？** 如果重启后换了原文件、已完成轮次的结果或父检查点，继续跑会让“这个候选到底从哪个模型、哪些数据训练来”变得无法回答。当前程序选择拒绝这种不一致；可恢复的单轮数据/预测故障才转为保持旧模型。

## 5. Experience：以前做过什么、哪些信息可以回流

| 脚本/关键函数 | 从哪里读取（格式） | 怎样处理、输出到哪里（格式） |
| --- | --- | --- |
| [`experience/ledger.py`](../src/zhixun_harness/experience/ledger.py) 的 `record()` | `core/stream.py` 给出的本轮事实字典：任务/轮次、父检查点、数据/证据/方案/训练报告/决定/提交文件的 SHA、动作和原因。 | 一次性写 `本轮目录/event.json`（JSON）；`registry/champion.py` 将事件 SHA 记入活跃状态。详细指标仍在各自文件中，`event.json` 是可核对的索引。 |
| [`experience/retrieve.py`](../src/zhixun_harness/experience/retrieve.py) 的 `retrieve_stream()` | 仅遍历 `core/state.py` 已提交的过去轮次；按事件 SHA 核对 `event.json`，再按其中摘要读取 `evidence.json`、`plan.json` 和 `candidate/training.json`（均为 JSON）。 | 提取轮次/来源事件 ID、当批行数与指标、警告、K-S 概况、动作/参数，以及存在时的 selection 训练前后指标；返回字典，由 `core/stream.py` 写 `本轮目录/experience.json`（JSON）。不读 `decision.json`、gate 预测或门控分数。没有训练报告时留空 selection 结果。 |
| [`experience/summary.py`](../src/zhixun_harness/experience/summary.py) 的 `summarize_stream()` | 上述**本轮开始之前**的经验内存字典，内容同时保存在 `experience.json`。 | A 用 `selection_after - selection_before`，B/C 用 `selection_before - selection_after` 计算正向收益；逐轮标记 `selection_improved`、`selection_not_improved` 或 `no_selection_result`，附动作、警告和事件 ID；返回字典，由 `core/stream.py` 写 `本轮目录/experience_summary.json`（JSON）。本轮结束后并不就地改写摘要；下一轮会重新检索并纳入本轮事实。 |

当前累计流的 `strategy/policy.py:propose_plan()` **读取 `experience.json` 对应的内存事实，不读取 `experience_summary.json`**；后者供人检查和以后训练师使用。旧 `replay` 入口才把 `summarize_non_gate()` 的结果交给 [`strategy/replay.py`](../src/zhixun_harness/strategy/replay.py)：上一轮 selection 改善则沿用上次学习率，未改善则在**上次学习率**基础上减半。它与当前 `native` 的“原包默认学习率减半”是两条不同的历史规则，不能混写。完整 `decision.json` 含 gate 判断供审计，但可回流经验不包含它；活跃模型身份仍会间接暴露是否曾换模，所以固定 gate 不能称完全密封。失败原因会保存在完整事件中，目前尚未形成“按失败类型选下一方案”的规则。保存每次尝试的思路参考 [RRSI history.py](https://github.com/google-research/rrsi/blob/main/rrsi/history.py)；白名单字段、SHA 核对和 gate 隔离是本项目实现。

## 6. Strategy：什么情况训练、回看哪些批次

本模块先把数据变成证据，再由固定规则提出动作。当前单候选流中，文件由 `core/stream.py` 统一写入；下面三个计算函数主要交换内存字典。

| 脚本/关键函数 | 来自上一步的输入（格式） | 计算与输出（格式） |
| --- | --- | --- |
| [`tasks/baseline.py:predict_rows()`](../src/zhixun_harness/tasks/baseline.py) | `core/stream.py` 给出的父 `checkpoint.npz`、本轮新增样本及固定 selection（样本 JSONL 读入内存）。 | 对原包 `baselines.predict` 的请求只含 `task`、`inputs`，不传 `answer`、`id`、`meta`；返回逐行预测，写 `selection_predictions.jsonl`；本轮确有新行时才写 `batch_predictions.jsonl`（均为带 ID 的预测 JSONL）。 |
| [`analysis/metrics.py:calculate()`](../src/zhixun_harness/analysis/metrics.py) | 新增行/selection 的样本与上述对齐的预测（内存列表）。 | 核对输出结构；A 由六类分数取最大者，计算六类 Macro-F1、Accuracy、各类 F1；B/C 用数值预测计算 RMSE、MAE。结果是指标字典，交 `round_evidence()`；主指标由 `TaskSpec` 选择。 |
| [`analysis/ks_drift.py:detect_ks_drift()`](../src/zhixun_harness/analysis/ks_drift.py) | 当前父模型实际训练池与本轮新增/累计未训新行（已审计的样本内存列表），只读 `id`、`inputs`。 | 每侧按 ID 哈希稳定截取最多 2,048 行；任侧少于 20 行记证据不足。逐数值特征做双样本 K-S，以 `0.05/特征数` 判显著；`refined` 另要求距离至少 0.10。返回逐特征 p 值、距离、告警特征下标的字典，供 `round_evidence()` 写入证据。参考 Alibi Detect 的 [KSDrift](https://docs.seldon.ai/alibi-detect/cd/methods/offline/ksdrift)，实际计算调用 SciPy，未安装 Alibi。 |
| [`analysis/drift.py:round_evidence()`](../src/zhixun_harness/analysis/drift.py) 与 `strategy/policy.py:assess_warnings()` | 上述预测、指标、K-S 字典、本批样本覆盖及父模型 selection 指标。 | 形成 `current_metrics`、`selection_reference`、类别/设备组覆盖、均值变化、本批和累计 K-S，再按下节阈值标记监督警告与输入警告；`core/stream.py` 写 `本轮目录/evidence.json`（JSON），交 `propose_plan()`。均值变化只作诊断，不直接触发训练。 |

### 6.1 先把“变化”拆成两件事

**输入变了**：`ks_drift.py` 把父模型实际训练池的输入当参考，把本轮新增行或“尚未进入任何已采纳模型训练池的累计新行”当观察对象。被抽掉的合法旧行不会冒充监测新行。它按固定特征顺序对每个特征做 SciPy 双样本 K-S 检验，记录距离和 p 值，并把 0.05 除以特征数作为 Bonferroni 阈值。每边最多按 ID 稳定选 2,048 行；不足 20 行，结果是“未检验”，不是“没有漂移”。`drift.py` 还计算标准化的平均特征均值变化。K-S 只看输入，不能直接说明预测错了多少。B/C 的相邻行相关，p 值只当诊断线索。方法组织参考 [Alibi Detect 的逐特征 KSDrift](https://docs.seldon.ai/alibi-detect/cd/methods/offline/ksdrift)，实际调用的是 SciPy；没有把 Alibi 整包加入镜像。

**旧模型预测变差了**：父模型先对本轮新行预测，`metrics.py` 用当轮合法可见标签算 A 的 Macro-F1/Accuracy，或 B/C 的 RMSE/MAE。再与同一父模型在固定 selection 上的表现比较。A 某一新批可能缺少几类，警告计算只比较本批实际出现、且有足够样本的类别 F1；完整六类 Macro-F1 仍保存在指标中，不能拿局部类别结果冒充完整六类效果。输入漂移和监督退化分别存放，避免把“传感器值变了”直接当成“必须重训”。

### 6.2 `native`：当前批次怎样决定 Train/NoTrain

| 条件 | 当前决定 |
| --- | --- |
| A 本批少于两个有足量样本的类别；或 B/C 本批少于 4 行、没有来源组 | 证据不足，`NoTrain`。 |
| 监督指标没有达到轻度退化线，即使 K-S 告警 | `NoTrain`；单独输入变化不触发训练。 |
| 轻度监督退化，但本批 K-S 未告警或未检验 | `NoTrain`，等待更多佐证。 |
| 明确监督退化；或轻度退化且本批 K-S 同时告警 | 提出 `Train`，后续还需合法性校验与模型门控。 |

暂定数字见 [`strategy/policy.py`](../src/zhixun_harness/strategy/policy.py)：A 按本批出现类别计算的 F1 比 selection 低 0.02 是轻度警告、低 0.03 是明确退化、低 0.10 视为严重；B/C 的 RMSE 高到 selection 的 1.05 倍且至少多 0.5 是轻度警告，高到 1.10 倍且至少多 1.0 是明确退化，严重线为 1.30 倍且至少多 2.0。这些**都是本地开发阈值**，不是论文原值或赛事评分标准。

`native` 利用历史的具体方式如下；它仍是**固定规则使用经验**，并没有改写规则本身：

1. `assess_warnings()` 只根据本轮 `evidence.json` 判断是否达到训练触发线。过去的 selection 成绩不会单独触发训练；无新行或证据不足时直接 `NoTrain`。
2. 决定训练后，`_warning_round_ids()` 从 `experience.json` 倒查**同一父检查点 SHA**下、与当前警告连续的历史轮次。监督警告和 K-S 警告分别倒查；某信号遇到安全、证据不足或父模型已换就停止。两路得到的轮次合并，连同本轮最多保留最近三轮。默认 `warning-window` 只从这些轮次首次到达且仍未训练的新行建池。
3. `propose_plan()` 从 `experience.json` 找**最近一次有训练器 selection 报告的尝试**，即使那个候选后来被 gate 拒绝，仍会用其 selection 事实。A 算“训练后 F1 - 训练前 F1”，B/C 算“训练前 RMSE - 训练后 RMSE”；若增益 `<= 0`，本次学习率取**原包默认学习率的一半**（最低 `1e-6`），不是在上次学习率上再减半；若改善或没有历史训练报告，取原包默认值。当前监督退化达到严重线时提议 2 epoch，否则 1 epoch；batch size 沿用原包配置。参数写 `plan.json`（JSON）。

例如 B 上次候选的 selection RMSE 从 600 升到 620，之后某批再次满足训练触发条件，`native` 才把这次学习率设为原包默认值的一半；若该批没有达到训练线，仍是 `NoTrain`。这也说明当前经验使用很有限：它没有比较多个历史训练方案，也不会根据“门控拒绝原因”选择新策略。

上述按连续警告批次取并集的思想参考 [CDCSDE 论文](https://arxiv.org/html/2012.04759v3)，但我们只有监督误差和 K-S 两路信号，没有实现其六信号投票，也没有新建自动编码器等模型。

### 6.3 检测信号怎样做消融

`stream --decision-mode` 现在有六种模式，省略时仍是 `native`。`native` 使用上面的原规则、最多三个连续警告轮次选新行，并可根据严重程度或历史 selection 结果调整 epoch/学习率。另四种是**只研究检测信号作用的对照**，都固定为 1 epoch、原包学习率和 batch size；默认选择所有可见、尚未被已采纳模型训练的新行。`refined` 是新加的试验规则，也固定为 1 epoch、原包学习率和 batch size，默认同样选全部未训新行。它们的旧行都由独立的 `--history-mode` 控制，省略时回放完整合法旧历史。`native` 与这些固定参数模式不能直接作单因素效果比较。

| 模式 | 允许用来触发训练的信号 | 本批有足够合法新标签后何时训练 |
| --- | --- | --- |
| `combined` | 本批监督退化 + 本批 K-S | 明确退化，或轻度退化且 K-S 同时报警。 |
| `performance-only` | 本批监督退化 | 只有明确退化才训练；K-S 不执行，产物标记 `disabled`。 |
| `ks-only` | 本批 K-S | K-S 完成检验且报警就训练；监督误差仍可旁路记录供事后分析，但不参与触发。 |
| `always-train` | 两种检测信号都不用 | 每批有足够新增合法标签就训练；输入漂移计算不执行，监督误差只旁路记录。 |
| `refined` | 本批监督退化、上一轮同父模型的监督警告，以及达到实际幅度的 K-S | 严重退化立即训练；普通明确退化需上一轮持续警告或本批 K-S 佐证；轻度退化需持续警告且本批 K-S 佐证。即使上一轮告警，父模型已经更换也不算“持续”。 |

样本不足时四组都可 `NoTrain`：A 至少有两个类别且各有两行，B/C 至少四行且有来源组。输入变化关闭与“检验后没报警”是不同状态，`evidence.json` 记录 `decision_mode`，`batch_ks_drift.status` 为 `disabled`；每轮 `plan.json`、`pool.json`、`training_plan.json`、`event.json` 保留模式和实际用样依据。`warning_round_ids` 在消融训练方案里只标明**触发训练的当前轮**，真正的全量未训样本 ID 以 `pool.json` 和 `training_pool.jsonl` 为准。所有模式仍用同一个 Verifier；关闭“性能检测”不等于取消上线前的性能门控。单个运行目录中途更换模式会被拒绝。

`refined` 的 K-S 除 Bonferroni 显著性外，还要求经验分布最大差异至少 `0.10`，即某个特征的两组累计比例至少相差十个百分点。它只用当前及同父模型的过去证据，不看未来批次或 gate。A 本批至少两个出现类别且各 10 行；B 至少 20 行、两个轴承组；C 至少 20 行、三个发动机组，证据不足时保持旧模型。`0.10` 和这些覆盖线是本地保守试验值，**尚未完成独立误报标定**；B/C 的时间相关性依然存在。

`refined` 的“上一轮持续警告”只检查 `experience.json` 最后一条的监督警告及父检查点 SHA；不是寻找任意更早一次报警。它会据此改变本轮 Train/NoTrain，但训练参数始终为 1 epoch、原包默认学习率和 batch size，不使用上一候选的 selection 得失来调整学习率。`native` 的告警区回看只在决定训练之后选新行；两种“读历史”的作用不能混为一谈。

`stream --pool-mode` 独立决定**选哪些尚未被上线模型学过的新行**：`all-untrained` 取当前全部已到达未训新行，`warning-window` 只取同一父模型下最近最多三个连续报警轮次中的新行。前者是 `refined` 和四个消融模式的默认值，后者是 `native` 的默认值。另一个独立开关 `--history-mode` 决定**合法旧历史回放多少**，默认 `full`；`sampled` 和 `sampled-half` 仅供消融。三个开关在同一运行目录内跨轮固定，不能中途改变。各项十轮结果见[近期任务说明](近期任务说明.md)。

## 7. Improver：把“建议”变成可执行方案

| 脚本/关键函数 | 接收谁的什么（格式） | 检查/决定及下游输出（格式） |
| --- | --- | --- |
| `strategy/policy.py:propose_plan()` | `core/stream.py` 给出的本轮 `evidence.json` 与过去 `experience.json` 对应的内存字典，以及 `preflight()` 读到的原包参数。 | 按第 6 节规则产生计划字典：策略版本、证据范围、`Train`/`NoTrain`、理由、训练参数、警告轮次；不读取 gate。 |
| [`improver/validate.py:approve_plan()`](../src/zhixun_harness/improver/validate.py) 与 [`strategy/fixed.py`](../src/zhixun_harness/strategy/fixed.py) | 上述计划字典、本轮证据、`TaskSpec` 和原包参数。 | 要求字段恰为约定的六项；`NoTrain` 不得带参数/轮次；`Train` 必须有新标签证据、轮次列表以当前轮结尾且最多三轮。epoch 必须为 1–5、学习率在 `(0, 0.01]`、batch size 为 16–512。`core/stream.py` 写获准的 `本轮目录/plan.json`（JSON）；非法提案在本地流记 `FallbackKeep`，不猜测着训练。 |
| [`improver/fixed.py:make_fixed_plan()`](../src/zhixun_harness/improver/fixed.py) | `plan.json` 的参数、活跃父检查点 SHA、`data/pool.py` 所写 `training_pool.jsonl` SHA、`selection.jsonl` SHA。 | 再次核对参数范围，将父模型、实际训练文件、selection 和轮次绑定成 `本轮目录/training_plan.json`（JSON），交给 `tasks/baseline.py:train_candidate()`。这一步才知道最终训练池文件的 SHA，因此与前面的 Train/NoTrain 提案分开。 |

当前没有调用大模型生成提示词、训练方案或总结，训练参数也只会按上述规则调整。未来 Qwen3.8-27B 应接在“提出方案”位置，给出结构化输出；Validator、训练器和 Verifier 仍由确定性程序控制。这里参考 [Raven Evolver](https://github.com/EverMind-AI/Raven/blob/main/evolver/README.md) 将诊断/候选与验证边界分开的思想，没有沿用其代理代码或代码补丁执行方式。

## 8. Target：真正被改进的是工业模型

这一步在 `plan.json` 为 `Train` 时才运行。父检查点来自 `state/<任务>.json`，selection 已在第 4 节固定；不会用 gate 组建训练池。

| 脚本/关键函数 | 上游输入（格式） | 具体处理；输出给谁（格式） |
| --- | --- | --- |
| `core/stream.py:_accepted_new_ids()` | 已提交的 `state/<任务>.json`、历次已采纳轮次的 `event.json` 和 `pool.json`（JSON）；当前累计快照（样本 JSONL）；原包 `public/train.jsonl`。 | 核对事件及训练池清单 SHA，恢复**曾进入已采纳训练池**的新 ID；与原 train 合成完整合法旧历史。`core/stream.py` 写 `本轮目录/legal_history.json`（JSON，仅来源/数量/ID 摘要），不再复制整份旧数据。未训练的新行仍在监测窗口。 |
| [`data/pool.py:select_warning_rows()`](../src/zhixun_harness/data/pool.py) 或 `all-untrained` 分支 | 获准 `plan.json` 的 `warning_round_ids`、当前累计快照、过去已提交的警告事件（JSON）。 | `warning-window` 只取所选轮次**首次出现**、现在仍可见且未训的新 ID，旧事件/快照 SHA 必须核对；`all-untrained` 直接取当前所有可见未训新行。结果为内存样本列表及选样清单字典，`core/stream.py` 将数量、来源轮次和 ID 摘要写入 `pool.json`（JSON）。 |
| `data/pool.py:select_history_rows()` / `build_pool()` | 完整合法旧历史、上述新行列表、原包 train/validation（样本 JSONL）及 `--history-mode`。 | 按下段规则选旧行，合并并去重；拒绝同 ID 内容冲突、特征形状变化、与 validation ID 或设备组重叠。`build_pool()` 写 `本轮目录/training_pool.jsonl`（真实训练样本 JSONL）并返回清单字典；`core/stream.py` 补充合法旧行数、实际旧/新行数和 SHA 后写 `pool.json`（JSON）。 |
| [`tasks/baseline.py:train_candidate()`](../src/zhixun_harness/tasks/baseline.py) | `training_plan.json`（JSON）、`training_pool.jsonl`、`selection.jsonl`（样本 JSONL）、父 `checkpoint.npz`。 | 以子进程调用赛事原 `baselines.train`，只给训练池和 selection；写 `本轮目录/candidate/checkpoint.npz`、`training.json`（JSON）、`history.jsonl`（训练过程 JSONL）。`validate_candidate()` 核对父/数据/配置/源码 SHA、训练步数增加、B 分钟单位及检查点不超过 64 MiB；完整候选才交 Verifier。 |

`core/stream.py` 先核对本轮累计快照和已提交事件，从原 train 加上**历次已采纳候选实际新增的 ID**重建完整合法旧历史；没有被采纳的候选不贡献旧行。它把合法历史的行数、来源及 ID 摘要写入 `legal_history.json`，不用再复制一份庞大的历史数据。当前父模型实际训练池由另一个读取过程取得，专门作为 K-S 的参考；两者不必相同。累计快照中以前见过但从未进入已采纳训练池的行，仍是待训练新行，只是不算“本轮首次到达”。

旧行抽取的**确切规则**：`full` 取全部合法旧行，现为默认。`sampled` 将 A 按来源批次和类别分组、组内依 `source_index` 切最多 4 段，每段保底 2 行，且 A 的原 train 全部保留；B 按轴承分组、依 `snapshot` 切最多 10 段，每段保底 3 行；C 按 FD/发动机分组、依 `cycle` 切最多 10 段，每段保底 2 行。剩余旧行按 ID 哈希排序、按组轮流补，目标是“保底行数、新行数两倍”二者较大者，但不超过全部旧行。`sampled-half` 同法，并把“至少一半旧历史”加入目标下限。抽样不修改合法旧历史或原 train 文件。有限回放仅参考 [Avalanche ReplayPlugin](https://github.com/ContinualAI/avalanche/blob/master/avalanche/training/plugins/replay.py) 思想；比例和工业分层由本项目试验，公开 A 对照后仍选择 `full`。

**例子**：baseline 的原 train 有 100 行；第一轮 4 条新行被训练并获准上线，但抽样回放只用了其中 60 条原 train。第二轮快照重发前 4 条并添 4 条。合法旧历史是原 100 条加已经训练的 4 条，共 104 条；K-S 参考是第一轮实际训练的 64 条；真正待训练的新行只有第二轮新增的 4 条。抽掉的 40 条原 train 既没有消失，也不会被错报成新数据。若第一轮候选被 gate 拒绝，那 4 条则仍在未训窗口，下一轮可以再次考虑。这个区分让回放比例可以单独试验，同时保持数据身份一致。

首次父模型调用原包训练 CLI 时用 `--from-baseline`，以后被采纳的父模型用 `--resume`；训练进程限制数学库线程并设 600 秒超时。候选目录存在不等于上线；它只是下一节待检查的产物。训练命令和检查点协议**直接使用赛事原基线代码**。未来多候选可参考 [Optuna Study/Trial](https://optuna.readthedocs.io/en/stable/reference/generated/optuna.study.create_study.html)，当前没有安装或运行 Optuna。

## 9. Verifier：候选怎样通过上线检查

[`verifier/gate.py:decide()`](../src/zhixun_harness/verifier/gate.py) 接收 `data/audit.py` 切出的 `本轮目录/gate.jsonl`（样本 JSONL）、`tasks/baseline.py:predict_rows()` 对同一批 gate 行写的 `parent_gate_predictions.jsonl` / `candidate_gate_predictions.jsonl`（预测 JSONL），以及 `candidate/training.json`（训练报告 JSON）。`analysis/metrics.py:calculate()` 先核对逐行预测格式，再分别计算父/候选指标；`core/stream.py` 将决定写成 `本轮目录/decision.json`（JSON：接受与否、总体收益、逐组结果、门槛和原因）。门控只在候选训练完成后读取 gate，不把 gate 交给训练器或下一轮经验检索。

程序先用相同样本、相同指标计算两版模型，检查训练耗时不超过 600 秒。A 要求 gate Macro-F1 至少高 0.005；B/C 要求 gate RMSE 至少相对降低 0.001。还检查每个来源组：A 的组指标不能比父模型低超过 0.05；B/C 的组 RMSE 不能高于“父组 RMSE × 1.05 + 1.0”。不满足任何必要条件就拒绝候选。任务 A 的 gate 各类还需至少 2 行。这些数字只供本地工程验收，尚未做统计噪声或工业成本标定。

为什么不直接用 selection 选最高分上线？训练器已经反复报告 selection 结果，方案也可能据它调整；再拿同一份样本声称独立放行会把选择的偶然好运算成收益。当前单候选也保持 selection/gate 分离。借鉴 [TFX Evaluator](https://www.tensorflow.org/tfx/guide/evaluator) 在评估数据上对比候选和现用模型，以及 [Raven Evolver](https://github.com/EverMind-AI/Raven/blob/main/evolver/README.md) 隔离验证的做法；**没有引入 TFX 或 Raven**。当前 gate 跨轮重复使用，只能称开发门控；平台隐藏评分仍由平台独立执行。

## 10. Improvement / Successor：换模型、保留模型与进入下一轮

| 脚本/关键函数 | 接收谁的什么（格式） | 决定与产物（格式） |
| --- | --- | --- |
| `core/stream.py` | `plan.json`、`decision.json`、候选训练报告（JSON），父/候选 `checkpoint.npz`。 | `NoTrain` 不生成候选；门控拒绝继续用父模型；可恢复的本轮错误记 `FallbackKeep`。写 `submission.json`（JSON：`promote`/`keep`、检查点路径/SHA、原因）及完整 `event.json`（JSON，逐文件 SHA）。 |
| [`registry/champion.py:finish_round()`](../src/zhixun_harness/registry/champion.py) | 本轮 `decision.json`、`event.json`、候选报告及旧 `state/<任务>.json`。 | 晋升前复核候选检查点 SHA；通过才原子改写 `work-<任务>/state/<任务>.json`（JSON）中的 Champion 检查点、训练配置、原包代码与父版本来源；未通过只登记轮次并保留完整旧 Champion。状态还记本轮事件 SHA，供下轮 Experience 校验。 |
| `integrations/local_platform.py:submit_decision()` | `submission.json` 的内容由 `core/stream.py` 作为字典提交，并由 [`integrations/platform.py:validate_decision()`](../src/zhixun_harness/integrations/platform.py) 核对任务、轮次、快照及检查点。 | 将决定写入 `平台目录/state.json`（JSON），返回回执；`core/stream.py` 写 `本轮目录/platform_receipt.json`（JSON）。相同决定可幂等重交；内容不同或前轮未提交则拒绝。确认后 `receive_round()` 才开放下一累计快照。 |

门控通过时，Registry 先核对候选 SHA，再把候选检查点、训练配置、代码来源和父检查点血缘**整套**写成新的活跃 Champion；拒绝、`NoTrain`、`FallbackKeep` 时保持原 Champion 引用和配置，不会仅“还原学习率”却留下新权重。候选目录和失败事实仍保留供追溯。本轮事件写好并将事件 SHA 记入状态，之后向本地平台提交 `promote` 或 `keep`，取得回执才读下一批。回执丢失后重启会核对事件、决定和提交文件，重交相同决定；不同内容不能冒充同一轮。

当前有明确的边界：可恢复的本轮数据、预测、训练或 gate 错误可走 `FallbackKeep`；初始 Champion 损坏、已提交事实被改、平台父检查点不一致或平台提交长期无法确认，程序不能安全猜测，仍会停止并保留现场。因此“无人值守”不等于任何故障都伪装成成功。版本晋升的职责参考 [TFX Pusher](https://www.tensorflow.org/tfx/guide/pusher) 的验证后发布流程，具体原子清单与幂等回执由本项目实现。

## 11. 想检查一轮时，文件从哪里看

本地新流的原数据转换在仓库外 `D:\智训引擎\_datasets\processed\public-A-v1/<任务>/`；累计快照在 `D:\智训引擎\_datasets\processed\monitor-stream-v1/<任务>/`。普通规则运行产物在 Git 忽略的 `runs/monitor-stream-v1/`，旧数据回放消融在 `runs/history-replay-v1/<模式>/`；原工业模型包始终在仓库外。每个任务和对照模式都有独立的 `platform-<任务>/`、`work-<任务>/`，可共同读取同一套只读累计快照。

| 想回答的问题 | 对应文件 | 怎样看 |
| --- | --- | --- |
| 本轮到底新增多少？ | `round-XX-*/snapshot.json`、`data_roles.json` | `snapshot.json` 的 `new_ids` 是首次出现的 ID；`data_roles.json` 的 `train_rows` 是当前快照 train 角色总行数，可能包含重发的已训练行，不能当本轮新增或待监测行数。 |
| 哪些属于合法旧历史？ | `legal_history.json`、已采纳轮次的 `pool.json` | 前者记录原 train、已采纳新增行的数量与 ID 摘要；后者能查这些新增 ID 当时怎样进入训练池。未抽中的旧行仍属于旧历史。 |
| 旧模型为什么报警？ | `evidence.json` | 看本批指标、selection 参照、`batch_ks_drift`、累计 `ks_drift`、`warnings`；样本不足时 `is_drift=null`。 |
| 为什么训练或不训练？ | `experience.json`、`experience_summary.json`、`plan.json` | 历史只含非 gate 事实；方案写动作、理由、参数和警告轮次。 |
| 实际用哪些样本训练？ | `pool.json`、`training_pool.jsonl`、`training_plan.json` | `pool.json` 对比合法旧行数与本轮实际旧/新行数；`training_pool.jsonl` 是唯一真正交给训练器的样本文件，`training_plan.json` 绑定其 SHA 与训练参数。 |
| 候选有没有被采用？ | `candidate/training.json`、`decision.json`、`submission.json` | 训练成功不等于被采用；`decision.accepted=true` 才会提交 `promote`。 |
| 下一轮承接哪个模型？ | `work-<任务>/state/<任务>.json`、`platform_receipt.json` | `champion.checkpoint` 是活跃版本；平台回执表明决定已收。 |

当前默认入口是 [`__main__.py`](../src/zhixun_harness/__main__.py)。在仓库根目录用具备固定 NumPy/SciPy 版本的 Python 运行，先设置 `PYTHONPATH=src`。以任务 A 为例，命令顺序如下；B/C 将任务号、数据目录和工作目录分别改为对应任务，B 转换时还需要 `--bearing-root` 指向已完整解压的轴承 CSV：

```powershell
$env:PYTHONPATH = 'src'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task A --raw-root 'D:\智训引擎\_datasets\raw' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-monitor-stream --task A --conversion-root 'D:\智训引擎\_datasets\processed\public-A-v1' --output-root 'D:\智训引擎\_datasets\processed\monitor-stream-v1'
python -B -m zhixun_harness platform-prepare --task A --platform-root runs/monitor-stream-v1/platform-A --stream-manifest 'D:\智训引擎\_datasets\processed\monitor-stream-v1\A\manifest.json'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs --runs-root runs/monitor-stream-v1/work-A stream --task A --platform-root runs/monitor-stream-v1/platform-A
```

第一条转换并核对原数据，第二条造十份累计快照，第三条在模拟平台登记十轮，第四条按轮做预测、决策、训练/门控和提交。**不要在默认流传 `--roles`**。可给最后一条加 `--max-rounds 1`，让它完整提交一轮后暂停；再用同一目录重跑即可继续。三任务完整命令、Docker 构建和独立预测入口见[公开 A 闭环与镜像说明](公开A闭环与镜像说明.md)第 4 节。

要运行决策试验，可在最后一条追加 `--decision-mode refined --pool-mode all-untrained`；旧历史默认 `--history-mode full`，也可在**独立运行目录**中指定 `sampled` 或 `sampled-half` 做消融。另有四组检测信号消融：`combined`、`performance-only`、`ks-only`、`always-train`。同一任务的不同试验可共同读取只读十轮快照，不用重切数据，也不要传 `--roles`；每组必须有自己的 `platform` 和 `work` 目录。已完成轮次中途更换任一模式会被拒绝。`native` 是不传开关时的流程，不属于固定 1 epoch 的同条件对照。

其余入口也各有用途，避免把历史演练和当前默认流混在一起：

| 程序 | 作用与输入 | 何时使用、输出什么 |
| --- | --- | --- |
| [`__main__.py`](../src/zhixun_harness/__main__.py) | 解析 `--task`、路径和子命令，调用相应程序。 | 当前 `prepare-public`、`prepare-monitor-stream`、`platform-prepare`、`stream` 都从这里进入；`status` 只读活跃模型状态。 |
| [`integrations/platform.py`](../src/zhixun_harness/integrations/platform.py) | 定义“取当前轮、提交决定”的最小接口，并核对提交中的任务、轮次、父检查点及模型文件。 | 本地由 `local_platform.py` 实现；正式平台实际字段仍待接。它不是赛事另发的 SDK。 |
| [`common.py`](../src/zhixun_harness/common.py) | 计算文件/JSON 的 SHA，按 UTF-8 读写 JSON，先写临时文件再替换，已有文件重试时比对内容。 | 被多个模块共用，防止半写入和同名产物被悄悄改掉。 |
| [`core/runner.py`](../src/zhixun_harness/core/runner.py)、[`core/replay.py`](../src/zhixun_harness/core/replay.py)、[`data/replay.py`](../src/zhixun_harness/data/replay.py)、[`strategy/replay.py`](../src/zhixun_harness/strategy/replay.py) | 分别负责旧单轮续训、旧多轮回放、从原 train 模拟增量/标签时序，以及根据旧回放历史调学习率。 | `run-once` / `replay` 仍可复现实验；原检查点见过这些样本，不能用它们证明真实新数据适应。 |
| [`data/public_stream.py`](../src/zhixun_harness/data/public_stream.py) 的旧 `prepare-stream` | 把公开新数据按整组预先分成 train/selection/gate 的研究流。 | 仅复现过去的整组角色实验；当前默认走同文件的 `prepare-monitor-stream`。 |
| [`integrations/bundle.py`](../src/zhixun_harness/integrations/bundle.py) | 从只读原包按 SHA 暂存镜像必需文件。 | `stage-baselines` 产出被 Git 忽略的 `bundle/`；不把公开 A 原档案、Alibi 或大模型权重放入镜像。 |

## 12. 参考来源、实际采用方式和仍缺什么

| 依据 | 实际借鉴或直接使用的内容 | 没有声称完成的部分 |
| --- | --- | --- |
| 赛事三份原基线的 `TASK.md` 与 `baselines/{data,model,train,predict}.py` | **直接调用原代码**做工业模型预测、续训，按任务协议校验检查点和输出；原包只读。 | 没有重写模型、修改原始权重或把工业模型训练成 Qwen。 |
| [RSI-Anything runner](https://github.com/Gen-Verse/RSI-Anything/blob/8ba44cd73ec6f57b151ec06e2f71a0726adfb687/src/rsi_anything/workflow/runner.py) | **思想参考**：任务分工、阶段身份、产物哈希和重启恢复。 | 未复制其代码或安装运行时；其 code repair 与世界模型不直接适用本赛题。 |
| [Alibi Detect KSDrift](https://docs.seldon.ai/alibi-detect/cd/methods/offline/ksdrift) 与 [CDCSDE](https://arxiv.org/html/2012.04759v3) | **思想参考**：逐特征 K-S/Bonferroni 与连续警告批次选样；本地自行实现两路简化规则。 | 没安装 Alibi，没实现 CDCSDE 六信号投票，也没证明阈值已校准。 |
| [Avalanche ReplayPlugin](https://github.com/ContinualAI/avalanche/blob/master/avalanche/training/plugins/replay.py) | **思想参考**：实验性有限历史回放；本项目单独实现按任务与时间段抽取，并保存完整合法历史。 | 未复制其代码或安装 Avalanche；当前公开 A 对照仍选择完整旧池。 |
| [RRSI history.py](https://github.com/google-research/rrsi/blob/main/rrsi/history.py) | **思想参考**：保存尝试、失败和可追溯来源；本项目另加 gate 信息过滤。 | 没复制其编辑记录实现，也没让训练师自改搜索策略。 |
| [Raven Evolver](https://github.com/EverMind-AI/Raven/blob/main/evolver/README.md) | **思想参考**：候选隔离、先验约束、验证后晋升；适配为工业检查点续训。 | 当前只有一个候选，没有照搬其多门、密封测试或代码编辑代理。 |
| [TFX Evaluator](https://www.tensorflow.org/tfx/guide/evaluator) 与 [Pusher](https://www.tensorflow.org/tfx/guide/pusher) | **职责参考**：评估候选对比现用模型，通过才发布。 | 未安装 TFX；开发 gate 不能替代平台隐藏评分。 |

当前框架的**可运行范围**是三任务公开 A 的规则驱动十轮、单候选续训与本地回执；三任务真实公开数据各已完成十轮。接下来仍需标定输入警报和监督阈值、分析训练池与 gate 的稳定性、接入 PyTRiO 指定 Qwen3.8-27B 的结构化诊断/方案/经验总结、实现多候选与可选 Strategy 改进、按正式 SwanLab 规范记录，并用平台实际运行协议验证镜像入口。没有这些证据，不能把当前本地结果称为正式 B 包成绩或完整自主 RSI。
