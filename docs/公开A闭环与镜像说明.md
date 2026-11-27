# 公开 A 数据闭环与镜像（旧版）

**版本提示**：本文记录 SDK 接入前的本地规则版，旧 validation 默认参与验证的步骤只供复现旧实验。现行 SDK 版默认排除基线旧 train/validation；见[SDK 版本说明](../SDK/版本说明.md)和[关键实验说明](../SDK/关键实验说明.md)第 11 节。

**当时状态**：公开 A 三任务转换、监测专用十轮累计流、模拟平台登记和真实基线十轮本地实验已完成。旧整组角色流的实验仍可复现。官方 SDK 1.0.2 已取得但当时镜像未接入，PyTRiO Qwen3.8-27B 及 SwanLab 尚未接入。本说明记录该阶段程序，不把本地模拟成绩视为隐藏 B 包成绩。

## 1. 相对第三、四步初版增加了什么

`prepare-public` 将三套公开 A 原数据转换为经基线对照的 JSONL。新默认入口 `prepare-monitor-stream` 把原基线 train/validation 之外的样本安排为十轮累计快照，只确定到达轮次，不提前把新数据指定成 selection/gate。`platform-prepare --stream-manifest` 按清单校验并登记十轮。本地 `stream` 不传 `--roles`，因此原 validation 固定划分为 selection/gate。`stage-baselines` 暂存镜像必需的原基线；`predict` 是独立预测入口。

新默认流中，本轮新到达的所有样本都用于更新前预测、监督/漂移监测，并可在警告规则选中时进入训练池；未选中者保留为尚未训练的监测历史。原基线 train 是父模型已有训练池，原 validation 固定分为 selection/gate，二者始终不进入新数据快照。每轮还从已结算事件检索非 gate 历史并写经验摘要；上次候选在 selection 上未改善时，固定 Strategy 将本次学习率减半。训练器仍用赛事基线原代码，从活跃父检查点续训，不改原包。旧 `prepare-stream` + `stream --roles` 的整组角色流只用于重现以前的实验。

因此当前已经形成**本地规则驱动的多轮工业模型改进闭环**：新数据、更新前预测、训练决定、续训候选、独立开发门控、保留或晋升、经验继承、下一批。仍未形成由 Qwen 自主提出方案和修改 Strategy 的完整目标 RSI，也未通过平台正式运行协议验收。

## 2. 数据从哪里来、怎样隔离

| 任务 | 只读原始来源 | 转换规则 | 新默认十轮下发 |
| --- | --- | --- | --- |
| A 气体 | UCI 压缩包的 batch1-10 | 每行 128 特征与六类标签，保留原批次/行号。 | 原 batch3 到 10 依次开放；小批 4+5 合一轮，大批 6/7/10 各拆两轮。拆分用稳定 ID 哈希，不使用标签。 |
| B 轴承 | XJTU-SY 六卷 RAR 解压所得 15 根轴承、9,216 个振动 CSV | 每通道 10 项时域、7 项频域，共 34 特征；每根轴承按快照顺序给分钟 RUL。 | 剩余 3 根轴承各沿寿命快照顺序切十段；每轮同时增加三根轴承的一段，均只用于监测及候选训练。 |
| C 发动机 | C-MAPSS ZIP 的 train_FD001-004 | 每台发动机完整寿命序列，输入 3 工况量+21 传感器，标签为最后循环数减当前循环数。原档案的 test/RUL 文件不进转换。 | 剩余 108 台整机分十轮；按 FD 工况与样本量平衡，每台只在一轮首次到达。跨发动机没有可靠真实时间顺序，不声称模拟真实逐时到达。 |

`data/prepare_{gas,bearing,cmapss}.py` 逐行生成原包协议；`data/prepare_public.py` 同时用 ID、输入和标签核对原基线 train/validation，记录原档案 SHA 和转换产物 SHA。三任务已分别得到 A 13,910 行、B 9,216 行、C 160,359 行；全部 1,689/8,711/136,138 条基线参考行对照成功。转换清单仍标记 `eligible_for_training=false`，表示单靠格式转换不能决定训练权限。

`data/public_stream.py` 核查转换来源、基线重叠与完整来源组后，写只含新样本的 `manifest.json` 和十份累计 JSONL。A/B/C 新样本分别为 12,221/505/24,221 行；各轮新增量和文件 SHA 记入清单。重复生成会核对字节一致，绝不覆盖不同产物。数据放在仓库外 `_datasets/processed/monitor-stream-v1/`，不提交 Git。模拟平台按决定顺序开放清单，但底层文件预先存在本机，不能当作正式平台的系统级未来数据隔离；正式 B 包字段及权限仍须按实际下发核定。

## 3. 一轮由谁完成什么

| 综述部件 | 当前程序与输入 | 内部动作、输出和继承 |
| --- | --- | --- |
| AI system / System state | `core/stream.py`、`core/state.py`、`integrations/local_platform.py`；当前累计快照、活跃 Champion、预算/任务配置。 | 平台先只返回本轮；锁定状态，核对原包与父检查点 SHA，审计快照新增/重发/修订。若平台提供父检查点路径，必须与活跃 SHA 一致才续训。 |
| 数据漂移证据 | `analysis/ks_drift.py`、`drift.py`；当前父模型的训练池、晋升后已到达且未训练的 train 行。 | 逐特征双样本 K-S 检验，Bonferroni 校正；最多各取 2,048 行，少于 20 行记录为未检验。晋升后重置监测窗口，拒绝晋升则累积；不读取标签或 gate，也不单独触发训练。B/C 连续行相关，p 值只作线索。 |
| Experience | `experience/retrieve.py`、`summary.py`；已结算事件。 | 验证事件/计划/训练报告 SHA，仅提取新增量、漂移量、训练参数和 selection 改善，产出 `experience.json` 与 `experience_summary.json`；gate 结果留在事实账本，不送回提案器。 |
| Strategy | `strategy/policy.py`；本批非 gate 监督误差、K-S 与已结算警告历史。 | 明确监督退化直接 Train；轻度退化须有本批 K-S 警告佐证；仅输入漂移、单一轻度警告或证据不足则 NoTrain。最多回溯当前父模型下最近 3 个连续警告批次；上次 selection 未改善时降低学习率。阈值是暂定开发规则。 |
| Improver | `improver/validate.py`、`fixed.py`；Strategy 提案与父模型/数据 SHA。 | 校验任务、证据范围、epoch/学习率/batch 上限，并生成绑定输入的训练计划。当前没有 Qwen，也没有代码自修改。 |
| Target | `core/stream.py`、`data/pool.py`、`tasks/baseline.py`；完整合法旧历史、当前可见未训新行及两类选样规则。 | 用累计快照和已采纳训练池清单恢复完整合法旧历史；默认完整回放旧行，另按全部未训或警告窗口选新行；按 ID 去重，拒绝原 validation 的 ID 或设备组泄漏。父模型实际训练池另作 K-S 参考。调用原训练器并核对父 SHA、数据 SHA、训练步数、源码 SHA 和 64 MiB 检查点上限。 |
| Verifier | `verifier/gate.py`；未入训练/筛选的 gate、父与候选预测。 | 先比较 A Macro-F1 或 B/C RMSE 的总体增益，再检查每个 gate 分组的明显退化与训练耗时；这是反复复用的开发门，不是隐藏泛化测试。 |
| Improvement / Successor | `registry/champion.py`、`integrations/platform.py`；门控决定与候选。 | 通过才原子登记整个新检查点和配置；拒绝、NoTrain 或可恢复故障保留父版本。事件、决定、提交文件先落盘，再提交检查点路径/SHA 或 keep，取得回执后才读下一批。 |

`evidence.json` 的 `ks_drift` 比较当前父模型训练池与晋升后尚未训练的累计 `train` 行；`batch_ks_drift` 只比较本批新增行。两者保存样本量、逐特征 K-S p 值/距离、Bonferroni 阈值和受影响特征下标；少于 20 行时 `status=insufficient_rows`、`is_drift=null`，不能解释成“没有漂移”。`warnings` 同时保存本批监督退化等级和本批 K-S 等级。监督指标只来自本批新增、可见标签行；累计 K-S 仅供诊断，本批 K-S 只能佐证轻度监督退化，不能单独触发 Train。训练时 `plan.json`、`pool.json` 记录选中的警告轮次、每轮新增行数和所选 ID 摘要。A 的 F1、B/C 的 RMSE 警告阈值均为暂定值，需用公开 A 前向流标定。

局部异常会形成 `FallbackKeep`；初始 Champion 损坏、平台状态不可信或平台父检查点与本地状态不一致时不能安全猜测，仍会明确停止。`PlatformAdapter` 是本项目自行定义的接口，不是赛事 SDK；本地模拟器不等于官方接入。

## 4. 可复现的本地命令

在仓库根目录运行，下例是 PowerShell。`D:\智训引擎` 下的原包、原档案和解压目录均保持只读来源；`--runs-root` 选新的运行组。B 需先将 RAR 六卷完整解压到独立目录；转换完成后重复运行只允许得到相同字节。

```powershell
$env:PYTHONPATH = 'src'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task A --raw-root 'D:\智训引擎\_datasets\raw' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task B --raw-root 'D:\智训引擎\_datasets\raw' --bearing-root 'D:\智训引擎\_datasets\extracted\xjtu-sy-bearing' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task C --raw-root 'D:\智训引擎\_datasets\raw' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
foreach ($task in @('A','B','C')) {
  python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-monitor-stream --task $task --conversion-root 'D:\智训引擎\_datasets\processed\public-A-v1' --output-root 'D:\智训引擎\_datasets\processed\monitor-stream-v1'
  python -B -m zhixun_harness platform-prepare --task $task --platform-root "runs/monitor-stream-v1/platform-$task" --stream-manifest "D:\智训引擎\_datasets\processed\monitor-stream-v1\$task\manifest.json"
}
```

例如从 A 的第一轮开始（不传 `--roles`），`--max-rounds 1` 提交决定后暂停，再执行同一命令、不设该参数就会从第二轮继续。每个任务用独立的 `platform` 和 `work` 目录；B/C 将路径中的 `A` 换成相应任务。旧角色流若需复现，仍使用 `prepare-stream` 和 `stream --roles`，但与本目录分开。

```powershell
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs --runs-root runs/monitor-stream-v1/work-A stream --task A --platform-root runs/monitor-stream-v1/platform-A --max-rounds 1
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs --runs-root runs/monitor-stream-v1/work-A stream --task A --platform-root runs/monitor-stream-v1/platform-A
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs stage-baselines --output-root bundle
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_x86_64 --python-version 311 --implementation cp --abi cp311 --dest bundle/wheels numpy==1.26.4 scipy==1.15.3
docker build --network none -f docker/Dockerfile -t zhixun-harness:local .
docker save -o runs/zhixun-harness-local.tar zhixun-harness:local
```

`bundle/` 被 Git 忽略；它包含从官方原包逐 SHA 核验复制的代码、配置、三个初始检查点及各自原 `public/train`、`validation`，另有 Linux/AMD64、Python 3.11 的 NumPy 1.26.4 和 SciPy 1.15.3 wheel。Dockerfile 在安装前核对两份 wheel 的 SHA256，构建阶段可断网。完整公开 A 原档案、解压后的振动 CSV、隐藏 B 数据、Alibi 运行包和大模型权重**不进入镜像**。新增 K-S 版本镜像约 674 MB，低于 2 GB；尚未重新测量 `docker save` 归档大小。从新机器重建前需准备上述原包和 wheel，基础 Python 镜像若未缓存仍需先取得。独立预测命令是 `python -m zhixun_harness predict --task A --checkpoint <checkpoint.npz>`，从 stdin 读取原基线预测 JSONL，结果写 stdout。平台要求的启动命令与挂载位置需按正式运行说明核对。

## 5. 验收与距离成品

旧版公开 A 十轮结果仍在 `runs/public-A-final/`：A 有 5 次候选续训、4 次晋升，B 有 1 次续训并晋升，C 有 3 次续训、1 次晋升。它们是警告与选样规则接入前、旧角色流的记录。新默认流三任务共 36,947 条新样本已分成十轮，并在 `runs/monitor-stream-v1/` 完成真实基线运行：A/B/C 各有 10 份决定与回执；分别有 9/3/5 次候选进入门控、2/2/1 次采纳。三任务十轮 selection/gate 行数始终固定为 A 621/623、B 164/1515、C 16345/6704。该流的初版曾通过当时的 42 项 Linux 容器测试；当前旧数据回放版镜像则在同样 4 核/8 GiB、断网只读条件下通过现有 49 项测试。旧数据回放九组实验结果见[近期任务说明](近期任务说明.md)。这些本地结果只证明流程可运行，阈值、告警与收益仍需独立标定。

## 6. 官方 SDK 与当前镜像的差距

现已收到官方 `contest_harness` SDK 1.0.2，协议为 `contest.harness.workspace.v2`。正式镜像需安装该包，将官方模板放到 `/app/harness.py`，并提供包含 `train(rnd)`、`predict(sample, model_dir)` 的选手模块。训练用 `rnd.data` 读取公开投影、`rnd.parent.path()` 校验本轮父产物、`rnd.model()` 通过宿主调用绑定的大模型；候选从 `/workspace` 上传，依据平台测量结果调用 `rnd.finish()`。每轮必须引用真实模型调用 ID。预测逐行输出，不能等待 EOF。具体字段和现有代码差异见[官方 SDK 接入核对](官方SDK接入核对.md)。

当前镜像的默认入口仍是需要子命令的 `python -m zhixun_harness`，既未安装 SDK，也未提供上述正式入口。容器内 `predict` 和本地 `stream` 的既有验收不能证明 SDK `describe/train/predict` 通过。还需接入 PyTRiO 指定 Qwen3.8-27B 的结构化方案、平台候选测量和选择、SwanLab 规范记录，并做受限 Linux 与平台试运行。当前镜像尚不能称为正式提交兼容版本。
