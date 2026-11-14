# 公开 A 数据闭环与镜像

**状态**：公开 A 三任务转换、固定角色、累计流和真实基线续训已在本地执行；平台运行协议尚未实测，PyTRiO Qwen3.8-27B 及 SwanLab 尚未接入。本说明记录当前程序，不把本地模拟成绩视为隐藏 B 包成绩。

## 1. 相对第三、四步初版增加了什么

此前 `stream` 能处理符合基线 JSONL 协议的本地累计快照，却没有把赛事给的三套原始 A 数据转成可核验的新批次。现在增加 `prepare-public`、`prepare-stream`、`stage-baselines` 和 `predict` 四个入口。前三者分别负责原数据转换、预锁定数据角色与镜像基线暂存；`predict` 是不依赖 Harness 训练流程的标准输入/输出预测入口。

`stream --roles` 按预锁定的整批次/整设备用途拆开累计快照：只有 `train` 行参与本轮退化诊断和训练池，`selection` 行用于训练器验证，`gate` 行只由 Verifier 读取。每轮还从已结算事件检索非 gate 历史并写经验摘要；上次候选在 selection 上未改善时，固定 Strategy 将本次学习率减半。训练器仍是赛事基线原代码，候选来自活跃父检查点，不改原包。gate 增加最差分组退化约束；提交物记录实际检查点路径和 SHA。容器所需的基线代码、初始检查点及基线公开 train/validation 可以暂存进镜像。

因此当前已经形成**本地规则驱动的多轮工业模型改进闭环**：新数据、更新前预测、训练决定、续训候选、独立开发门控、保留或晋升、经验继承、下一批。仍未形成由 Qwen 自主提出方案和修改 Strategy 的完整目标 RSI，也未通过平台正式运行协议验收。

## 2. 数据从哪里来、怎样隔离

| 任务 | 只读原始来源 | 转换规则 | 本地研究角色 |
| --- | --- | --- | --- |
| A 气体 | UCI 压缩包的 batch1-10 | 每行 128 特征与六类标签，保留原批次/行号；按批次递增释放。 | 原基线 batch1=train、batch2=validation；batch3-10 整批次预分配角色。 |
| B 轴承 | XJTU-SY 六卷 RAR 解压所得 15 根轴承、9,216 个振动 CSV | 每通道 10 项时域、7 项频域，共 34 特征；每根轴承按快照顺序给分钟 RUL。 | 原基线 9 根=train、3 根=validation；余下 3 根中最大一根训练，其余供 selection/gate。 |
| C 发动机 | C-MAPSS ZIP 的 train_FD001-004 | 每台发动机完整寿命序列，输入 3 工况量+21 传感器，标签为最后循环数减当前循环数。原档案的 test/RUL 文件不进转换。 | 原基线 train/validation 整台隔离；其余发动机按组分配角色。 |

`data/prepare_{gas,bearing,cmapss}.py` 逐行生成原包协议；`data/prepare_public.py` 同时用 ID、输入和标签核对原基线 train/validation，记录原档案 SHA 和转换产物 SHA。三任务已分别得到 A 13,910 行、B 9,216 行、C 160,359 行；全部 1,689/8,711/136,138 条基线参考行对照成功。转换清单仍标记 `eligible_for_training=false`，表示单靠格式转换不能决定训练权限。

`data/public_stream.py` 再核查基线重叠与整组隔离，写一次性 `roles.json` 和 10 份累计快照。已见的初始 train、原 validation 不会作为“新样本”再次下发；未来组固定为 train/selection/gate，之后不能改角色。任务 A 的一个新批次可能只包含部分气体类别，Strategy 只比较该批实际出现且样本足够的类别；B/C 可由单个新设备组提出候选，再由独立 gate 裁决。数据均放在仓库外 `_datasets/processed/`，不提交 Git。**正式 B 包的角色和字段须以平台实际下发内容重新核定**，这里的预锁定清单仅供公开 A 本地研究。

## 3. 一轮由谁完成什么

| 综述部件 | 当前程序与输入 | 内部动作、输出和继承 |
| --- | --- | --- |
| AI system / System state | `core/stream.py`、`core/state.py`、`integrations/local_platform.py`；当前累计快照、活跃 Champion、预算/任务配置。 | 平台先只返回本轮；锁定状态，核对原包与父检查点 SHA，审计快照新增/重发/修订。若平台提供父检查点路径，必须与活跃 SHA 一致才续训。 |
| Experience | `experience/retrieve.py`、`summary.py`；已结算事件。 | 验证事件/计划/训练报告 SHA，仅提取新增量、漂移量、训练参数和 selection 改善，产出 `experience.json` 与 `experience_summary.json`；gate 结果留在事实账本，不送回提案器。 |
| Strategy | `strategy/policy.py`；本轮非 gate 证据、历史、原包默认配置。 | 按任务监督误差判断 Train/NoTrain；上轮 selection 未改善时降低学习率。漂移均值差只做诊断，不单独触发训练。阈值是开发规则。 |
| Improver | `improver/validate.py`、`fixed.py`；Strategy 提案与父模型/数据 SHA。 | 校验任务、证据范围、epoch/学习率/batch 上限，并生成绑定输入的训练计划。当前没有 Qwen，也没有代码自修改。 |
| Target | `data/pool.py`、`tasks/baseline.py`；初始 train、本轮累计 train 角色、活跃父检查点。 | 按 ID 去重，不反复追加历史；拒绝组泄漏；调用原 `baselines.train --resume/--from-baseline`，核对父 SHA、数据 SHA、训练步数、原源码 SHA 和 64 MiB 检查点上限。 |
| Verifier | `verifier/gate.py`；未入训练/筛选的 gate、父与候选预测。 | 先比较 A Macro-F1 或 B/C RMSE 的总体增益，再检查每个 gate 分组的明显退化与训练耗时；这是反复复用的开发门，不是隐藏泛化测试。 |
| Improvement / Successor | `registry/champion.py`、`integrations/platform.py`；门控决定与候选。 | 通过才原子登记整个新检查点和配置；拒绝、NoTrain 或可恢复故障保留父版本。事件、决定、提交文件先落盘，再提交检查点路径/SHA 或 keep，取得回执后才读下一批。 |

局部异常会形成 `FallbackKeep`；初始 Champion 损坏、平台状态不可信或平台父检查点与本地状态不一致时不能安全猜测，仍会明确停止。`PlatformAdapter` 是本项目自行定义的接口，不是赛事 SDK；本地模拟器不等于官方接入。

## 4. 可复现的本地命令

在仓库根目录运行，下例是 PowerShell。`D:\智训引擎` 下的原包、原档案和解压目录均保持只读来源；`--runs-root` 选新的运行组。B 需先将 RAR 六卷完整解压到独立目录；转换完成后重复运行只允许得到相同字节。

```powershell
$env:PYTHONPATH = 'src'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task A --raw-root 'D:\智训引擎\_datasets\raw' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task B --raw-root 'D:\智训引擎\_datasets\raw' --bearing-root 'D:\智训引擎\_datasets\extracted\xjtu-sy-bearing' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-public --task C --raw-root 'D:\智训引擎\_datasets\raw' --output-root 'D:\智训引擎\_datasets\processed\public-A-v1'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs prepare-stream --task A --conversion-root 'D:\智训引擎\_datasets\processed\public-A-v1' --output-root 'D:\智训引擎\_datasets\processed\research-stream-v2'
```

把 `roles.json` 中 `snapshots` 的 `path` 按顺序传给 `LocalPlatform.create()`，或用 `platform-prepare --snapshots <十个路径>` 登记。随后运行：

```powershell
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs --runs-root runs/public-A-final/work stream --task A --platform-root runs/public-A-final/platform --roles 'D:\智训引擎\_datasets\processed\research-stream-v2\A\roles.json'
python -B -m zhixun_harness --baseline-root 'D:\智训引擎' --config-root configs stage-baselines --output-root bundle
python -m pip download --only-binary=:all: --no-deps --platform manylinux2014_x86_64 --python-version 311 --implementation cp --abi cp311 --dest bundle/wheels --index-url https://pypi.tuna.tsinghua.edu.cn/simple numpy==1.26.4
docker build --network none -f docker/Dockerfile -t zhixun-harness:local .
docker save -o runs/zhixun-harness-local.tar zhixun-harness:local
```

`bundle/` 被 Git 忽略；它包含从官方原包逐 SHA 核验复制的代码、配置、三个初始检查点及各自原 `public/train`、`validation`，另有 Linux/AMD64、Python 3.11 的 NumPy 1.26.4 wheel。Dockerfile 在安装前将 wheel 的 SHA256 与 PyPI 官方发布摘要 `666dbfb6ec68962c033a450943ded891bed2d54e6755e35e5835d63f4f6931d5` 比对；镜像构建阶段可断网。完整公开 A 原档案、解压后的振动 CSV、隐藏 B 数据和大模型权重**不进入镜像**。当前构建后的 Linux/AMD64 镜像约 400 MB，`docker save` 归档约 98 MB，均低于 2 GB；从新机器重建前需准备上述原包和 wheel，基础 Python 镜像若未缓存仍需先取得。独立预测命令是 `python -m zhixun_harness predict --task A --checkpoint <checkpoint.npz>`，从 stdin 读取原基线预测 JSONL，结果写 stdout。平台要求的启动命令与挂载位置需按正式运行说明核对。

## 5. 验收与距离成品

本地 A 的统一版本十轮（`runs/public-A-final/`）包含 5 次候选续训、4 次晋升、1 次因旧批次退化拒绝；更早的 `runs/public-A-v2/` 首轮曾使用旧类别覆盖规则，仅作开发记录。B 十轮包含 1 次续训并晋升；C 十轮包含 3 次续训、1 次晋升、2 次拒绝。它们只证明公开 A 本地闭环执行，不代表隐藏 B 成绩或阈值已最优。25 项测试在 Windows 常规环境中通过 23 项、跳过 2 项需真实基线的测试；在 4 核/8 GiB、断网只读的 Linux 镜像内，25 项全部通过，包含真实 B 续训和 A/B/C 独立预测。

## 6. 平台对接不以另发 SDK 为前提

赛事目前没有说明会提供额外 SDK 软件包。此前文档把“平台运行协议”简称为 SDK，这是假设过强的措辞。已知要求包括 `docker save` 镜像、基于官方父检查点续训、独立预测入口、`checkpoint.npz` 产物及每轮先给出模型/不上线决定再取下一批；这些不要求安装 SDK。仍需核实的是平台如何启动容器、如何提供本轮数据/父检查点、如何接收结果及判定一次试运行成功。应先查提交页的运行说明与示例；若页面没有写全，再用有限的试运行回执定位差异，而不等待未确认存在的软件包。

当前镜像的默认入口是需要子命令的 `python -m zhixun_harness`。容器内 `predict` 和本地 `stream` 已验证，但直接执行 `docker run zhixun-harness:local` 不会自动跑正式十轮；必须按平台实际入口约定接线后再上传试运行。剩余工作还包括 PyTRiO 指定 Qwen3.8-27B 的结构化方案与有证据的总结、多 Trial 与独立 Strategy 修订门、SwanLab 规范记录和真实预算下的阈值标定。当前镜像是可运行的本地 Harness 载体，尚不能称为正式提交兼容版本。
