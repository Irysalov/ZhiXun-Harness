"""把任务、可见状态和分析工具结果整理成训练师能够理解的输入。"""

from __future__ import annotations

import math
import os

from .cnn_adaptation import DEFAULT_SINGLE_ARCHITECTURE
from .experience import model_experience


PLAN_VERSION = "sdk-plan-v3"
STRATEGY_VERSION = "evidence-and-trials-v8"
POOL_MODES = ("all-untrained", "recent-three")
OPTIMIZERS = ("AdamW", "Adam")
REGULARIZATIONS = ("none", "l2", "kl")
C_MAX_EPOCHS = 500  # C 常规策略的单候选上限；提交版默认使用保守策略。
DEFAULT_ROUND_BUDGET_SECONDS = 540  # 平台未下发 wall_seconds 时，本轮最多使用的内部时间预算。


def c_train_policy() -> str:
    """返回 C 的训练策略：默认只做单次 1 epoch 试训，或显式恢复常规门控。"""
    policy = os.environ.get("ZHIXUN_C_TRAIN_POLICY", "baseline-only")  # 镜像内默认保留 C 父模型。
    if policy not in ("baseline-only", "standard"):
        raise ValueError("ZHIXUN_C_TRAIN_POLICY 必须为 baseline-only 或 standard")
    return policy


def validate_release_configuration(task_id: str) -> None:
    """提交镜像只运行 A 原模型、B 32 通道 CNN 和 C 原模型的选定路径。"""
    if os.environ.get("ZHIXUN_RELEASE_PROFILE") != "1":
        return
    if os.environ.get("ZHIXUN_SPLIT_MODE", "stable-three-way") != "stable-three-way":
        raise ValueError("提交镜像仅允许稳定三分的新数据划分")
    if os.environ.get("ZHIXUN_TRAIN_TRIGGER_POLICY", "model") != "model":
        raise ValueError("提交镜像不启用实验性程序训练门槛")
    if task_id == "B":
        expected = {"ZHIXUN_B_SEQUENCE_LENGTH": "10", "ZHIXUN_B_CNN_MODE": "single",
                    "ZHIXUN_B_CNN_INITIALIZATION": "fresh",
                    "ZHIXUN_B_SINGLE_ARCHITECTURE": "3x32-mean-12",
                    "ZHIXUN_B_FIXED_NORMALIZATION_BLEND": "1"}
        if any(os.environ.get(name) != value for name, value in expected.items()):
            raise ValueError("提交镜像的 B 网络必须是已选定的 32 通道单层 CNN")
        if (os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline") != "baseline" or
                os.environ.get("ZHIXUN_B_HISTORY_MODE", "none") != "none" or
                os.environ.get("ZHIXUN_B_BEARING_WEIGHTING", "sample") != "sample" or
                os.environ.get("ZHIXUN_B_DEGRADATION_FEATURES", "0") != "0"):
            raise ValueError("提交镜像不能启用 B 的探索性分支")
    if task_id == "C":
        disabled = ("ZHIXUN_C_SEQUENCE_LENGTH", "ZHIXUN_C_CNN_MODE",
                    "ZHIXUN_C_DEGRADATION_FEATURES")  # 这些字段只属于未采用的 C 时间模型。
        if (any(os.environ.get(name) for name in disabled) or
                os.environ.get("ZHIXUN_C_ARCHITECTURE", "baseline") != "baseline" or
                os.environ.get("ZHIXUN_C_CNN_INITIALIZATION", "parent") != "parent" or
                os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none") != "none" or
                os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none") != "none" or
                os.environ.get("ZHIXUN_C_SINGLE_ARCHITECTURE", DEFAULT_SINGLE_ARCHITECTURE) !=
                DEFAULT_SINGLE_ARCHITECTURE):
            raise ValueError("提交镜像的 C 任务只运行原始 MLP")


def training_epoch_limit(task_id: str) -> int | None:
    """返回当前任务的单候选 epoch 上限；B 默认不限，实验时从环境变量读取。"""
    if task_id == "C":
        if c_train_policy() == "baseline-only":
            return 1
        if os.environ.get("ZHIXUN_C_ARCHITECTURE") == "lstm":
            return 80  # 双向 LSTM 的 CPU 实验上限，给 SDK 门控及完成帧预留时间。
        return C_MAX_EPOCHS
    if task_id != "B":
        return None
    configured_limit = os.environ.get("ZHIXUN_B_MAX_EPOCHS")  # 只用于 B 的可选实验，不改变默认值。
    if configured_limit is None:
        return None
    try:
        limit = int(configured_limit)
    except ValueError as error:
        raise ValueError("ZHIXUN_B_MAX_EPOCHS 必须是 1..10000 的整数") from error
    if not 1 <= limit <= 10000:
        raise ValueError("ZHIXUN_B_MAX_EPOCHS 必须是 1..10000 的整数")
    return limit


def fixed_normalization_blend(task_id: str) -> float | None:
    """读取 B/C 结构对照的归一化比例；未设置时仍由训练方案决定。"""
    if task_id not in ("B", "C"):
        return None
    if task_id == "C" and os.environ.get("ZHIXUN_C_ARCHITECTURE") == "lstm":
        return 0.0  # LSTM 首次单独拟合合法训练池，后续 0 表示不混入新池统计量。
    setting = os.environ.get(f"ZHIXUN_{task_id}_FIXED_NORMALIZATION_BLEND")
    if setting is None:
        return None
    try:
        blend = float(setting)
    except ValueError as error:
        raise ValueError(f"ZHIXUN_{task_id}_FIXED_NORMALIZATION_BLEND 必须在 0..1") from error
    if not math.isfinite(blend) or not 0 <= blend <= 1:
        raise ValueError(f"ZHIXUN_{task_id}_FIXED_NORMALIZATION_BLEND 必须在 0..1")
    return blend


def round_time_budget(rnd) -> dict:
    """读取平台给出的轮次秒数；缺失时返回保守的 Harness 内部预算及来源。"""
    platform_seconds = rnd.wall_seconds  # 官方 SDK 用 frame.get() 读取，字段缺失时为 None。
    if type(platform_seconds) in (int, float) and math.isfinite(platform_seconds) and platform_seconds > 0:
        return {"wall_seconds": max(1, int(platform_seconds)), "source": "platform"}
    return {"wall_seconds": DEFAULT_ROUND_BUDGET_SECONDS, "source": "harness_default"}

TASK_DESCRIPTIONS = {
    "A": "气体传感器六分类：输入是传感器特征，输出一种气体；主指标 Macro-F1，兼看 Accuracy 和逐类召回。不同来源批次可能有传感器漂移和类别比例变化。",
    "B": "轴承剩余寿命回归：输入是当前振动特征，输出剩余分钟数；主指标 RMSE，兼看 MAE。相邻时点有关联，不能把相近点当作完全独立的证据。",
    "C": "发动机剩余寿命回归：输入是当前循环的工况与传感器特征，输出剩余循环数；主指标 RMSE，兼看 MAE。不同发动机和工况可能有不同误差。",
}

SYSTEM_INSTRUCTIONS = (
    "你是工业模型训练师。平台已在本消息前加入官方任务介绍；你只使用本轮已公开的数据和平台父检查点。"
    "你的工作是读懂监测与分析结果，自主决定 Train 或 NoTrain。训练时提出可执行的续训方案；"
    "父检查点已经由平台预训练；可见旧行数量为零只表示平台没有重发基线旧数据，不能说父模型从未训练。"
    "每次失败后可根据回传的评估结果调整下一次尝试。同一轮所有尝试必须从同一个父检查点开始。"
    "同一父检查点、实际训练池和有效训练参数的候选只训练一次；若收到 duplicate_candidate，"
    "请改变训练池或有效训练参数，或者选择 NoTrain。只修改 reason 不会形成新候选。"
    "不能读取隐藏评分集、不能要求修改 /app、/data、/previous、/state 或 /model；"
    "训练文件和候选只能写入 /workspace。只返回一个 JSON 对象，不要 Markdown 或命令。"
    "K-S 和监督指标是参考证据，不是强制训练开关。"
    "历史 plan 只是提议；只有 execution 显示完成候选时才表示真的训练过，"
    "blocked_by_program 表示方案被程序拦截，模型和归一化统计量均未更新。"
    "每轮先核对最近的实际训练、门控、失败候选和经验诊断，再决定是否改变训练时机与参数。"
    "经验中的 next_adjustments 是待验证建议：若采纳，应在方案字段中落实；若不采纳，"
    "应在 reason 中解释当前证据为何支持维持或改用其他方案。"
    "连续多轮 gate 改善不等于新设备泛化改善，不能只因上轮通过就重复同一配置。"
)

FIELD_GUIDE = {
    "task": "A 是六类气体识别；B 是轴承剩余分钟数；C 是发动机剩余循环数。task_introduction 说明该任务的目标和数据特点。",
    "round": "当前轮次。每轮平台重新下发截至当前的全部已公开行，new_rows 仅指本轮首次出现且分为监测/可训练用途的行。",
    "state_summary": "旧样本是此前已采纳工业模型实际训练过且现在仍合法可见的行；待训新样本是当前父模型未训练过的监测行。基线初始检查点本来已经训练，可见旧行=0 不表示模型从头开始。",
    "data_roles": "monitor/train 是可用于更新前预测和训练的行；gate 是独立于训练池的已公开留出行。当前比例指本轮新行的分配，比例调整只能从下一轮新行生效。",
    "monitoring_history": "available 是当前父模型上线后所有历史监测行；selected 是本轮实际采用的历史性能参照。无可比历史不等于模型没有问题。",
    "supervised": "父模型在本轮监测行上的有标签表现；drop 为正表示比可比历史差。level 是描述性分级，不替你决定训练。",
    "input_ks": "逐特征双样本 K-S；is_drift 仅说明输入边际分布变化，不能单独证明预测性能变差。",
    "analysis_tools": "每项都有 method、sample_scope、字段单位与限制；只引用 status=tested 的结果。normalization_diagnostics 衡量本轮监测行相对父检查点归一化范围的偏移和裁剪比例，不包含 gate。",
    "recent_experience": "最近最多三轮的 plan 是模型提议，execution 是实际执行结果：blocked_by_program 表示被程序拦截，attempts 是获准进入候选调度的方案数，completed_candidates 是完成训练并提交的候选数，skipped_duplicates 是未重训的重复方案数，model_promoted 表示候选上线。trial_results.gate_accepted 是真实性能门控结果；acceptance_rule=c_baseline_hold 表示 C 候选只评估不继承，即使 gate 通过也保留父模型。analysis.next_adjustments 是上轮待验证的参数方向；生成本轮方案时核对是否落实，未落实时在 reason 说明依据。门控结果不是独立隐藏分数。",
    "epoch_limit_feedback": "C 默认使用；B 启用单候选上限时使用。汇总已保存历史中实际训到当前上限、但 gate RMSE 没有低于父模型的候选次数及最近一次结果。",
    "previous_trial": "同轮上次方案的结果：拒绝时含父/候选 gate 指标；duplicate_candidate 表示同父权重、实际训练池和有效参数此前已训过，duplicate_of 指明原轮次与尝试号。本轮后续尝试仍从原父检查点出发。",
    "plan_fields": "Train 必填 action、reason、epochs、learning_rate、batch_size、pool_mode；其他训练字段可省略。NoTrain 可选 next_train_fraction。若填写 version，请使用 plan_version。",
}


def _epoch_limit_feedback(events: list[dict], limit: int) -> dict | None:
    """从已保存候选中找出训到当前上限却未改善 gate 的真实记录。"""
    failures = []  # 每项仅含轮次、尝试序号和父/候选 RMSE，不读取 gate 原始样本。
    for event in events:
        for trial in event.get("trial_results", []):
            evaluation = trial.get("evaluation") or {}
            gain = evaluation.get("gain")  # 回归 gate 的正收益表示候选 RMSE 下降。
            if ((trial.get("plan") or {}).get("epochs") != limit or
                    evaluation.get("metric") != "rmse" or
                    type(gain) not in (int, float) or not math.isfinite(gain) or gain > 0):
                continue
            failures.append({"round": event["round"], "attempt": trial.get("attempt"),
                             "parent_rmse": evaluation.get("parent"),
                             "candidate_rmse": evaluation.get("candidate")})
    return {"count": len(failures), "latest": failures[-1]} if failures else None


def build_context(rnd, round_evidence: dict, experience_events: list[dict],
                  task_config: dict, state_summary: dict,
                  previous_trial: dict | None = None) -> dict:
    """返回交给 Improver 的 JSON 字典；不放原始数据、gate 样本或密钥。"""
    objective_metric = "macro_f1" if rnd.dataset_key == "A" else "rmse"  # 任务主指标决定收益方向。
    epoch_limit = training_epoch_limit(rnd.dataset_key)  # 与方案校验共用的本任务有效上限。
    c_baseline_hold = rnd.dataset_key == "C" and c_train_policy() == "baseline-only"
    context = {
        "task": rnd.dataset_key, "round": rnd.round_index,
        "task_introduction": TASK_DESCRIPTIONS[rnd.dataset_key],
        "objective": {"metric": objective_metric,
                      "direction": "higher" if rnd.dataset_key == "A" else "lower",
                      "unit": task_config.get("target_unit")},
        "field_guide": FIELD_GUIDE,
        "state_summary": state_summary,
        "evidence": round_evidence,
        "recent_experience": model_experience(experience_events),
        "decision_requirements": [
            "先区分上一轮提议、实际执行、候选被拒和已采纳更新；用真实结果诊断主要误差来源。",
            "比较最近的参数及经验建议；沿用相同参数或改变参数都说明与当前证据的关系。",
            "分析本轮新数据与已训旧数据的数量、偏差方向和设备组覆盖，不把 gate 收益称为新设备泛化收益。",
            "reason 简述可检验的训练假设、选择参数的原因及需要防范的退化。",
        ],
        "base_training": {key: task_config[key] for key in ("learning_rate", "batch_size")},
        "plan_version": PLAN_VERSION,
        "plan_options": {
            "pool_mode": POOL_MODES,
            "new_data_fraction": "本轮待训新行中抽取的比例，(0,1]；省略表示全部。",
            "old_new_ratio": "期望回放旧行数/本次选中新行数，非负；旧行不足时用全部。省略或填 null 表示全部合法旧行。",
            "optimizer": OPTIMIZERS,
            "weight_decay": "AdamW 的解耦权重衰减系数，非负；默认 0.01。Adam 不使用它。",
            "regularization": REGULARIZATIONS,
            "regularization_strength": "l2 为权重范数惩罚；kl 仅 A 分类可用，约束新模型输出别偏离本轮父模型；默认 none/0。",
            "normalization_blend": "输入归一化更新比例，0 保留父检查点统计量，1 使用本次合法训练池统计量，默认 0；B/C 的目标值缩放也同样更新。只用训练池，不用 gate。监测行裁剪较多时可实验 0.25 或 0.5，再由 gate 判断。",
            "next_train_fraction": "下一轮新行中分为监测/可训练用途的比例，(0,1)；余下作为 gate。省略则沿用当前比例。",
            "epochs": (f"增加的训练轮数；{rnd.dataset_key} 每个候选最多 {epoch_limit}，超出时按上限训练并记录原请求。"
                       if epoch_limit is not None else
                       "增加的训练轮数，由你决定；训练器支持 1..10000，但必须考虑本轮 CPU 时间预算。"),
            "learning_rate": "正数且不超过 1；无需贴合基线学习率的固定倍数。",
            "batch_size": "正整数且不超过 65536，需考虑训练池规模与 CPU 内存。",
            "maximum_trials": 1 if c_baseline_hold else 3,
        },
        "resource_budget": {**round_time_budget(rnd),
                            "max_output_tokens": rnd.max_output_tokens},
    }
    if c_baseline_hold:
        context["decision_requirements"].append(
            "C 当前采用保守提交策略：你仍决定 Train 或 NoTrain；Train 最多执行一个 1 epoch 候选，"
            "候选会提交并记录 gate 指标，但本轮始终保留父模型用于下一批。")
        context["plan_options"]["epochs"] = "可提议正整数；程序实际只训练 1 epoch，并保留原请求供审阅。"
    cnn_mode = os.environ.get(f"ZHIXUN_{rnd.dataset_key}_CNN_MODE")  # 本次实验固定的网络迁移方案。
    if rnd.dataset_key == "C" and os.environ.get("ZHIXUN_C_ARCHITECTURE") == "lstm":
        context["industrial_model_architecture"] = {
            "mode": "two-layer-bidirectional-lstm", "window_length": 30,
            "meaning": "输入当前及此前最多 29 个循环的工况和传感器；六个工况类别只由首轮合法训练池拟合。"
                       "网络在窗口内部双向计算，但不读取当前循环之后的数据。"
                       "预测端没有发动机编号，按训练池标定的特征跳变门槛断开匿名历史。",
            "control": "你可选择是否训练、训练池、学习率、epoch、批量、优化器和正则化。"
                       "网络结构固定，归一化统计量继承首轮训练池。",
        }
        context["plan_options"]["normalization_blend"] = (
            "LSTM 固定为 0：首次建网从首轮合法训练池拟合统计量；后续不再混入新训练池统计量。")
    if cnn_mode in ("residual", "converted", "paper", "single", "paper-first"):
        ablation = os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline")  # B 论文首层的单因素消融项。
        context["industrial_model_architecture"] = {
            "window_length": int(os.environ[f"ZHIXUN_{rnd.dataset_key}_SEQUENCE_LENGTH"]),
            "mode": cnn_mode,
            "meaning": ("保留父 MLP 主输出，另用最近时间窗口的轻量 1D CNN 学习修正量；"
                        "新分支初始输出为零，首次迁移不改变父预测。"
                        if cnn_mode == "residual" else
                        "将父 MLP 第一层权重放入 1D CNN 当前时间片，过去时间片初始为零；"
                        "此后整个第一层用因果窗口学习，首次迁移不改变父预测。"
                        if cnn_mode == "converted" else
                        "论文结构适配实验：10 点因果窗口、三层 1D 卷积及全连接回归头；"
                        "父 MLP 权重嵌入卷积网络的有效路径，首次迁移不改变父预测。"
                        if cnn_mode == "paper" else
                        "论文首层规格适配：核宽 2、32 通道、50 单元回归头，输入为赛事 34 维特征的"
                        "最近十点因果序列；随机初始化，不继承父权重。当前只启用 " + ablation +
                        " 消融项；真实标签仍是当前行剩余分钟数。"
                        if cnn_mode == "paper-first" else
                        "10 点原始特征输入，单层三点卷积、8 通道均值汇聚及 12 单元回归头；"
                        "不作对数变换或因果平滑，首次由训练池统计量随机初始化。"),
            "control": "结构由本次对照实验固定；你可以调整训练方案 JSON 中的学习率、epoch、数据池等字段。",
        }
        if cnn_mode == "paper-first":
            context["industrial_model_architecture"]["ablation"] = ablation
        if cnn_mode == "single":
            architecture = os.environ.get(
                f"ZHIXUN_{rnd.dataset_key}_SINGLE_ARCHITECTURE", DEFAULT_SINGLE_ARCHITECTURE)
            context["industrial_model_architecture"]["single_architecture"] = architecture
            context["industrial_model_architecture"]["meaning"] = (
                rnd.dataset_key + " 单层 CNN 结构对照，固定为 " + architecture +
                "：名称依次表示卷积核宽、通道数、时间均值/展平、回归头单元数。"
                "使用十点因果窗口，首次随机初始化；"
                "本次只能调整训练方案 JSON 中的数据池、学习率和训练轮数等字段。")
            if rnd.dataset_key == "C":
                preprocessing = os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none")
                context["industrial_model_architecture"]["input_preprocessing"] = {
                    "mode": preprocessing,
                    "meaning": {
                        "none": "保留原始 24 维输入。",
                        "smooth": "各时间点只取当前及过去最多 18 个循环的均值。",
                        "select": "只从合法训练池按同机 Spearman 时间相关性选九个传感器，保留工况设置。",
                        "smooth-select": "先作 18 点因果平滑，再只从合法训练池选九个传感器；保留工况设置。",
                    }[preprocessing],
                    "control": "本次预处理模式由对照实验固定；gate 与封存数据不参与拟合。",
                }
                if os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none") == "plateau":
                    context["industrial_model_architecture"]["fpt_labels"] = {
                        "mode": "plateau",
                        "meaning": "仅用本轮训练池的完整发动机轨迹估计退化起点；"
                                   "起点之前的训练 RUL 固定为起点的剩余循环数。",
                        "evaluation": "gate 和封存评分仍使用原始真实 RUL；此设置由实验固定。",
                    }
        if (rnd.dataset_key == "B" and cnn_mode == "paper" and
                os.environ.get("ZHIXUN_B_CNN_INITIALIZATION") == "fresh"):
            context["industrial_model_architecture"]["meaning"] = (
                "三层 CNN 在首次转换时随机初始化全部权重并清空优化器动量；"
                "父检查点只提供任务、特征定义及来源，不继承父预测能力。"
                "候选上线后，后续轮次沿用该 CNN 权重继续训练。")
    fixed_blend = fixed_normalization_blend(rnd.dataset_key)  # 对照实验仅锁定一个变量。
    if fixed_blend is not None:
        context["plan_options"]["normalization_blend"] = (
            f"本次对照固定为 {fixed_blend:g}；仅用合法训练池计算新统计量。"
            "方案可省略该字段；若填写，实际执行仍采用固定值。")
        context["decision_requirements"].append(
            f"本次对照的 normalization_blend 固定为 {fixed_blend:g}，不要把它作为可调参数。")
    if previous_trial is not None:
        context["previous_trial"] = previous_trial
    if epoch_limit is not None and not c_baseline_hold:
        context["decision_requirements"].append(
            f"若历史或本轮反馈显示 {epoch_limit} epoch 的 {rnd.dataset_key} 候选在 gate 主指标上仍无改善，"
            "不要继续增大或重复该 epoch 数；诊断数据池、归一化、学习率和正则化等因素，"
            "可降低 epoch 或调整其他参数；没有可检验的新方案时选择 NoTrain。")
        feedback = _epoch_limit_feedback(experience_events, epoch_limit)  # 也检查最近三轮以外的历史。
        if feedback is not None:
            context["epoch_limit_feedback"] = feedback
    return context
