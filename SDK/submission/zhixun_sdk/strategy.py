"""把任务、可见状态和分析工具结果整理成训练师能够理解的输入。"""

from __future__ import annotations

import math
import json
import os
from pathlib import Path

from .cnn_adaptation import DEFAULT_SINGLE_ARCHITECTURE
from .data_roles import default_mode
from .experience import compact_trial, model_experience


PLAN_VERSION = "sdk-plan-v3"
STRATEGY_VERSION = "staged-evidence-and-trials-v14"
POOL_MODES = ("all-untrained", "recent-three")
OPTIMIZERS = ("AdamW", "Adam")
REGULARIZATIONS = ("none", "l2", "kl")
DEFAULT_ROUND_BUDGET_SECONDS = 540  # 平台未下发 wall_seconds 时，本轮最多使用的内部时间预算。


def c_train_policy() -> str:
    """返回 C 的训练策略；默认正常训练，保守短训仅供旧实验复现。"""
    policy = os.environ.get("ZHIXUN_C_TRAIN_POLICY", "standard")  # C 的候选可正常参与门控与上线。
    if policy not in ("baseline-only", "standard"):
        raise ValueError("ZHIXUN_C_TRAIN_POLICY 必须为 baseline-only 或 standard")
    return policy


def staged_decision_enabled(task_id: str) -> bool:
    """按任务选择是否额外请求训练判断；0/1 用于全任务对照，A 为提交默认。"""
    mode = os.environ.get("ZHIXUN_STAGED_DECISION", "A")  # A 的封存收益支持保留额外判断。
    if mode not in ("0", "1", "A"):
        raise ValueError("ZHIXUN_STAGED_DECISION 只能为 0、1 或 A")
    return mode == "1" or (mode == "A" and task_id == "A")


def validate_release_configuration(task_id: str) -> None:
    """核对提交配置的数据划分与网络实验开关。"""
    if os.environ.get("ZHIXUN_RELEASE_PROFILE") != "1":
        return
    expected_split = default_mode(task_id)
    if os.environ.get("ZHIXUN_SPLIT_MODE", expected_split) != expected_split:
        raise ValueError(f"提交镜像的 {task_id} 数据划分必须为 {expected_split}")
    if os.environ.get("ZHIXUN_TRAIN_TRIGGER_POLICY", "model") != "model":
        raise ValueError("提交镜像不启用实验性程序训练门槛")
    if task_id == "B":
        if os.environ.get("ZHIXUN_B_RECENT_GATE_POLICY", "off") != "off":
            raise ValueError("提交镜像的 B 近期 gate 规则必须为 off")
        expected = {"ZHIXUN_B_SEQUENCE_LENGTH": "10", "ZHIXUN_B_CNN_MODE": "single",
                    "ZHIXUN_B_CNN_INITIALIZATION": "fresh",
                    "ZHIXUN_B_SINGLE_ARCHITECTURE": "3x32-mean-12",
                    "ZHIXUN_B_FIXED_NORMALIZATION_BLEND": "1"}
        if any(os.environ.get(name) != value for name, value in expected.items()):
            raise ValueError("当前镜像的 B 网络必须是已选定的 32 通道单层 CNN")
        if (os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline") != "baseline" or
                os.environ.get("ZHIXUN_B_HISTORY_MODE", "none") != "none" or
                os.environ.get("ZHIXUN_B_BEARING_WEIGHTING", "sample") != "sample" or
                os.environ.get("ZHIXUN_B_DEGRADATION_FEATURES", "0") != "0"):
            raise ValueError("提交镜像不能启用 B 的探索性分支")
    if task_id == "C":
        disabled = ("ZHIXUN_C_ADAPTATION_MODE", "ZHIXUN_C_MIN_GATE_DEVICES",
                    "ZHIXUN_C_DEVICE_ROLE_POLICY",
                    "ZHIXUN_C_MAX_TRIALS", "ZHIXUN_C_SEQUENCE_LENGTH", "ZHIXUN_C_CNN_MODE",
                    "ZHIXUN_C_DEGRADATION_FEATURES", "ZHIXUN_C_SKILL_FILE",
                    "ZHIXUN_C_ALLOWED_MODEL_TYPE", "ZHIXUN_C_MAX_EPOCHS")  # C 实验配置不进入提交镜像。
        if (any(os.environ.get(name) for name in disabled) or
                os.environ.get("ZHIXUN_C_ARCHITECTURE", "baseline") != "baseline" or
                os.environ.get("ZHIXUN_C_CNN_INITIALIZATION", "parent") != "parent" or
                os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none") != "none" or
                os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none") != "none" or
                os.environ.get("ZHIXUN_C_SINGLE_ARCHITECTURE", DEFAULT_SINGLE_ARCHITECTURE) !=
                DEFAULT_SINGLE_ARCHITECTURE):
            raise ValueError("提交镜像的 C 任务只运行原始 MLP")


def training_epoch_limit(task_id: str) -> int | None:
    """返回单候选 epoch 上限；C 提交默认短训，常规实验可单独指定预算。"""
    if task_id == "C":
        if c_train_policy() == "baseline-only":
            return 1
        setting_name = "ZHIXUN_C_MAX_EPOCHS"
    elif task_id == "B":
        setting_name = "ZHIXUN_B_MAX_EPOCHS"
    else:
        return None
    configured_limit = os.environ.get(setting_name)  # 仅实验显式指定，提交默认不受影响。
    if configured_limit is None:
        return None
    try:
        limit = int(configured_limit)
    except ValueError as error:
        raise ValueError(f"{setting_name} 必须是 1..10000 的整数") from error
    if not 1 <= limit <= 10000:
        raise ValueError(f"{setting_name} 必须是 1..10000 的整数")
    return limit


def fixed_normalization_blend(task_id: str) -> float | None:
    """读取 B/C 结构对照的归一化比例；未设置时仍由训练方案决定。"""
    if task_id not in ("B", "C"):
        return None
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
    "B": "轴承剩余寿命回归：输入是当前振动特征，输出剩余分钟数；主指标 RMSE，兼看 MAE。公开行可能按极不均匀的批次到达，少量相邻时点不能当作独立设备；只依据可见编号判断设备和时间关系，预测仍逐行提交。",
    "C": "发动机剩余寿命回归：输入是当前循环的工况与传感器特征，输出剩余循环数；主指标 RMSE，兼看 MAE。新增训练数据按一台发动机的完整轨迹到达；不同发动机和工况可能有不同误差。L 型树仅在显式常规实验模式下可选。",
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
    "每轮以当前 data_roles 数量为准；上一轮没有 gate 只表示当时不能评估，不表示本轮仍无 gate。"
    "不同批次的 monitor 与 gate 是不同数据，不要把它们的指标直接相减后声称性能提升。"
    "一个候选失败只否定该训练池和参数的组合；若仍有新行，应检查同轮或后轮的其他可检验方案。"
    "即使本轮新增行是零，先看累计待训行、已有 gate 和上轮失败：只要仍有未解决的可检验假设，"
    "可以使用此前已下发且未参与当前父模型训练的行继续尝试，不能只因 new_rows=0 就停止。"
    "B/C 的新设备可能整台被留作 gate，造成 new_train=0 但 new_gate>0；这表示新数据到了，"
    "也可能使此前待训设备第一次具备独立 gate。"
    "当 device_training_opportunity.can_test_candidate_now 为 true 且此前从未完成候选训练时，"
    "根据待训设备的绝对误差和误差结构，判断是否有值得 gate 检验的训练假设；"
    "没有可比的历史性能不等于当前模型无需改进。不要把 pending_untrained_rows 当成父模型已训练的旧行。"
)

TRAINING_DECISION_INSTRUCTIONS = (
    "你是工业模型 Harness 的 Gate_1 训练判断模块。只根据已公开的本轮监测证据、"
    "当前父模型和真实历史，决定本轮是否值得尝试续训。"
    "待训行、监督误差、分布变化和先前失败均是参考；没有可检验的新方案时可不训练。"
    "先逐项核对本轮 data_roles.pending_train 和 data_roles.gate 的实际数量。"
    "上一轮因 gate 暂缺而停训，不代表本轮仍不可训练；一个失败候选也不代表其他参数或模型类型都失败。"
    "当累计待训行和 gate 都可用、父模型在未训行上有明显误差时，先检查 candidate_avenues 中尚未试过的方案，"
    "再决定是否停止全部训练。"
    "本轮无新增或只有极少新增时，pending_untrained_evidence 是父模型在累计待训池上的表现；"
    "结合真实训练历史判断是否尝试新方案，不要把小批的波动当成确定的漂移。"
    "若首批已有足够待训行和 gate，后续空批不必被动等待：结合父模型在累计待训池的误差、"
    "未试过的方案和重复候选检查，决定是否在当前轮尝试。"
    "本轮 monitor 和历史 gate 的分数来自不同数据，不能直接比较并据此断言模型已改善。"
    "不得访问隐藏评分、要求修改只读目录或生成命令。"
    "只返回 JSON 对象，恰好包含 need_train 布尔值和 reason 非空字符串。"
)

FIELD_GUIDE = {
    "task": "A 是六类气体识别；B 是轴承剩余分钟数；C 是发动机剩余循环数。task_introduction 说明该任务的目标和数据特点。",
    "round": "当前轮次。每轮平台重新下发截至当前的全部已公开行；new_rows 仅统计本轮首次出现的监测/训练角色行，不含本轮新到但留作 gate 的行。",
    "state_summary": "旧样本是此前已采纳工业模型实际训练过且现在仍合法可见的行；待训新样本是当前父模型未训练过的监测行。last_new_arrival_round 和 rounds_since_new_arrival 表示最近真实到达及已连续多少轮无新增。基线初始检查点本来已经训练，可见旧行=0 不表示模型从头开始。",
    "data_roles": "monitor/train 是可用于更新前预测和训练的行；gate 是独立于训练池的已公开留出行。A 按来源及类别分层，B 按轴承二十时点块划分，C 按完整发动机分组。角色首次到达时固定，累计重发不会重新分配。本轮数量看 new_train、new_gate、new_unused；新到设备整体留作 gate 时，new_train=0 不表示没有新数据。",
    "device_id_visibility": "仅 B：统计平台累计公开训练行及本轮首次到达行中可解析轴承编号的 ID 数量。public_input_fields 只列公开输入的字段名；预测样本按 SDK 不提供样本 ID。训练 ID 可解析不表示隐藏预测时能直接识别轴承。",
    "b_arrival_evidence": "仅 B：new_public_rows 是本轮真正首次出现的全部公开行；new_monitor_rows 和 new_gate_rows 是其中固定分给监测/训练与留出 gate 的数量；pending_train_rows 是父模型尚未训练的累计合法行。cumulative_gate_rows 包含早期大批；recent_gate_rows 在仅有首批时取首批 gate，后续到达后只取最近至多两次非首批到达的 gate。recent_gate_policy=balanced 且近期不足 minimum_recent_gate_rows=10 时程序暂缓训练候选；policy=off 时只用累计 gate 做门控。极少行的 RMSE 或 K-S 不足以确定漂移，累计 gate 也不等于本轮新增。",
    "monitoring_history": "available 是当前父模型上线后所有历史监测行；selected 是本轮实际采用的历史性能参照。C 整机实验不把不同发动机之间的 RMSE 差当作性能下降；无可比历史不等于模型没有问题。",
    "supervised": "父模型在本轮监测行上的有标签表现；drop 为正表示比可比历史差。level 是描述性分级，不替你决定训练。",
    "pending_untrained_evidence": "本轮监测行少于20时额外提供：当前父模型在有标签的累计待训行上的主指标和首次到达轮次。C 同时给出高低寿命段偏差；即使本轮新训练行是零，这些行仍可用于本轮训练；它们从未进入当前活跃父模型的已采纳训练历史，不是 gate。",
    "device_training_opportunity": "C 按完整发动机分组时，available_train_devices 和 available_gate_devices 是当前累计可见的训练及独立 gate 发动机数。can_test_candidate_now=true 表示有待训公开行且独立 gate 发动机数达到 minimum_gate_devices；new_gate>0、new_train=0 表示本轮新设备被留作验证。无法识别编号时设备数为 null，不要写成 0 台。",
    "task_skill": "仅 C 隔离实验提供的基线训练集汇总经验；作为待核对的训练建议，不含原始样本，不进入训练池或 gate。",
    "input_ks": "逐特征双样本 K-S；is_drift 仅说明输入边际分布变化，不能单独证明预测性能变差。",
    "analysis_tools": "每项都有 method、sample_scope、字段单位与限制；只引用 status=tested 的结果。normalization_diagnostics 衡量本轮监测行相对父检查点归一化范围的偏移和裁剪比例，不包含 gate。C 的 life_range_errors 用本轮可见标签分开统计真实剩余寿命 >=150 和 <60 循环的误差；signed_bias_pred_minus_true 为负表示低估，为正表示高估。high_rul_device_summary 展示可识别设备的差异，不能据此统一抬高所有设备的预测值。",
    "recent_experience": "最近最多三轮的 plan 是模型提议，execution 是实际执行结果：blocked_by_program 表示被程序拦截，completed_candidates 是已完成候选数，skipped_duplicates 是跳过的重复方案数，model_promoted 表示上线。trial_results.gate 是累计同集主指标；B 的 recent_gate_check 单列首批之后最近到达行的留出表现，gain 为正表示候选 RMSE 降低。group_check 只列最差设备和汇总，review.action 是实际审查动作。完整理由与设备明细留在审计区。一个候选失败只否定其实际训练池与参数。analysis.next_adjustments 是待验证建议；未采用时在 reason 说明依据。gate 不是独立隐藏分数。",
    "last_completed_trial": "仅 B：最近一次真正生成候选的轮次、参数和门控摘要。没有该字段表示尚无完成候选；不能把仅有 NoTrain、暂缓或空轮的轮次写成训练失败。引用过去的成功或失败时必须与该轮 trial_results 或本字段一致。",
    "epoch_limit_feedback": "仅启用单候选上限时使用。汇总已保存历史中实际训到当前上限、但 gate RMSE 没有低于父模型的候选次数及最近一次结果。",
    "previous_trial": "同轮上次方案的精简结果：拒绝时含父/候选 gate 主指标、最差设备和 review 动作；duplicate_candidate 表示同父权重、实际训练池和有效参数已训过，duplicate_of 指明原轮次与尝试号。下一候选仍从本轮原父检查点训练。",
    "plan_fields": "Train 必填 action、reason、epochs、learning_rate、batch_size、pool_mode；C 可选 baseline-mlp、c-ukf 或 c-l-tree。c-ukf 必须有至少四台完整训练发动机。其他训练字段可省略。NoTrain 可选 next_train_fraction。若填写 version，请使用 plan_version。",
    "candidate_avenues": "当前父模型可执行的模型类型及待比较方向；它们是可测方案，不是已经获得收益的结论。失败候选只否定其实际参数与训练池。",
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
                  previous_trial: dict | None = None,
                  training_decision: dict | None = None) -> dict:
    """返回交给 Improver 的 JSON 字典；不放原始数据、gate 样本或密钥。"""
    objective_metric = "macro_f1" if rnd.dataset_key == "A" else "rmse"  # 任务主指标决定收益方向。
    epoch_limit = training_epoch_limit(rnd.dataset_key)  # 与方案校验共用的本任务有效上限。
    c_baseline_hold = rnd.dataset_key == "C" and c_train_policy() == "baseline-only"
    gate_requirement = int(os.environ.get("ZHIXUN_C_MIN_GATE_DEVICES", "1")) if rnd.dataset_key == "C" else 1
    if gate_requirement not in (1, 2, 3, 4):
        raise ValueError("ZHIXUN_C_MIN_GATE_DEVICES 必须是 1..4")
    max_trials = int(os.environ.get("ZHIXUN_C_MAX_TRIALS", "1" if c_baseline_hold else "3")) if rnd.dataset_key == "C" else 3
    if not 1 <= max_trials <= 3:
        raise ValueError("ZHIXUN_C_MAX_TRIALS 必须是 1..3")
    roles = round_evidence.get("data_roles", {})  # 本轮可见训练行和独立 gate 的数量。
    gate_device_count = roles.get("gate_device_count")  # C 实验按整机计数；旧 B 上下文可能只提供 gate 行数。
    if gate_device_count is None and rnd.dataset_key == "B":
        gate_device_count = int(roles.get("gate", 0) > 0)
    context = {
        "task": rnd.dataset_key, "round": rnd.round_index,
        "task_introduction": TASK_DESCRIPTIONS[rnd.dataset_key],
        "objective": {"metric": objective_metric,
                      "direction": "higher" if rnd.dataset_key == "A" else "lower",
                      "unit": task_config.get("target_unit")},
        "field_guide": FIELD_GUIDE,
        "state_summary": state_summary,
        "evidence": round_evidence,
        "device_training_opportunity": {
            "can_test_candidate_now": bool(
                roles.get("mode") in ("device-isolated", "structure-aware") and
                roles.get("pending_train", 0) > 0 and
                gate_device_count is not None and gate_device_count >= gate_requirement),
            "minimum_gate_devices": gate_requirement,
            "available_gate_devices": gate_device_count,
            "available_train_devices": roles.get("train_device_count"),
            "parent_has_trained_pending_rows": False,
            "pending_labeled_rows": round_evidence.get("data_roles", {}).get("pending_train", 0),
            "independent_gate_labeled_rows": round_evidence.get("data_roles", {}).get("gate", 0),
            "this_round_new_gate_rows": round_evidence.get("data_roles", {}).get("new_gate", 0),
        } if rnd.dataset_key in ("B", "C") else None,
        "recent_experience": model_experience(experience_events),
        "candidate_avenues": (
            [{"model_type": "c-l-tree", "comparison": "换训练池、学习率或提升轮数，完整新拟合"}]
            if rnd.dataset_key == "C" and not c_baseline_hold and state_summary.get("parent_model_type") == "c-l-tree" else
            [{"model_type": "baseline-mlp", "comparison": "从父 MLP 进行一次短训，记录门控结果"}]
            if c_baseline_hold else
            [{"model_type": "c-ukf", "comparison": "续训父 MLP，从完整训练发动机拟合 UKF，再由设备隔离的内部折选择单分量或多寿命假设"},
             {"model_type": "baseline-mlp", "comparison": "从父 MLP 小步续训，比较学习率和训练池"},
             {"model_type": "c-l-tree", "comparison": "从合法训练池拟合轻量树，比较学习率和提升轮数"}]
            if rnd.dataset_key == "C" else
            [{"model_type": "current", "comparison": "从当前父模型比较训练池、学习率和训练轮数"}]),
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
            "weight_decay": "AdamW 的解耦权重衰减系数，非负；默认 0.01。选 Adam 时此值实际按 0 执行，原值保留在记录中。",
            "regularization": REGULARIZATIONS,
            "regularization_strength": "l2 为权重范数惩罚；kl 仅 A 分类可用，约束新模型输出别偏离本轮父模型；默认 none/0。",
            "normalization_blend": "输入归一化更新比例，0 保留父检查点统计量，1 使用本次合法训练池统计量，默认 0；B/C 的目标值缩放也同样更新。只用训练池，不用 gate。监测行裁剪较多时可实验 0.25 或 0.5，再由 gate 判断。",
            "next_train_fraction": ("未来整台设备分给训练角色的目标比例，0.2..0.95；每台新设备只能整体分给训练或 gate。省略或填 null 则沿用当前比例。"
                                    if rnd.dataset_key == "C" and round_evidence.get("data_roles", {}).get("mode") in
                                    ("device-isolated", "structure-aware") else
                                    "下一轮轴承时间块的训练比例，0.2..0.95；每二十时点保留两处间隔，其余作为 gate。无法识别轴承 ID 时按该比例稳定抽样。省略或填 null 则沿用当前比例。"
                                    if rnd.dataset_key == "B" else
                                    "下一轮新行中分为监测/可训练用途的比例，0.2..0.95；余下作为 gate。省略或填 null 则沿用当前比例。"),
            "epochs": (f"增加的训练轮数；{rnd.dataset_key} 每个候选最多 {epoch_limit}，超出时按上限训练并记录原请求。"
                       if epoch_limit is not None else
                       "增加的训练轮数，由你决定；训练器支持 1..10000，但必须考虑本轮 CPU 时间预算。"),
            "learning_rate": "正数且不超过 1；无需贴合基线学习率的固定倍数。",
            "batch_size": "正整数且不超过 65536，需考虑训练池规模与 CPU 内存。",
            "maximum_trials": max_trials,
        },
        "resource_budget": {**round_time_budget(rnd),
                            "max_output_tokens": rnd.max_output_tokens},
    }
    if rnd.dataset_key == "C":
        context["decision_requirements"].append(
            "检查 life_range_errors 中高寿命低估与低寿命高估是否同时存在，以及设备间差异；"
            "若提出修正方案，说明预期改善的寿命段和可能受损的寿命段，并以独立 gate 判断是否上线。")
        if round_evidence.get("data_roles", {}).get("mode") == "device-isolated":
            context["decision_requirements"].append(
                "不同发动机之间的 RMSE 不构成同机性能下降证据。当前没有可比历史时，"
                "仍可根据未训设备上的绝对误差、系统性偏差及已满足条件的独立 gate 提出一次训练实验。")
        adaptation_mode = os.environ.get("ZHIXUN_C_ADAPTATION_MODE", "standard")
        if adaptation_mode != "standard":
            context["fixed_training_method"] = {
                "name": adaptation_mode,
                "description": {
                    "head-parent": "冻结父 MLP 第一层，只更新末层；新权重向父权重收缩。",
                    "full-device-parent": "全层续训；每台训练发动机总权重相同，新权重向父权重收缩。",
                    "full-device-parent-trend": "设备等权和父约束之外，匹配同机相隔五循环的预测差。",
                    "full-device-parent-highlife": "设备等权和父约束之外，对真实剩余寿命至少150循环且被低估的训练行增加损失。",
                }.get(adaptation_mode, "未知实验方法"),
                "scope": "只作用于本轮合法训练池的 C 父 MLP；不使用 gate 标签优化参数。",
            }
    if rnd.dataset_key == "B":
        recent_policy_enabled = os.environ.get("ZHIXUN_B_RECENT_GATE_POLICY", "off") == "balanced"
        completed_trials = [(event["round"], trial) for event in experience_events
                            for trial in event.get("trial_results", [])
                            if trial.get("candidate_artifact_id")]  # 空轮与未执行提议不算训练历史。
        if completed_trials:
            last_round, last_trial = completed_trials[-1]
            context["last_completed_trial"] = {
                "round": last_round, "trial": compact_trial(last_trial)}
        context["decision_requirements"].append(
            "B 首次大量到达时没有可比历史，也可依据绝对误差、设备差异和足量 gate 试训。"
            "后续只有约十行时查看累计待训行，不把几行的误差当成确定退化。"
            "空轮若待训池与当前策略所需的 gate 仍足够，可提出不同方案；不得重复已训过的同一方案。"
            "若可见行只涉及一根轴承，同轴承时间留出的 gate 不证明跨轴承泛化。"
            "引用失败实验须写出真实的轮次和候选；NoTrain、暂缓及空轮不是 gate 失败。"
            "monitor、累计 gate、近期 gate 属于不同样本，不可直接比较其 RMSE 来断言过拟合。")
        if recent_policy_enabled:
            context["decision_requirements"].append(
                "B 近期 gate 少于十行时等待；候选只有累计 gate 达标且近期无明显退化才可采纳。")
    if (context["device_training_opportunity"] and
            context["device_training_opportunity"]["can_test_candidate_now"] and
            context["device_training_opportunity"]["this_round_new_gate_rows"] > 0):
        context["decision_requirements"].append(
            "本轮新设备整体进入 gate，但已有带标签的待训设备；这是首次可用独立设备验证的训练机会。"
            "先比较父模型在 pending_untrained_evidence 的误差并考虑一次短训，不要等待同一设备再次下发。")
    if rnd.dataset_key == "C" and not c_baseline_hold:
        parent_type = state_summary.get("parent_model_type", "baseline-mlp")
        context["plan_options"]["model_type"] = (
            "c-l-tree：当前父模型已是树，只能用本轮合法累计训练池重新拟合树。" if
            parent_type == "c-l-tree" else
            "baseline-mlp：沿用父 MLP 权重续训；c-ukf：先续训父 MLP，再从训练池至少四台完整发动机"
            "拟合滤波参数；"
            "先按设备隔离的三折 RMSE 从 24 种基础配置选 UKF，再在单分量、三分量和五分量之间选混合方案，"
            "允许回退单分量；随候选交付 extension.npz。"
            "首批有多台完整训练发动机时可以优先试验。"
            "c-l-tree：依据父检查点任务定义，"
            "用训练池拟合工况归一化、534 维因果特征和轻量树。"
            "树的 epochs 是提升轮数，learning_rate 生效；batch_size、optimizer、"
            "regularization 和 normalization_blend 不控制树拟合。"
            "只有 gate 改善且设备组检查通过才能晋升。")
        if os.environ.get("ZHIXUN_C_ALLOWED_MODEL_TYPE") == "baseline-mlp":
            context["candidate_avenues"] = [
                {"model_type": "baseline-mlp", "comparison": "只比较父 MLP 续训及本次固定的残差分支"}]
            context["plan_options"]["model_type"] = "本次隔离实验只允许 baseline-mlp。"
    if rnd.dataset_key == "C" and (skill_file := os.environ.get("ZHIXUN_C_SKILL_FILE")):
        if os.environ.get("ZHIXUN_RELEASE_PROFILE") == "1":
            raise ValueError("提交模式不能读取本地基线 skill 文件")
        skill_path = Path(skill_file)  # 只由本地实验配置指定，模型回复不能改动该路径。
        if skill_path.stat().st_size > 8192:
            raise ValueError("C 实验 skill 不得超过 8 KiB")
        skill = json.loads(skill_path.read_text(encoding="utf-8"))
        if (skill.get("version") != "c-baseline-skill-v1" or
                skill.get("use") != "advice_only" or
                not isinstance(skill.get("source_sha256"), str)):
            raise ValueError("C 实验 skill 的来源与用途声明无效")
        context["task_skill"] = skill  # 仅为训练师的决策建议，不加入训练池和检查点。
    if c_baseline_hold:
        context["plan_options"]["model_type"] = "仅 baseline-mlp；从父检查点作一次 1 epoch 短训并记录门控，本轮不晋升。"
        context["decision_requirements"].append(
            "C 当前采用保守提交策略：你仍决定 Train 或 NoTrain；Train 最多执行一个 1 epoch 候选，"
            "候选会提交并记录 gate 指标，但本轮始终保留父模型用于下一批。")
        context["plan_options"]["epochs"] = "可提议正整数；程序实际只训练 1 epoch，并保留原请求供审阅。"
    cnn_mode = os.environ.get(f"ZHIXUN_{rnd.dataset_key}_CNN_MODE")  # 本次实验固定的网络迁移方案。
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
        context["previous_trial"] = compact_trial(previous_trial)  # 同轮重试只传可执行反馈。
    if training_decision is not None:
        context["training_decision"] = training_decision  # Gate_1 的实际决定与理由。
    if epoch_limit is not None and not c_baseline_hold:
        context["decision_requirements"].append(
            f"若历史或本轮反馈显示 {epoch_limit} epoch 的 {rnd.dataset_key} 候选在 gate 主指标上仍无改善，"
            "不要继续增大或重复该 epoch 数；诊断数据池、归一化、学习率和正则化等因素，"
            "可降低 epoch 或调整其他参数；没有可检验的新方案时选择 NoTrain。")
        feedback = _epoch_limit_feedback(experience_events, epoch_limit)  # 也检查最近三轮以外的历史。
        if feedback is not None:
            context["epoch_limit_feedback"] = feedback
    return context
