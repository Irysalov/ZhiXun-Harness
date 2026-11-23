"""把任务、可见状态和分析工具结果整理成训练师能够理解的输入。"""

from __future__ import annotations

from .experience import model_experience


PLAN_VERSION = "sdk-plan-v3"
STRATEGY_VERSION = "evidence-and-trials-v2"
POOL_MODES = ("all-untrained", "recent-three")
OPTIMIZERS = ("AdamW", "Adam")
REGULARIZATIONS = ("none", "l2", "kl")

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
    "不能读取隐藏评分集、不能要求修改 /app、/data、/previous、/state 或 /model；"
    "训练文件和候选只能写入 /workspace。只返回一个 JSON 对象，不要 Markdown 或命令。"
    "K-S 和监督指标是参考证据，不是强制训练开关。"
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
    "recent_experience": "最近最多三轮的方案、候选结果、是否采纳及简短诊断。门控结果可能已用于过去的尝试，不能把它当作独立隐藏分数。",
    "previous_trial": "同轮上次候选的父/候选 gate 指标、训练池和拒绝原因；可据此修改下一方案。每次尝试仍从本轮父检查点出发。",
    "plan_fields": "Train 必填 action、reason、epochs、learning_rate、batch_size、pool_mode；其他训练字段可省略。NoTrain 可选 next_train_fraction。若填写 version，请使用 plan_version。",
}


def build_context(rnd, round_evidence: dict, experience_events: list[dict],
                  task_config: dict, state_summary: dict,
                  previous_trial: dict | None = None) -> dict:
    """返回交给 Improver 的 JSON 字典；不放原始数据、gate 样本或密钥。"""
    objective_metric = "macro_f1" if rnd.dataset_key == "A" else "rmse"  # 任务主指标决定收益方向。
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
            "epochs": "增加的训练轮数，由你决定；训练器支持 1..10000，但必须考虑本轮 CPU 时间预算。",
            "learning_rate": "正数且不超过 1；无需贴合基线学习率的固定倍数。",
            "batch_size": "正整数且不超过 65536，需考虑训练池规模与 CPU 内存。",
            "maximum_trials": 3,
        },
        "resource_budget": {"wall_seconds": rnd.wall_seconds,
                            "max_output_tokens": rnd.max_output_tokens},
    }
    if previous_trial is not None:
        context["previous_trial"] = previous_trial
    return context
