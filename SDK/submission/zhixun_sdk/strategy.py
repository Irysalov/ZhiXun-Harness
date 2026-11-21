"""定义训练方案可搜索的范围，并从非 gate 经验组装大模型上下文。"""

from __future__ import annotations

from .experience import model_experience

PLAN_VERSION = "sdk-plan-v1"
STRATEGY_VERSION = "fixed-evidence-v3"
POOL_MODES = ("all-untrained", "warning-window")
HISTORY_MODES = ("full", "sampled-half", "sampled")
SYSTEM_INSTRUCTIONS = (
    "你是工业模型训练师。请依据证据和历史决定是否续训，只返回一个 JSON 对象，"
    "字段为 action(Train/NoTrain)、reason、epochs、learning_rate、batch_size、"
    "pool_mode、history_mode。NoTrain 可省略参数。不得引用未下发数据，"
    "不得要求从头训练。单独的 K-S 报警不能证明需要训练，"
    "须结合有标签的性能证据。最终由程序校验和门控。"
)


def rule_hint(round_evidence: dict, experience_events: list[dict]) -> str:
    """根据本轮监督信号和同父模型上轮报警，生成一条可检查的规则建议。"""
    supervised_signal = round_evidence["supervised"]
    if supervised_signal["level"] == "insufficient":
        return "NoTrain：新标签覆盖不足"
    previous_event = experience_events[-1] if experience_events else {}
    persistent_alarm = (previous_event.get("supervised_level") in ("warning", "drift") and
                        previous_event.get("parent_sha256") == round_evidence.get("parent_sha256"))
    if supervised_signal.get("severe") or supervised_signal["level"] == "drift" and persistent_alarm:
        return "Train：严重或连续的监督退化"
    return "NoTrain：目前缺少稳定的退化证据"


def build_context(rnd, round_evidence: dict, experience_events: list[dict],
                  task_config: dict) -> dict:
    """组装交给 Improver 的结构化上下文。

    输入本轮监测证据、近轮非 gate 事件和 A/B/C 训练默认值；
    返回可编码为 JSON 的字典，只包含最近三条经验与允许的选样范围。
    """
    return {"task": rnd.dataset_key, "round": rnd.round_index,
            "evidence": round_evidence, "recent_experience": model_experience(experience_events),
            "rule_hint": rule_hint(round_evidence, experience_events),
            "base_training": {key: task_config[key] for key in ("learning_rate", "batch_size")},
            "allowed_pool_modes": POOL_MODES, "allowed_history_modes": HISTORY_MODES}
