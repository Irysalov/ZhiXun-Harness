"""按非 gate 历史选择本地回放的有界训练参数。"""


RULE_VERSION = "replay-selection-lr-v1"


def choose_replay_parameters(profile, experience, spec):
    """用上一轮 selection 增益决定是否将学习率减半。

    本规则只验证经验能影响后续计划，不声称是最优策略或 Qwen 决策。
    A 的主指标越高越好，B/C 的 RMSE 越低越好；不读取 gate 决定。
    """
    summary = experience["summary"]
    if summary["task_id"] != spec["task_id"] or summary["source_event_ids"] != experience["source_event_ids"]:
        raise ValueError("replay summary and experience context disagree")
    items = summary["items"]
    if not items:
        learning_rate = profile["learning_rate"]
        reason = "initial profile learning rate; no prior selection evidence"
    else:
        previous = items[-1]
        if previous["metric"] != spec["metric"]:
            raise ValueError("experience task or metric mismatch")
        improved = previous["kind"] == "selection_improved"
        learning_rate = previous["learning_rate"] if improved else max(previous["learning_rate"] / 2, 1e-6)
        reason = "keep learning rate after selection gain" if improved else "halve learning rate after no selection gain"
    return {"epochs": 1, "learning_rate": learning_rate, "batch_size": profile["batch_size"],
            "metadata": {"strategy_version": RULE_VERSION, "experience_event_ids": experience["source_event_ids"],
                         "experience_summary_sha256": experience["summary_sha256"],
                         "strategy_reason": reason, "evidence_scope": "selection_only_no_gate"}}
