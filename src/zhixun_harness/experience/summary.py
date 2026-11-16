"""把非 gate 历史压成有来源、无因果臆断的本地经验摘要。"""


def summarize_non_gate(context, spec):
    """逐轮概括 selection 主指标变化，保留原事件 ID 和任务单位。

    这里只记录观察到的改善或未改善，不把开发门控结果当作训练信号，
    也不推断漂移原因。正式 Qwen 摘要接入后仍须核对这些事实来源。
    """
    items = []
    for record in context["history"]:
        if record["task_id"] != spec["task_id"] or record["selection_metric"] != spec["metric"]:
            raise ValueError("summary received an unrelated task or metric")
        gain = (record["selection_after"] - record["selection_before"] if spec["task"] == "classification"
                else record["selection_before"] - record["selection_after"])
        items.append({"event_id": record["event_id"], "round_id": record["round_id"],
                      "kind": "selection_improved" if gain > 0 else "selection_not_improved",
                      "metric": spec["metric"], "unit": spec["unit"],
                      "selection_before": record["selection_before"],
                      "selection_after": record["selection_after"],
                      "oriented_gain": gain, "learning_rate": record["learning_rate"]})
    return {"format": "zhixun.non-gate-summary.v1", "task_id": spec["task_id"],
            "scope": "reused_public_selection_development_only",
            "source_event_ids": context["source_event_ids"], "items": items}


def summarize_stream(context, spec):
    """将累计流历史压成成功、未改善或未完成的可追溯经验。"""
    if context.get("task_id") != spec["task_id"] or context.get("scope") != "committed_non_gate_facts":
        raise ValueError("stream summary received unrelated experience")
    items = []
    for record in context["history"]:
        if "selection_after" in record:
            gain = (record["selection_after"] - record["selection_before"] if spec["task"] == "classification"
                    else record["selection_before"] - record["selection_after"])
            kind = "selection_improved" if gain > 0 else "selection_not_improved"
        else:
            gain = None
            kind = "no_selection_result"
        items.append({"event_id": record["event_id"], "round_id": record["round_id"],
                      "kind": kind, "oriented_selection_gain": gain,
                      "action": record.get("action"), "batch_metric": record.get("batch_metric"),
                      "warnings": record.get("warnings")})
    return {"format": "zhixun.stream-summary.v1", "task_id": spec["task_id"],
            "scope": "non_gate_selection_only", "source_event_ids": context["source_event_ids"],
            "items": items}
