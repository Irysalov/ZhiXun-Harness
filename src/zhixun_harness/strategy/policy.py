"""在固定开发阈值内依据当前非 gate 证据决定训练或保留。"""


RULE_VERSION = "stream-rule-v2-provisional"


def propose_plan(evidence, profile, spec, experience=None):
    """返回结构化 Train/NoTrain 提案，供确定性 Validator 再核验。

    阈值仅供本地闭环演练，尚未用公开 A 跨批次回放标定。A 按本批
    实际出现的类别比较 F1，避免缺失类别被当作预测错误；B/C 可以用
    一个完整新设备组提出候选，是否上线仍由独立 gate 决定。
    特征均值变化只是诊断线索，不单独触发监督训练。
    """
    if evidence["task_id"] != spec["task_id"]:
        raise ValueError("evidence belongs to another task")
    common = {"strategy_version": RULE_VERSION, "evidence_scope": "new_rows_and_selection_no_gate"}
    if evidence["new_rows"] == 0:
        return {**common, "action": "NoTrain", "reason": "no new labeled samples", "parameters": None}
    if spec["task_id"] == "A":
        support = evidence["class_support"] or {}
        enough = len(support) >= 2 and all(count >= 2 for count in support.values())
    else:
        enough = evidence["new_rows"] >= 4 and len(evidence["groups"]) >= 1
    if not enough:
        return {**common, "action": "NoTrain", "reason": "insufficient independent labeled coverage",
                "parameters": None}
    current = evidence["current_metrics"][spec["metric"]]
    reference = evidence["selection_reference"]
    if spec["task"] == "classification":
        labels = list(evidence["class_support"])
        reference = sum(evidence["selection_class_f1"][label] for label in labels) / len(labels)
        current = sum(evidence["current_metrics"]["class_f1"][label] for label in labels) / len(labels)
        degraded = current <= reference - 0.03
        severe = current <= reference - 0.10
    else:
        degraded = current >= max(reference * 1.10, reference + 1.0)
        severe = current >= max(reference * 1.30, reference + 2.0)
    if not degraded:
        return {**common, "action": "NoTrain", "reason": "supervised performance has no clear decline",
                "parameters": None}
    learning_rate = profile["learning_rate"]
    if experience is not None:
        if experience.get("task_id") != spec["task_id"] or experience.get("scope") != "committed_non_gate_facts":
            raise ValueError("experience has wrong task or evidence scope")
        trials = [item for item in experience["history"] if "selection_after" in item]
        if trials:
            last = trials[-1]
            gain = (last["selection_after"] - last["selection_before"] if spec["task"] == "classification"
                    else last["selection_before"] - last["selection_after"])
            if gain <= 0:
                learning_rate = max(profile["learning_rate"] / 2, 1e-6)
    return {**common, "action": "Train", "reason": "pre-update supervised performance declined",
            "parameters": {"epochs": 2 if severe else 1,
                           "learning_rate": learning_rate,
                           "batch_size": profile["batch_size"]}}
