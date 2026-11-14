"""在未参与候选训练和筛选的 gate 集上比较父模型与候选模型。"""

from collections import defaultdict

from zhixun_harness.analysis.metrics import calculate
from zhixun_harness.data.audit import group_key


def decide(spec, gate_rows, parent_outputs, candidate_outputs, report, resource_limit_seconds):
    """根据 gate 指标和训练耗时返回接受或拒绝候选的决定。

    ``gate_rows`` 与两组预测必须逐行对应。A 要求 Macro-F1 绝对增益
    不低于 0.005；B/C 要求 RMSE 相对降低至少 0.001，并检查训练耗时。
    返回指标、增益、门槛与原因；这些门槛仅供本地工程验证，不是平台标准。
    """
    before = calculate(gate_rows, parent_outputs, spec)
    after = calculate(gate_rows, candidate_outputs, spec)
    if report["training_seconds"] > resource_limit_seconds:
        return {"accepted": False, "reason": "training time budget exceeded", "parent": before, "candidate": after}
    if spec["task_id"] == "A" and min(after["class_support"].values()) < 2:
        return {"accepted": False, "reason": "too few gate samples per class", "parent": before, "candidate": after}
    if spec["task_id"] in ("B", "C") and len({group_key(row, spec["task_id"]) for row in gate_rows}) < 1:
        return {"accepted": False, "reason": "empty gate groups", "parent": before, "candidate": after}
    metric = spec["metric"]
    parent_value, candidate_value = before[metric], after[metric]
    if spec["task"] == "classification":
        gain = candidate_value - parent_value
        accepted = gain >= 0.005
        threshold = "macro_f1 gain >= 0.005 (provisional)"
    else:
        gain = (parent_value - candidate_value) / max(parent_value, 1e-12)
        accepted = gain >= 0.001
        threshold = "relative RMSE reduction >= 0.001 (provisional)"
    grouped = defaultdict(list)
    for index, row in enumerate(gate_rows):
        grouped[group_key(row, spec["task_id"])].append(index)
    group_results = {}
    worst_group_ok = True
    for group, indices in grouped.items():
        subset = [gate_rows[index] for index in indices]
        old = calculate(subset, [parent_outputs[index] for index in indices], spec)[metric]
        new = calculate(subset, [candidate_outputs[index] for index in indices], spec)[metric]
        group_results[group] = {"rows": len(indices), "parent": old, "candidate": new}
        # 组级容差仅防明显遗忘；主指标仍须达到总体增益要求。
        if spec["task"] == "classification":
            worst_group_ok &= new >= old - 0.05
        else:
            worst_group_ok &= new <= old * 1.05 + 1.0
    accepted &= worst_group_ok
    reason = ("provisional performance gate passed" if accepted else
              "worst gate group regressed" if not worst_group_ok else "insufficient independent gain")
    return {"accepted": accepted, "reason": reason,
            "metric": metric, "gain": gain, "threshold": threshold, "parent": before, "candidate": after,
            "gate_groups": len(grouped), "worst_group_ok": worst_group_ok,
            "group_metrics": group_results}
