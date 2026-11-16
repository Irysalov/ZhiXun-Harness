"""汇总非 gate 警告并决定训练时机与最近警告批次。"""


RULE_VERSION = "stream-warning-v1-provisional"
MAX_WARNING_ROUNDS = 3
DECISION_MODES = ("native", "combined", "performance-only", "ks-only", "always-train", "refined")
POOL_MODES = ("warning-window", "all-untrained")


def resolve_pool_mode(decision_mode, pool_mode=None):
    """确定本轮训练池规则；旧模式的默认值保持不变。"""
    if decision_mode not in DECISION_MODES:
        raise ValueError("unknown decision mode")
    selected = pool_mode or ("warning-window" if decision_mode == "native" else "all-untrained")
    if selected not in POOL_MODES:
        raise ValueError("unknown pool mode")
    return selected


def assess_warnings(evidence, spec):
    """把本批监督退化与本批 K-S 输入变化分开标记，不读取 gate。

    监督指标是训练主依据；K-S 只作为输入变化的佐证。阈值是开发规则，
    不是 CDCSDE 六路投票或已标定的工业报警线。
    """
    if evidence["task_id"] != spec["task_id"]:
        raise ValueError("evidence belongs to another task")
    support = evidence["class_support"] or {}
    enough = (len(support) >= 2 and all(count >= 2 for count in support.values())
              if spec["task_id"] == "A" else
              evidence["new_rows"] >= 4 and len(evidence["groups"]) >= 1)
    if not enough:
        supervised = {"level": "insufficient", "oriented_drop": None}
    else:
        current = evidence["current_metrics"][spec["metric"]]
        reference = evidence["selection_reference"]
        if spec["task"] == "classification":
            labels = list(support)
            reference = sum(evidence["selection_class_f1"][label] for label in labels) / len(labels)
            current = sum(evidence["current_metrics"]["class_f1"][label] for label in labels) / len(labels)
            drop = reference - current
            level = "drift" if drop >= 0.03 else "warning" if drop >= 0.02 else "safe"
            severe = drop >= 0.10
        else:
            drop = current - reference
            level = ("drift" if current >= max(reference * 1.10, reference + 1.0) else
                     "warning" if current >= max(reference * 1.05, reference + 0.5) else "safe")
            severe = current >= max(reference * 1.30, reference + 2.0)
        supervised = {"level": level, "oriented_drop": drop, "severe": severe}
    batch_ks = evidence.get("batch_ks_drift") or {}
    input_level = ("disabled" if batch_ks.get("status") == "disabled" else
                   "warning" if batch_ks.get("status") == "tested" and batch_ks["is_drift"] else
                   "safe" if batch_ks.get("status") == "tested" else "insufficient")
    return {"supervised": supervised,
            "input_ks": {"level": input_level,
                         "affected_features": len(batch_ks.get("drifted_feature_indices") or [])}}


def _warning_round_ids(evidence, experience):
    """取当前父模型下各信号尚未结束的最近警告区，并保留当前批次。"""
    current_id = evidence.get("round_id")
    if current_id is None:
        return []
    history = [] if experience is None else experience["history"]
    parent_sha = evidence["reference_checkpoint_sha256"]
    selected = {current_id}
    for signal in ("supervised", "input_ks"):
        if evidence["warnings"][signal]["level"] not in ("warning", "drift"):
            continue
        for item in reversed(history):
            if item.get("reference_checkpoint_sha256") != parent_sha:
                break
            level = (item.get("warnings") or {}).get(signal, {}).get("level")
            if level not in ("warning", "drift"):
                break
            selected.add(item["round_id"])
    ordered = [item["round_id"] for item in history if item["round_id"] in selected]
    return (ordered + [current_id])[-MAX_WARNING_ROUNDS:]


def propose_plan(evidence, profile, spec, experience=None, *, decision_mode="native", pool_mode=None):
    """返回结构化 Train/NoTrain 提案，供确定性 Validator 再核验。

    监督明确退化可单独触发；轻度退化必须同时有本批 K-S 警告。
    纯输入漂移不触发训练。取警告信号最近尚未退出的批次并集，最多三轮；
    训练池实际样本仍由 Data 模块核对。阈值尚未用公开 A 前向流标定。
    """
    if evidence["task_id"] != spec["task_id"]:
        raise ValueError("evidence belongs to another task")
    pool_mode = resolve_pool_mode(decision_mode, pool_mode)
    if experience is not None and (experience.get("task_id") != spec["task_id"] or
                                   experience.get("scope") != "committed_non_gate_facts"):
        raise ValueError("experience has wrong task or evidence scope")
    warnings = evidence.get("warnings") or assess_warnings(evidence, spec)
    common = {"strategy_version": (RULE_VERSION if decision_mode == "native" else
                                    "refined-evidence-v1" if decision_mode == "refined" else
                                    f"ablation-v1-{decision_mode}"),
              "evidence_scope": "new_rows_and_selection_no_gate",
              "warning_round_ids": []}
    if evidence["new_rows"] == 0:
        return {**common, "action": "NoTrain", "reason": "no new labeled samples", "parameters": None}
    supervised = warnings["supervised"]
    input_ks = warnings["input_ks"]
    if supervised["level"] == "insufficient":
        return {**common, "action": "NoTrain", "reason": "insufficient independent labeled coverage",
                "parameters": None}
    if decision_mode == "refined":
        support = evidence["class_support"] or {}
        enough = (len(support) >= 2 and min(support.values()) >= 10
                  if spec["task_id"] == "A" else
                  evidence["new_rows"] >= 20 and len(evidence["groups"]) >=
                  (2 if spec["task_id"] == "B" else 3))
        if not enough:
            return {**common, "action": "NoTrain", "reason": "insufficient reliable batch coverage",
                    "parameters": None}
        history = [] if experience is None else experience["history"]
        previous = history[-1] if history else {}
        persistent = (previous.get("reference_checkpoint_sha256") ==
                      evidence.get("reference_checkpoint_sha256") and
                      (previous.get("warnings") or {}).get("supervised", {}).get("level")
                      in ("warning", "drift"))
        # 严重退化立即处理；普通退化要求上一轮持续或本轮输入变化佐证。
        trigger = ((supervised["level"] == "drift" and supervised.get("severe", False)) or
                   (supervised["level"] == "drift" and
                    (persistent or input_ks["level"] == "warning")) or
                   (supervised["level"] == "warning" and persistent and
                    input_ks["level"] == "warning"))
        reason = ("severe pre-update performance decline" if supervised.get("severe", False) else
                  "repeated or corroborated pre-update decline")
        no_train_reason = "decline lacks persistence or practical input shift"
    elif decision_mode in ("native", "combined"):
        trigger = (supervised["level"] == "drift" or
                   supervised["level"] == "warning" and input_ks["level"] == "warning")
        reason = ("pre-update supervised performance declined" if supervised["level"] == "drift"
                  else "supervised warning corroborated by input shift")
        no_train_reason = ("single supervised warning without corroboration"
                           if supervised["level"] == "warning" else
                           "input shift without supervised degradation"
                           if input_ks["level"] == "warning" else
                           "supervised performance has no clear decline")
    elif decision_mode == "performance-only":
        trigger = supervised["level"] == "drift"
        reason = "clear pre-update supervised decline"
        no_train_reason = "no clear supervised decline"
    elif decision_mode == "ks-only":
        trigger = input_ks["level"] == "warning"
        reason = "current batch K-S input shift"
        no_train_reason = "current batch K-S did not alarm or was not tested"
    else:
        trigger = True
        reason = "fixed every-batch training with sufficient new labels"
        no_train_reason = ""
    if not trigger:
        return {**common, "action": "NoTrain", "reason": no_train_reason, "parameters": None}
    if decision_mode != "native":
        return {**common, "action": "Train", "reason": reason,
                "warning_round_ids": (_warning_round_ids({**evidence, "warnings": warnings}, experience)
                                      if pool_mode == "warning-window" else [evidence["round_id"]]),
                "parameters": {"epochs": 1, "learning_rate": profile["learning_rate"],
                               "batch_size": profile["batch_size"]}}
    learning_rate = profile["learning_rate"]
    if experience is not None:
        trials = [item for item in experience["history"] if "selection_after" in item]
        if trials:
            last = trials[-1]
            gain = (last["selection_after"] - last["selection_before"] if spec["task"] == "classification"
                    else last["selection_before"] - last["selection_after"])
            if gain <= 0:
                learning_rate = max(profile["learning_rate"] / 2, 1e-6)
    return {**common, "action": "Train",
            "reason": reason,
            "warning_round_ids": _warning_round_ids({**evidence, "warnings": warnings}, experience),
            "parameters": {"epochs": 2 if supervised["severe"] else 1,
                           "learning_rate": learning_rate,
                           "batch_size": profile["batch_size"]}}
