"""保存每轮事实，并让模型根据可审阅结果生成下轮可用的诊断。"""

from __future__ import annotations

import json
import os


PLAN_FIELDS = ("action", "model_type", "epochs", "learning_rate", "batch_size",
               "pool_mode", "new_data_fraction", "old_new_ratio", "optimizer",
               "weight_decay", "regularization", "regularization_strength",
               "normalization_blend", "next_train_fraction")


def compact_trial(trial: dict) -> dict:
    """保留一项候选的可复用参数与评估结论，不把审计原文重复发给模型。"""
    plan = trial.get("plan") or {}  # 真正提交的候选方案；reason 留在完整事件中供人工查看。
    pool = trial.get("pool") or {}  # 训练池只传新旧行数和实际抽样方式。
    gate = trial.get("evaluation") or {}  # 开发 gate 的同集父/候选主指标。
    group = trial.get("group_check") or {}  # 设备检查只传汇总和退化最明显的设备。
    recent_gate = trial.get("recent_gate_check") or {}  # B 后续小批次的独立留出检查。
    review = trial.get("verifier_review") or {}  # Gate_2 的最终动作及来源。
    ranked_groups = sorted((group.get("groups") or {}).items(),
                           key=lambda item: item[1].get("gain", 0))[:3]
    return {
        "attempt": trial.get("attempt"), "status": trial.get("status"),
        "plan": {key: plan[key] for key in PLAN_FIELDS if key in plan},
        "pool": {key: pool[key] for key in ("selected_new", "selected_old",
                                         "new_sampling", "old_sampling") if key in pool},
        "gate": {key: gate[key] for key in ("metric", "parent", "candidate", "gain",
                                             "accuracy_gain", "forgotten_classes") if key in gate},
        "group_check": {"status": group.get("status"),
                        "group_macro_gain": group.get("group_macro_gain"),
                        "worst_group_gain": group.get("worst_group_gain"),
                        "worst_groups": [{"name": name, "gain": score.get("gain")}
                                         for name, score in ranked_groups]},
        "recent_gate_check": {key: recent_gate[key] for key in
                              ("status", "rows", "gain", "accepted") if key in recent_gate},
        "review": {key: review[key] for key in ("action", "basis", "status") if key in review},
        "accepted": trial.get("accepted"), "error_type": trial.get("error_type"),
        "duplicate_of": trial.get("duplicate_of"),
    }


def make_event(rnd, parent_sha: str, round_evidence: dict | None,
               plan: dict | None, decision: str, reason: str,
               evaluation_gain: float | None = None,
               trial_results: list[dict] | None = None) -> dict:
    """把本轮可见监测、方案和实际候选结果合成一条事实记录。"""
    trials = trial_results or []  # 每项只含方案、训练池数量和公开 gate 的汇总指标。
    return {"round": rnd.round_index, "parent_sha256": parent_sha,
            "new_rows": round_evidence["new_rows"] if round_evidence else None,
            "supervised_level": round_evidence["supervised"]["level"] if round_evidence else None,
            "ks_alarm": round_evidence["input_ks"]["is_drift"] if round_evidence else None,
            "plan": plan, "decision": decision, "reason": reason,
            "evaluation_gain": evaluation_gain,
            "trial_results": trials}


def model_experience(events: list[dict]) -> list[dict]:
    """向下一轮提供最近三轮的短经验；完整理由和门控明细仍留在状态审计区。"""
    allowed_fields = ("round", "new_rows", "supervised_level", "ks_alarm", "plan",
                      "decision", "evaluation_gain", "selection_gain", "analysis")
    summaries = []
    for event in events[-3:]:
        summary = {key: event[key] for key in allowed_fields if key in event}
        if isinstance(summary.get("plan"), dict):
            summary["plan"] = {key: summary["plan"][key] for key in PLAN_FIELDS
                               if key in summary["plan"]}
        analysis = summary.get("analysis")  # 只回流有来源的原因与下一次调整，不重复事实叙述。
        if isinstance(analysis, dict):
            summary["analysis"] = {key: analysis.get(key, [])
                                   for key in ("likely_causes", "next_adjustments")}
        attempts = event.get("trial_results") or []  # 已获准的训练方案；重复方案也留痕但不执行训练。
        completed = sum("candidate_artifact_id" in trial for trial in attempts)  # 已生成并提交的候选数。
        duplicates = sum(trial.get("status") == "duplicate_candidate" for trial in attempts)
        permission = event.get("training_permission") or {}  # 本轮可选程序门槛的实际判断。
        blocked = (permission.get("allowed") is False and
                   (event.get("plan") or {}).get("action") == "Train")
        status = ("blocked_by_program" if blocked else
                  "candidate_accepted" if event.get("decision") == "CandidateAccepted" else
                  "candidate_rejected" if completed else
                  "duplicate_candidate" if duplicates else
                  "attempt_failed" if attempts else "not_executed")
        summary["execution"] = {"status": status, "attempts": len(attempts),
                                "completed_candidates": completed,
                                "skipped_duplicates": duplicates,
                                "model_promoted": event.get("decision") == "CandidateAccepted"}
        if len(attempts) > 2:
            scored = [(index, trial["evaluation"].get("gain", float("-inf")))
                      for index, trial in enumerate(attempts)
                      if isinstance(trial.get("evaluation"), dict)]
            best_index = max(scored, key=lambda item: item[1])[0] if scored else len(attempts) - 1
            shown_indices = sorted({best_index, len(attempts) - 1})  # 最有希望与最后一次反馈。
            summary["omitted_trials"] = len(attempts) - len(shown_indices)
            summary["trial_results"] = [compact_trial(attempts[index]) for index in shown_indices]
        else:
            summary["trial_results"] = [compact_trial(trial) for trial in attempts]
        summaries.append(summary)
    return summaries


def evaluation_gain(task_id: str, training_report: dict) -> float:
    """计算候选在本轮共用评估集上的主指标收益；正数表示改善。"""
    metric = "macro_f1" if task_id == "A" else "rmse"
    before = training_report["validation_before"][metric]
    after = training_report["validation_after"][metric]
    return after - before if task_id == "A" else before - after


def _diagnostic_facts(event: dict, round_evidence: dict | None) -> tuple[list[str], dict]:
    """从真实指标生成不可由模型改写的观察，以及可选择的待验证问题线索。"""
    completed = sum("candidate_artifact_id" in trial for trial in event["trial_results"])
    duplicates = sum(trial.get("status") == "duplicate_candidate" for trial in event["trial_results"])
    observations = [f"第 {event['round']} 轮提出 {len(event['trial_results'])} 个训练方案，"
                    f"实际完成 {completed} 个候选、跳过 {duplicates} 个重复方案；"
                    f"最终决定 {event['decision']}。"]
    options = {}  # 代码到证据、解释的映射；模型只能选择这些有出处的线索。
    permission = event.get("training_permission") or {}  # 实际执行时的程序训练门槛。
    if permission.get("allowed") is False and (event.get("plan") or {}).get("action") == "Train":
        observations.append("模型提出 Train，但程序训练门槛未通过；本轮没有执行续训，也没有更新模型权重或归一化统计量。")
    if event["supervised_level"] == "no_reference":
        options["no_comparable_history"] = {"hypothesis": "缺少同父模型可比历史，训练时机仍需后续轮验证",
                                             "evidence": "supervised_level=no_reference"}
    b_arrival = (round_evidence or {}).get("b_arrival_evidence") or {}
    if b_arrival and not b_arrival["can_check_recent_gate"]:
        observations.append(f"B 近期独立 gate 只有 {b_arrival['recent_gate_rows']} 行；"
                            "本轮暂不能用它判断后续小批次的上线风险。")
    trials = [item for item in event["trial_results"] if isinstance(item.get("evaluation"), dict)]
    if trials:
        last = trials[-1]
        evaluation = last["evaluation"]
        metric = evaluation["metric"]
        parent = evaluation["parent"]
        candidate = evaluation["candidate"]
        gate_accepted = evaluation.get("accepted", last.get("accepted", False))  # 兼容旧实验缺少独立 gate 结论的记录。
        observations.append(f"第 {last['attempt']} 次候选的 gate {metric}：父模型 {parent:.4f}，候选 {candidate:.4f}；"
                            f"性能 gate {'通过' if gate_accepted else '未通过'}。")
        if last.get("acceptance_rule") == "c_baseline_hold":
            observations.append("C 保守策略只保留候选和 gate 结果，本轮父模型继续用于下一批预测。")
        if evaluation["gain"] > 0:
            options["candidate_improved"] = {"hypothesis": "本次参数组合对当前 gate 有收益，可在下一批继续检查",
                                             "evidence": f"gate.{metric}: {parent:.4f} -> {candidate:.4f}"}
        else:
            options["candidate_not_improved"] = {"hypothesis": "本次参数组合未改善当前 gate，应试其他配置或训练池",
                                                 "evidence": f"gate.{metric}: {parent:.4f} -> {candidate:.4f}"}
        parent_metrics = evaluation.get("parent_metrics") or {}
        candidate_metrics = evaluation.get("candidate_metrics") or {}
        if metric == "macro_f1":
            if "accuracy" in parent_metrics and "accuracy" in candidate_metrics:
                observations.append(f"gate Accuracy：父模型 {parent_metrics['accuracy']:.4f}，候选 {candidate_metrics['accuracy']:.4f}。")
            for label, score in candidate_metrics.get("class_f1", {}).items():
                if candidate_metrics.get("class_support", {}).get(label, 0) == 0:
                    observations.append(f"gate 没有 {label} 样本，无法判断该类是否改善；候选该类 F1={score:.4f}。")
                    options["missing_gate_class"] = {"hypothesis": "gate 类别覆盖不足，单轮门控无法判断所有气体的变化",
                                                     "evidence": f"gate.class_support.{label}=0"}
        else:
            if "mae" in parent_metrics and "mae" in candidate_metrics:
                observations.append(f"gate MAE：父模型 {parent_metrics['mae']:.4f}，候选 {candidate_metrics['mae']:.4f}。")
    tools = (round_evidence or {}).get("analysis_tools") or {}
    confusion = tools.get("confusion_matrix") or {}
    if confusion.get("status") == "tested" and confusion.get("largest_confusions"):
        error = confusion["largest_confusions"][0]
        options["class_confusion"] = {"hypothesis": "当前监测行存在明显的类别混淆，可针对该类比较后续方案",
                                      "evidence": f"monitor.{error['actual']}->{error['predicted']}={error['rows']}"}
    distribution = tools.get("class_distribution") or {}
    divergence = distribution.get("js_divergence_bits")
    if divergence is not None and divergence >= .05:
        options["class_mix_shift"] = {"hypothesis": "当前监测行的类别比例与可见历史不同，可能影响总指标",
                                      "evidence": f"monitor.js_divergence_bits={divergence:.4f}"}
    errors = tools.get("prediction_errors") or {}
    if errors.get("status") == "tested" and abs(errors["signed_bias"]) > errors["absolute_error_median"]:
        options["systematic_bias"] = {"hypothesis": "当前寿命预测存在明显方向性偏差，可测试更合适的续训配置",
                                      "evidence": f"monitor.signed_bias={errors['signed_bias']:.4f}"}
    normalization = tools.get("normalization_diagnostics") or {}
    if normalization.get("status") == "tested":
        clipped = normalization["row_any_clip_fraction"]
        observations.append(f"父模型归一化后，当前监测行有 {clipped:.1%} 至少一个特征被裁剪。")
        if clipped >= .05:
            options["normalization_clipping"] = {
                "hypothesis": "当前输入频繁触及父模型的裁剪边界，可试验从训练池更新归一化统计量",
                "evidence": f"monitor.row_any_clip_fraction={clipped:.4f}"}
    return observations, options


def _adjustment_is_feasible(item: dict, plan: dict | None) -> bool:
    """过滤已在边界上、无法按建议方向继续变化的参数。"""
    if not plan:
        return True
    field, direction = item["field"], item["direction"]
    value = plan.get(field)
    if direction == "increase" and field == "new_data_fraction" and value == 1:
        return False
    if field == "normalization_blend" and (
            (direction == "increase" and value == 1) or
            (direction == "decrease" and value == 0)):
        return False
    if direction == "increase" and field == "old_new_ratio" and value is None:
        return False  # None 已表示回放完整合法旧池。
    if direction == "decrease" and field in ("new_data_fraction", "learning_rate") and value == 0:
        return False
    return True


def summarize_round(rnd, event: dict, round_evidence: dict | None = None) -> tuple[dict, dict]:
    """让模型从可核对的线索中选择诊断方向；事实陈述始终由程序生成。"""
    observations, options = _diagnostic_facts(event, round_evidence)
    facts = {"round": event["round"], "observations": observations, "hypothesis_options": options,
             "adjustable_fields": ["epochs", "learning_rate", "batch_size", "pool_mode",
                                   "new_data_fraction", "old_new_ratio", "optimizer",
                                   "weight_decay", "regularization", "normalization_blend",
                                   "next_train_fraction"]}
    system_text = (
        "你要从给出的 hypothesis_options 中选择最多三项待验证原因，并提出最多三项下一轮可测试的参数调整。"
        "只返回 JSON：hypothesis_codes 是选中的代码数组；next_adjustments 是对象数组，"
        "每个对象只有 field、direction、basis_code，field 必须在 adjustable_fields 中，"
        "basis_code 必须是选中的线索代码；direction 为 increase/decrease/switch/keep。"
        "不能要求平台改变下一批数据，不要声称未出现在 observations 中的逐类性能已改善。")
    user_text = json.dumps({"diagnostic_request": facts}, ensure_ascii=False, allow_nan=False)
    fallback = {"observations": observations, "likely_causes": [], "next_adjustments": [],
                "uncertainty": "这些是本轮观测；原因仍需用后续候选或新批次检验。"}
    try:
        receipt = rnd.model([{"role": "system", "content": system_text},
                             {"role": "user", "content": user_text}],
                            max_tokens=min(512, rnd.max_output_tokens), temperature=0,
                            enable_thinking=False)
        reply_text = receipt.text.strip()
        if reply_text.startswith("```") and reply_text.endswith("```"):
            reply_text = reply_text[reply_text.find("\n") + 1:-3].strip()
        response = json.loads(reply_text)
        codes = response.get("hypothesis_codes") if isinstance(response, dict) else None
        adjustments = response.get("next_adjustments") if isinstance(response, dict) else None
        if (not isinstance(codes, list) or len(codes) > 3 or
                any(not isinstance(code, str) or code not in options for code in codes) or
                not isinstance(adjustments, list) or len(adjustments) > 3):
            raise ValueError("经验总结字段不完整")
        selected_codes = set(codes)
        checked_adjustments = []
        for item in adjustments:
            if (not isinstance(item, dict) or set(item) != {"field", "direction", "basis_code"} or
                    item["field"] not in facts["adjustable_fields"] or
                    item["direction"] not in ("increase", "decrease", "switch", "keep") or
                    item["basis_code"] not in selected_codes):
                raise ValueError("经验建议必须指向已选择的证据和可控参数")
            if _adjustment_is_feasible(item, event.get("plan")):
                checked_adjustments.append(item)
        summary = {"observations": observations,
                   "likely_causes": [{"code": code, **options[code]} for code in codes],
                   "next_adjustments": checked_adjustments,
                   "uncertainty": fallback["uncertainty"]}
        key = os.environ.get("PYTRIO_API_KEY")
        raw_text = receipt.text.replace(key, "[已隐藏密钥]") if key else receipt.text
        return summary, {"call_id": receipt.call_id, "raw_text": raw_text,
                         "validation": "accepted", "system_prompt": system_text,
                         "user_prompt": user_text}
    except Exception as error:
        return {**fallback, "uncertainty": f"模型诊断未完成：{type(error).__name__}；保留已核对的指标事实。"}, {
                    "validation": "failed", "error_type": type(error).__name__}
