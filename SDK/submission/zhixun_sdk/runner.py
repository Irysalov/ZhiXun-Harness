"""单轮 Harness 调度：读取父模型与累计数据、诊断、反复试训、决定并继承。"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

from .analysis_tools import _regression_analysis
from .data_roles import default_mode, bearing_id_visibility, split_round
from .experience import evaluation_gain, make_event, summarize_round
from .experiment_tracking import record_round
from .improver import request_plan, request_training_decision
from .industrial import load_model, predict_rows, profile, verify_parent_code
from .monitoring import (available_monitoring_history, evidence, performance_history_settings,
                         metrics, recent_reference_rows, select_performance_history,
                         training_permission)
from .platform_data import receive_public
from .strategy import (PLAN_VERSION, c_train_policy, round_time_budget,
                       staged_decision_enabled, validate_release_configuration)
from .successor import RoundDecision, ensure_model_receipt, finish_round, settle_round
from .system_state import digest, read_state
from .target import build_training_pool, candidate_fingerprint, prepare_candidate
from .verifier import (MIN_B_RECENT_GATE_ROWS, b_recent_gate_enabled,
                       recent_b_gate_rows, review_gate, verify_candidate)


def _workspace(rnd) -> Path:
    """只在 SDK 指定的 /workspace 下创建本轮工作目录。"""
    root = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    if not root.is_dir():
        raise FileNotFoundError(f"工作目录不可用：{root}")
    return Path(tempfile.mkdtemp(prefix=f"zhixun-{rnd.dataset_key}-{rnd.round_index:02d}-", dir=root))


def _state_summary(state: dict, round_data) -> dict:
    """把继承状态缩成可供训练师阅读的数量和血缘，不暴露原始行。"""
    visible_ids = {row["id"] for row in round_data.training_rows}
    last_arrival_round = max(state["first_seen"].values(), default=0)  # 最近一次真正有新行到达的轮次。
    current_round = state["last_round"] + 1  # 当前尚未结算，状态停留在上一轮。
    return {"last_round": state["last_round"],
            "parent_online_since_round": state.get("parent_start_round", 0),
            "last_new_arrival_round": last_arrival_round,
            "rounds_since_new_arrival": current_round - last_arrival_round,
            "cumulative_visible_train_rows": len(round_data.training_rows),
            "already_trained_visible_rows": len(visible_ids & set(state["historical_ids"])),
            "pending_untrained_rows": len(round_data.pending_training_rows),
            "cumulative_gate_rows": len(round_data.gate_rows),
            "current_new_split": {key: round_data.role_summary.get(key)
                                  for key in ("mode", "structure_status", "new_train",
                                              "new_gate", "new_unused", "train_fraction")},
            "parent_is_pretrained": True,
            "baseline_old_rows_available": False,
            "note": "平台只下发新的累计数据；基线旧 train/validation 不在本轮训练池中"}


def _finish(rnd, state: dict, work_dir: Path, history: list[dict],
            round_evidence: dict | None, event: dict, selected_artifact_id: str,
            selected_checkpoint_sha: str, training_ids: list[str] | None,
            gate_record: dict | None, plan: dict | None,
            plan_traces: list[dict]) -> None:
    """请模型总结成败，再将事实、诊断和最终选择一次性交给 SDK。"""
    analysis, analysis_trace = summarize_round(rnd, event, round_evidence)
    event["analysis"] = analysis  # 只把短诊断回流下一轮；原始回复留审计状态。
    trace = {"plan_requests": plan_traces, "diagnosis": analysis_trace}
    decision = RoundDecision(event, selected_artifact_id, selected_checkpoint_sha,
                             training_ids, gate_record, plan, event["reason"], trace)
    settle_round(rnd, state, work_dir, decision, history, round_evidence)


def run_round(rnd) -> None:
    """处理 SDK 的一帧 start，直到提交本轮模型或保留父模型的决定。"""
    work_dir = _workspace(rnd)
    state = None  # 本轮读取的继承状态；早期失败时仍可能为 None。
    history = []  # SDK 返回的真实历史记录；完成帧只能引用已读取的 ID。
    round_evidence = None  # 父模型在当前监测行上的更新前证据。
    plan = None  # 当前模型提出且通过格式校验的方案。
    training_decision = None  # 可选 Gate_1 的结构化训练判断。
    plan_traces = []  # 每次方案请求的原始回复，供人工审阅。
    trial_results = []  # 本轮各候选的训练池、评估和失败原因。
    gate_records = []  # 完整门控明细，最终写入继承状态中的审计区。
    finalizing = False  # 开始提交状态后，SDK 异常不能重复提交。
    started = time.monotonic()  # 控制本轮候选尝试合计占用的 CPU 时间。
    budget_seconds = round_time_budget(rnd)["wall_seconds"]  # 缺失平台时限时使用 Harness 内部预算。
    parent_sha = rnd.parent.checkpoint_sha256
    try:
        state = read_state(rnd)
        parent_checkpoint = verify_parent_code(rnd, rnd.dataset_key)
        task_config = profile(rnd.dataset_key, rnd.task)
        parent_model = load_model(rnd.dataset_key, str(parent_checkpoint))
        if parent_model.meta["task"] != rnd.task["task"]:
            raise ValueError("父模型任务类型与 SDK 合同不符")
        task_config["parent_model_type"] = parent_model.meta.get("model_type", "baseline-mlp")
        validate_release_configuration(rnd.dataset_key)
        # 仅显式启用的 C 保守实验限制候选次数，并在评估后保留父模型。
        c_baseline_hold = rnd.dataset_key == "C" and c_train_policy() == "baseline-only"
        max_trials = int(os.environ.get("ZHIXUN_C_MAX_TRIALS", "1" if c_baseline_hold else "3")) if rnd.dataset_key == "C" else 3
        if not 1 <= max_trials <= 3:
            raise ValueError("ZHIXUN_C_MAX_TRIALS 必须是 1..3")
        minimum_gate_devices = int(os.environ.get("ZHIXUN_C_MIN_GATE_DEVICES", "1")) if rnd.dataset_key == "C" else 1
        if not 1 <= minimum_gate_devices <= 4:
            raise ValueError("ZHIXUN_C_MIN_GATE_DEVICES 必须是 1..4")
        history = rnd.history()
        split_mode = os.environ.get("ZHIXUN_SPLIT_MODE", default_mode(rnd.dataset_key))
        public_data = receive_public(rnd, state, task_config, parent_model,
                                     include_validation=split_mode == "fixed-validation")
        round_data = split_round(rnd.dataset_key, rnd.round_index,
                                 state, public_data, task_config["classes"])
        feature_cache = public_data.feature_cache  # 本轮临时特征缓存，不进入持久状态。
        ks_reference_rows, ks_reference_source = recent_reference_rows(
            round_data.training_rows, state["first_seen"], rnd.round_index)
        available_history_rows = available_monitoring_history(
            round_data.training_rows, state["first_seen"], rnd.round_index,
            state.get("parent_start_round", 0))
        history_mode, max_history_batches = performance_history_settings()
        performance_reference_rows, history_summary = select_performance_history(
            available_history_rows, state["first_seen"], history_mode, max_history_batches)
        if rnd.dataset_key == "C" and split_mode == "device-isolated":
            performance_reference_rows = []  # 不把不同发动机的误差差值解释为同机性能下降。
            history_summary.update(selected_rounds=[], selected_rows=0,
                                   reason="cross_device_not_comparable")
        if not round_data.monitor_rows:
            performance_reference_rows = []
            history_summary.update(selected_rounds=[], selected_rows=0)
        # 新增很少时另看累计待训池；它仍是训练角色数据，不读取 gate 或旧 validation。
        pending_evidence_rows = (round_data.pending_training_rows
                                 if len(round_data.monitor_rows) < 20 else [])
        needed_ids = {row["id"] for rows in (round_data.monitor_rows, round_data.gate_rows,
                      ks_reference_rows, performance_reference_rows, pending_evidence_rows) for row in rows}
        feature_cache.retain(needed_ids)
        round_evidence = evidence(rnd.dataset_key, round_data.monitor_rows,
                                  ks_reference_rows, performance_reference_rows,
                                  parent_checkpoint, task_config["classes"], predict_rows,
                                  feature_cache, ks_reference_source)
        round_evidence.update(parent_sha256=parent_sha,
                              data_roles=round_data.role_summary,
                              monitoring_history=history_summary)
        if pending_evidence_rows:
            pending_outputs = predict_rows(rnd.dataset_key, parent_checkpoint,
                                           pending_evidence_rows, feature_cache)
            pending_metrics = metrics(pending_evidence_rows, pending_outputs,
                                      rnd.dataset_key, task_config["classes"])
            round_evidence["pending_untrained_evidence"] = {
                "scope": "当前父模型尚未训练的累计监测/训练角色行；不是本轮新增行",
                "rows": len(pending_evidence_rows),
                "first_seen_rounds": sorted({state["first_seen"][row["id"]]
                                              for row in pending_evidence_rows}),
                "parent_metric": {key: pending_metrics[key] for key in
                                  (("macro_f1", "accuracy") if rnd.dataset_key == "A" else
                                   ("rmse", "mae"))}}
            if rnd.dataset_key == "C":
                round_evidence["pending_untrained_evidence"]["life_range_errors"] = (
                    _regression_analysis("C", pending_evidence_rows, pending_outputs)["life_range_errors"])
        if rnd.dataset_key == "B":
            recent_gate_enabled = b_recent_gate_enabled()  # 可选对照只改变 B 的近期门控。
            round_evidence["device_id_visibility"] = bearing_id_visibility(
                public_data.training_rows, public_data.newly_arrived_rows)
            # 首批大批量到达后，近期 gate 单列计数，避免累计 gate 掩盖小批的验证覆盖率。
            recent_gate_count = len(recent_b_gate_rows(round_data.gate_rows, state["first_seen"]))
            round_evidence["b_arrival_evidence"] = {
                "new_public_rows": len(public_data.newly_arrived_rows),
                "new_monitor_rows": len(round_data.monitor_rows),
                "new_gate_rows": round_data.role_summary["new_gate"],
                "pending_train_rows": len(round_data.pending_training_rows),
                "cumulative_gate_rows": len(round_data.gate_rows),
                "recent_gate_rows": recent_gate_count,
                "minimum_recent_gate_rows": MIN_B_RECENT_GATE_ROWS,
                "recent_gate_policy": "balanced" if recent_gate_enabled else "off",
                "can_check_recent_gate": recent_gate_count >= MIN_B_RECENT_GATE_ROWS}
        trigger_policy = os.environ.get("ZHIXUN_TRAIN_TRIGGER_POLICY", "model")  # 可选的程序训练门槛。
        train_permission = training_permission(round_evidence, trigger_policy)
        summary = _state_summary(state, round_data)
        summary["parent_model_type"] = task_config["parent_model_type"]
        attempted_candidates = {}  # 指纹对应最早完成训练的轮次与尝试序号。
        for past_event in state["events"]:
            for past_trial in past_event.get("trial_results", []):
                fingerprint = past_trial.get("candidate_fingerprint")
                if fingerprint and past_trial.get("status") != "duplicate_candidate":
                    attempted_candidates.setdefault(
                        fingerprint, {"round": past_event["round"],
                                      "attempt": past_trial["attempt"]})
        # 只有实际完成训练的候选进入跨轮索引；失败的训练仍可重试。
        previous_trial = None  # 首次方案不含候选反馈，失败后填入真实训练/评估结果。
        selected_artifact_id = rnd.parent.artifact_id
        selected_checkpoint_sha = parent_sha
        selected_training_ids = None
        final_reason = "本轮保留父模型"
        gate_devices = round_data.role_summary.get("gate_device_count")
        eligible_for_trial = bool(round_data.pending_training_rows and round_data.gate_rows and
                                  (rnd.dataset_key != "B" or not recent_gate_enabled or
                                   split_mode == "fixed-validation" or
                                   recent_gate_count >= MIN_B_RECENT_GATE_ROWS) and
                                  (split_mode != "device-isolated" or rnd.dataset_key != "C" or
                                   (gate_devices or 0) >= minimum_gate_devices))
        if eligible_for_trial and staged_decision_enabled(rnd.dataset_key):
            first_stage = request_training_decision(rnd, round_evidence, state["events"],
                                                    task_config, summary)
            plan_traces.append(first_stage.trace)
            training_decision = first_stage.decision
            if training_decision is not None and not training_decision["need_train"]:
                plan = {"version": PLAN_VERSION, "action": "NoTrain",
                        "reason": training_decision["reason"]}
                final_reason = f"Gate_1 决定本轮不训练：{training_decision['reason']}"
                max_trials = 0
        if not eligible_for_trial:
            final_reason = ("B 近期新增 gate 行不足；保留父模型并等待足够的独立验证行" if
                            rnd.dataset_key == "B" and recent_gate_enabled and
                            split_mode != "fixed-validation" and
                            round_data.pending_training_rows and
                            round_data.gate_rows and recent_gate_count < MIN_B_RECENT_GATE_ROWS else
                            "本轮待训行或独立 gate 设备数不足；暂缓候选训练，下轮重新核对累计可用数据")
            max_trials = 0
        for trial_index in range(1, max_trials + 1):
            remaining_seconds = budget_seconds - int(time.monotonic() - started)
            if remaining_seconds < 60:
                final_reason = "本轮剩余时间不足，保留目前已通过门控的选择"
                break
            plan_result = request_plan(rnd, round_evidence, state["events"], task_config,
                                       summary, previous_trial, training_decision)
            plan_traces.append(plan_result.trace)
            plan = plan_result.plan
            if plan is None:
                final_reason = f"模型方案校验失败：{plan_result.call_reference}"
                break
            if plan["action"] == "NoTrain":
                final_reason = f"模型决定停止尝试：{plan['reason']}"
                break
            if not train_permission["allowed"]:
                plan_result.trace["training_permission"] = train_permission
                final_reason = ("程序训练门槛未通过：本轮监测性能未达到明确退化；"
                                "保留父模型并累积可训练数据")
                break
            trained_fingerprint = None  # 训练成功后才写入历史，避免把一次训练异常误判为重复候选。
            try:
                pool_rows, pool_summary = build_training_pool(
                    round_data.training_rows, round_data.pending_training_rows, state, plan,
                    rnd.round_index, parent_sha, task_id=rnd.dataset_key)
                fingerprint = candidate_fingerprint(rnd.dataset_key, parent_sha, pool_rows, plan)
                repeated_attempt = attempted_candidates.get(fingerprint)
                if repeated_attempt is not None:
                    duplicate = {"attempt": trial_index, "plan": plan,
                                 "status": "duplicate_candidate", "duplicate_of": repeated_attempt,
                                 "candidate_fingerprint": fingerprint,
                                 "pool": {key: value for key, value in pool_summary.items()
                                          if key != "training_ids"},
                                 "reason": "父检查点、实际训练池和有效训练参数均与已完成候选相同"}
                    trial_results.append(duplicate)
                    plan_result.trace["candidate_duplicate"] = repeated_attempt
                    previous_trial = duplicate
                    final_reason = f"第 {trial_index} 次方案重复已完成候选，跳过训练"
                    continue
                candidate = prepare_candidate(rnd, round_data, state, plan,
                                              parent_checkpoint, work_dir, parent_sha,
                                              trial_index, remaining_seconds,
                                              prepared_pool=(pool_rows, pool_summary))
                trained_fingerprint = fingerprint
                attempted_candidates[fingerprint] = {"round": rnd.round_index,
                                                     "attempt": trial_index}
                gate = verify_candidate(rnd, candidate, round_data,
                                        parent_checkpoint, task_config, plan, parent_sha,
                                        public_data.validation_rows, feature_cache,
                                        state["first_seen"])
                candidate_id = gate.submitted_candidate["artifact_id"]
                # C 保守模式仍评估并记录 gate，但候选不进入下一轮父模型。
                review = ({"action": "keep", "basis": "c_baseline_hold",
                           "reason": "C 保守策略保留父模型", "status": "fixed"}
                          if c_baseline_hold else review_gate(rnd, gate, max_trials - trial_index))
                accepted = review["action"] == "accept"
                review_summary = {key: value for key, value in review.items() if key != "trace"}
                trial = {"attempt": trial_index, "plan": plan, "candidate_artifact_id": candidate_id,
                         "candidate_fingerprint": fingerprint,
                         "pool": {key: value for key, value in candidate.pool_summary.items()
                                  if key != "training_ids"},
                         "evaluation": gate.local_result,
                         "evaluation_gain": evaluation_gain(rnd.dataset_key, candidate.training_report),
                         "group_check": gate.group_result,
                         "recent_gate_check": gate.recent_result,
                         "verifier_review": review_summary,
                         "accepted": accepted,
                         "acceptance_rule": ("c_baseline_hold" if c_baseline_hold else
                                             "model_gate_review" if review["status"] == "model" else
                                             "standard_gate")}
                trial_results.append(trial)
                gate_records.append({**trial, "platform_measurement": gate.platform_result,
                                     "review_trace": review.get("trace"),
                                     "training_report_sha256": digest(candidate.training_report)})
                if accepted:
                    selected_artifact_id = candidate_id
                    selected_checkpoint_sha = candidate.training_report["checkpoint_sha256"]
                    selected_training_ids = candidate.pool_summary["training_ids"]
                    final_reason = f"第 {trial_index} 次候选通过 gate，采纳 {candidate_id}"
                    break
                final_reason = f"第 {trial_index} 次审查后保留父模型：{review['reason']}"
                previous_trial = {"attempt": trial_index, "status": "rejected",
                                  "plan": plan, "pool": trial["pool"],
                                  "evaluation": gate.local_result,
                                  "group_check": gate.group_result,
                                  "recent_gate_check": gate.recent_result,
                                  "verifier_review": review_summary}
                if review["action"] == "keep":
                    break
            except Exception as error:
                failure = {"attempt": trial_index, "plan": plan,
                           "status": "training_or_evaluation_failed",
                           "error_type": type(error).__name__, "error": str(error)[:350]}
                if trained_fingerprint is not None:
                    failure["candidate_fingerprint"] = trained_fingerprint
                trial_results.append(failure)
                previous_trial = failure
                final_reason = f"第 {trial_index} 次候选执行失败，保留父模型"
        decision_name = "CandidateAccepted" if selected_training_ids is not None else "Keep"
        last_gain = next((trial["evaluation_gain"] for trial in reversed(trial_results)
                          if "evaluation_gain" in trial), None)
        event = make_event(rnd, parent_sha, round_evidence, plan, decision_name,
                           final_reason, last_gain, trial_results)
        if training_decision is not None:
            event["training_decision"] = training_decision
        event["training_permission"] = train_permission  # 留下本轮实际采用的触发策略与判断。
        finalizing = True
        _finish(rnd, state, work_dir, history, round_evidence, event,
                selected_artifact_id, selected_checkpoint_sha, selected_training_ids,
                {"round": rnd.round_index, "trials": gate_records,
                 "selected_artifact_id": selected_artifact_id} if gate_records else None,
                plan, plan_traces)
    except Exception as error:
        if finalizing:
            raise
        ensure_model_receipt(rnd)
        reason = f"本轮执行失败，保留父模型：{type(error).__name__}: {str(error)[:350]}"
        event = make_event(rnd, parent_sha, round_evidence, plan, "FallbackKeep",
                           reason, trial_results=trial_results)
        if state is not None:
            finalizing = True
            _finish(rnd, state, work_dir, history, round_evidence, event,
                    rnd.parent.artifact_id, parent_sha, None, None, plan, plan_traces)
        else:
            decision = RoundDecision(event, rnd.parent.artifact_id, parent_sha,
                                     None, None, plan, reason, {"plan_requests": plan_traces})
            try:
                record_round(rnd, work_dir, decision, round_evidence)
            except Exception as tracking_error:
                print(f"第 {rnd.round_index} 轮 SwanLab 记录失败："
                      f"{type(tracking_error).__name__}", file=sys.stderr)
            finish_round(rnd, rnd.parent.artifact_id, plan, reason, history)
