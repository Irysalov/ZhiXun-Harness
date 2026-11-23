"""单轮 Harness 调度：读取父模型与累计数据、诊断、反复试训、决定并继承。"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import time

from .data_roles import DEFAULT_MODE, split_round
from .experience import evaluation_gain, make_event, summarize_round
from .experiment_tracking import record_round
from .improver import request_plan
from .industrial import load_model, predict_rows, profile, verify_parent_code
from .monitoring import (available_monitoring_history, evidence, performance_history_settings,
                         recent_reference_rows, select_performance_history)
from .platform_data import receive_public
from .successor import RoundDecision, ensure_model_receipt, finish_round, settle_round
from .system_state import digest, read_state
from .target import prepare_candidate
from .verifier import verify_candidate


def _workspace(rnd) -> Path:
    """只在 SDK 指定的 /workspace 下创建本轮工作目录。"""
    root = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    if not root.is_dir():
        raise FileNotFoundError(f"工作目录不可用：{root}")
    return Path(tempfile.mkdtemp(prefix=f"zhixun-{rnd.dataset_key}-{rnd.round_index:02d}-", dir=root))


def _state_summary(state: dict, round_data) -> dict:
    """把继承状态缩成可供训练师阅读的数量和血缘，不暴露原始行。"""
    visible_ids = {row["id"] for row in round_data.training_rows}
    return {"last_round": state["last_round"],
            "parent_online_since_round": state.get("parent_start_round", 0),
            "cumulative_visible_train_rows": len(round_data.training_rows),
            "already_trained_visible_rows": len(visible_ids & set(state["historical_ids"])),
            "pending_untrained_rows": len(round_data.pending_training_rows),
            "cumulative_gate_rows": len(round_data.gate_rows),
            "current_new_split": {key: round_data.role_summary.get(key)
                                  for key in ("new_train", "new_gate", "train_fraction")},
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
    plan_traces = []  # 每次方案请求的原始回复，供人工审阅。
    trial_results = []  # 本轮各候选的训练池、评估和失败原因。
    gate_records = []  # 完整门控明细，最终写入继承状态中的审计区。
    finalizing = False  # 开始提交状态后，SDK 异常不能重复提交。
    started = time.monotonic()  # 控制三次尝试合计占用的本轮 CPU 时间。
    parent_sha = rnd.parent.checkpoint_sha256
    try:
        state = read_state(rnd)
        parent_checkpoint = verify_parent_code(rnd, rnd.dataset_key)
        task_config = profile(rnd.dataset_key, rnd.task)
        parent_model = load_model(rnd.dataset_key, str(parent_checkpoint))
        if parent_model.meta["task"] != rnd.task["task"]:
            raise ValueError("父模型任务类型与 SDK 合同不符")
        history = rnd.history()
        split_mode = os.environ.get("ZHIXUN_SPLIT_MODE", DEFAULT_MODE)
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
        if not round_data.monitor_rows:
            performance_reference_rows = []
            history_summary.update(selected_rounds=[], selected_rows=0)
        needed_ids = {row["id"] for rows in (round_data.monitor_rows, round_data.gate_rows,
                      ks_reference_rows, performance_reference_rows) for row in rows}
        feature_cache.retain(needed_ids)
        round_evidence = evidence(rnd.dataset_key, round_data.monitor_rows,
                                  ks_reference_rows, performance_reference_rows,
                                  parent_checkpoint, task_config["classes"], predict_rows,
                                  feature_cache, ks_reference_source)
        round_evidence.update(parent_sha256=parent_sha,
                              data_roles=round_data.role_summary,
                              monitoring_history=history_summary)
        summary = _state_summary(state, round_data)
        previous_trial = None  # 首次方案不含候选反馈，失败后填入真实训练/评估结果。
        selected_artifact_id = rnd.parent.artifact_id
        selected_checkpoint_sha = parent_sha
        selected_training_ids = None
        final_reason = "本轮保留父模型"
        for trial_index in range(1, 4):
            remaining_seconds = rnd.wall_seconds - int(time.monotonic() - started)
            if remaining_seconds < 60:
                final_reason = "本轮剩余时间不足，保留目前已通过门控的选择"
                break
            plan_result = request_plan(rnd, round_evidence, state["events"], task_config,
                                       summary, previous_trial)
            plan_traces.append(plan_result.trace)
            plan = plan_result.plan
            if plan is None:
                final_reason = f"模型方案校验失败：{plan_result.call_reference}"
                break
            if plan["action"] == "NoTrain":
                final_reason = f"模型决定停止尝试：{plan['reason']}"
                break
            try:
                candidate = prepare_candidate(rnd, round_data, state, plan,
                                              parent_checkpoint, work_dir, parent_sha,
                                              trial_index, remaining_seconds)
                gate = verify_candidate(rnd, candidate, round_data,
                                        parent_checkpoint, task_config, plan, parent_sha,
                                        public_data.validation_rows, feature_cache)
                candidate_id = gate.submitted_candidate["artifact_id"]
                trial = {"attempt": trial_index, "plan": plan, "candidate_artifact_id": candidate_id,
                         "pool": {key: value for key, value in candidate.pool_summary.items()
                                  if key != "training_ids"},
                         "evaluation": gate.local_result,
                         "evaluation_gain": evaluation_gain(rnd.dataset_key, candidate.training_report),
                         "group_check": gate.group_result,
                         "accepted": gate.accepted}
                trial_results.append(trial)
                gate_records.append({**trial, "platform_measurement": gate.platform_result,
                                     "training_report_sha256": digest(candidate.training_report)})
                if gate.accepted:
                    selected_artifact_id = candidate_id
                    selected_checkpoint_sha = candidate.training_report["checkpoint_sha256"]
                    selected_training_ids = candidate.pool_summary["training_ids"]
                    final_reason = f"第 {trial_index} 次候选通过 gate，采纳 {candidate_id}"
                    break
                final_reason = f"第 {trial_index} 次候选未通过 gate，保留父模型"
                previous_trial = {"attempt": trial_index, "status": "rejected",
                                  "plan": plan, "pool": trial["pool"],
                                  "evaluation": gate.local_result,
                                  "group_check": gate.group_result}
            except Exception as error:
                failure = {"attempt": trial_index, "plan": plan,
                           "status": "training_or_evaluation_failed",
                           "error_type": type(error).__name__, "error": str(error)[:350]}
                trial_results.append(failure)
                previous_trial = failure
                final_reason = f"第 {trial_index} 次候选执行失败，保留父模型"
        decision_name = "CandidateAccepted" if selected_training_ids is not None else "Keep"
        last_gain = next((trial["evaluation_gain"] for trial in reversed(trial_results)
                          if "evaluation_gain" in trial), None)
        event = make_event(rnd, parent_sha, round_evidence, plan, decision_name,
                           final_reason, last_gain, trial_results)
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
                print(f"第 {rnd.round_index} 轮 SwanLab 离线记录失败："
                      f"{type(tracking_error).__name__}", file=sys.stderr)
            finish_round(rnd, rnd.parent.artifact_id, plan, reason, history)
