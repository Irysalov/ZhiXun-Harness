"""AI system 的单轮调度器：按数据、证据、方案、训练、验证、继承的顺序运行。"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile

from .experience import make_event, selection_gain
from .experiment_tracking import record_round
from .improver import request_plan
from .industrial import load_model, predict_rows, profile, verify_parent_code
from .data_roles import DEFAULT_MODE, split_round
from .monitoring import (available_monitoring_history, evidence, performance_history_settings,
                         recent_reference_rows, select_performance_history)
from .platform_data import receive_public
from .successor import RoundDecision, ensure_model_receipt, finish_round, settle_round
from .system_state import digest, read_state
from .target import prepare_candidate
from .verifier import verify_candidate


def _workspace(rnd) -> Path:
    """在 SDK 指定可写区建立本轮独立目录，不覆盖前一次尝试。"""
    root = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    if not root.is_dir():
        raise FileNotFoundError(f"工作目录不可用：{root}")
    return Path(tempfile.mkdtemp(prefix=f"zhixun-{rnd.dataset_key}-{rnd.round_index:02d}-", dir=root))


def run_round(rnd) -> None:
    """处理一个 SDK start 帧，直到平台确认本轮选择。

    输入 ``rnd`` 是官方 SDK 的本轮对象，负责数据、父模型和模型网关访问。
    函数依次调用状态、经验、策略、改进、训练、验证和继承模块；最终通过
    ``rnd.finish()`` 向平台提交结果，不返回训练产物。
    """
    work_dir = _workspace(rnd)
    state = None  # 成功读到的继承状态；早期异常时可能仍为 None。
    history = []  # SDK 返回的真实历史条目，finish 只引用已取得的 ID。
    round_evidence = None  # 父模型在更新前得到的非 gate 监测证据。
    plan = None  # Improver 校验后的 Train/NoTrain 方案。
    plan_trace = None  # 原始回复与校验结果，只随审计状态继承。
    finalizing = False  # 状态保存或 finish 已开始后，异常必须交给 SDK 处理。
    parent_sha = rnd.parent.checkpoint_sha256  # 本轮父检查点的身份，候选拒绝时必须原样继承。
    try:
        # 状态与父检查点来自 SDK 挂载；task_config 决定 A/B/C 的标签、指标和训练默认值。
        state = read_state(rnd)
        parent_checkpoint = verify_parent_code(rnd, rnd.dataset_key)
        task_config = profile(rnd.dataset_key, rnd.task)
        parent_model = load_model(rnd.dataset_key, str(parent_checkpoint))
        if parent_model.meta["task"] != rnd.task["task"]:
            raise ValueError("父模型任务类型与 SDK 合同不符")
        history = rnd.history()
        # public_data 保留累计投影；round_data 再锁定行的训练、监测和留出角色。
        split_mode = os.environ.get("ZHIXUN_SPLIT_MODE", DEFAULT_MODE)  # 仅显式旧验证分支读取平台 validation。
        public_data = receive_public(rnd, state, task_config, parent_model,
                                     include_validation=split_mode == "fixed-validation")
        round_data = split_round(rnd.dataset_key, rnd.round_index,
                                 state, public_data, task_config["classes"])
        feature_cache = public_data.feature_cache  # 本轮审核得到的特征缓存，不写入继承状态。
        # K-S 对比近期两个已到达批次，不随父模型是否晋升改变参考样本的来源。
        ks_reference_rows, ks_reference_source = recent_reference_rows(
            round_data.training_rows, state["first_seen"], rnd.round_index)
        # 可用历史包含父模型上线后的全部既往监测行；本轮实际参照按模式选取。
        available_history_rows = available_monitoring_history(
            round_data.training_rows, state["first_seen"], rnd.round_index,
            state.get("parent_start_round", 0))
        history_mode, max_history_batches = performance_history_settings()
        performance_reference_rows, history_summary = select_performance_history(
            available_history_rows, state["first_seen"], history_mode, max_history_batches)
        if not round_data.monitor_rows:
            performance_reference_rows = []  # 本轮没有监测新行时不重算既往父模型预测。
            history_summary["selected_rounds"] = []
            history_summary["selected_rows"] = 0
        # 审核过但本轮不会参与预测或 K-S 参考的旧行不再占用缓存。
        needed_feature_ids = {row["id"] for rows in (round_data.monitor_rows,
                              round_data.selection_rows, round_data.gate_rows,
                              ks_reference_rows, performance_reference_rows) for row in rows}
        feature_cache.retain(needed_feature_ids)
        round_evidence = evidence(rnd.dataset_key, round_data.monitor_rows,
                                  ks_reference_rows, performance_reference_rows,
                                  parent_checkpoint, task_config["classes"], predict_rows,
                                  feature_cache, ks_reference_source)
        round_evidence["parent_sha256"] = parent_sha
        round_evidence["data_roles"] = round_data.role_summary
        round_evidence["monitoring_history"] = history_summary
        # plan_result 同时包含合法方案和平台模型调用回执；非法方案也要完成保留决定。
        plan_result = request_plan(rnd, round_evidence, state["events"], task_config)
        plan = plan_result.plan
        plan_trace = plan_result.trace
        if plan is None:
            reason = f"模型方案格式或边界不合法：{plan_result.call_reference}"
            event = make_event(rnd, parent_sha, round_evidence, None, "Keep", reason)
            finalizing = True
            decision = RoundDecision(event, rnd.parent.artifact_id, parent_sha,
                                     None, None, None, reason, plan_trace)
            settle_round(rnd, state, work_dir, decision, history, round_evidence)
            return
        if plan["action"] == "NoTrain":
            reason = f"本轮不训练：{plan['reason']}"
            event = make_event(rnd, parent_sha, round_evidence, plan, "Keep", reason)
            finalizing = True
            decision = RoundDecision(event, rnd.parent.artifact_id, parent_sha,
                                     None, None, plan, reason, plan_trace)
            settle_round(rnd, state, work_dir, decision, history, round_evidence)
            return

        # Target 产出检查点和训练报告；Verifier 产出两级门控及平台候选 ID。
        candidate = prepare_candidate(rnd, round_data, state, plan,
                                      parent_checkpoint, work_dir, parent_sha)
        gate_result = verify_candidate(rnd, candidate, round_data,
                                       parent_checkpoint, task_config, plan, parent_sha,
                                       public_data.validation_rows, feature_cache)
        selected_artifact_id = (gate_result.submitted_candidate["artifact_id"]
                                if gate_result.accepted else rnd.parent.artifact_id)
        selected_checkpoint_sha = (candidate.training_report["checkpoint_sha256"]
                                   if gate_result.accepted else parent_sha)
        reason = (("采纳候选：" if gate_result.accepted else "保留父模型：") +
                  gate_result.local_result["reason"] + "；" + gate_result.platform_result["reason"] +
                  "；" + gate_result.group_result["reason"])
        # 下一轮经验只描述训练与 selection；门控结果留在 gate_record 和平台完成理由。
        event = make_event(rnd, parent_sha, round_evidence, plan,
                           "TrialCompleted", "候选完成续训与 selection 评估",
                           selection_gain(rnd.dataset_key, candidate.training_report))
        gate_record = {"round": rnd.round_index,
                       "candidate_artifact_id": gate_result.submitted_candidate["artifact_id"],
                       "selected_artifact_id": selected_artifact_id,
                       "local_gate": gate_result.local_result,
                       "platform_gate": gate_result.platform_result,
                       "group_gate": gate_result.group_result,
                       "pool": {key: value for key, value in candidate.pool_summary.items()
                                if key != "training_ids"},
                       "training_report_sha256": digest(candidate.training_report)}
        decision = RoundDecision(event, selected_artifact_id, selected_checkpoint_sha,
                                 candidate.pool_summary["training_ids"] if gate_result.accepted else None,
                                 gate_record, plan, reason, plan_trace)
        finalizing = True
        settle_round(rnd, state, work_dir, decision, history, round_evidence)
    except Exception as error:
        if finalizing:
            raise
        ensure_model_receipt(rnd)
        reason = f"本轮执行失败，保留父模型：{type(error).__name__}: {str(error)[:350]}"
        if state is not None:
            event = make_event(rnd, parent_sha, round_evidence, plan, "FallbackKeep", reason)
            decision = RoundDecision(event, rnd.parent.artifact_id, parent_sha,
                                     None, None, plan, reason, plan_trace)
            settle_round(rnd, state, work_dir, decision, history, round_evidence)
        else:
            event = make_event(rnd, parent_sha, round_evidence, plan, "FallbackKeep", reason)
            decision = RoundDecision(event, rnd.parent.artifact_id, parent_sha,
                                     None, None, plan, reason, plan_trace)
            try:
                record_round(rnd, work_dir, decision, round_evidence)
            except Exception as tracking_error:
                print(f"第 {rnd.round_index} 轮 SwanLab 离线记录失败："
                      f"{type(tracking_error).__name__}", file=sys.stderr)
            finish_round(rnd, rnd.parent.artifact_id, plan, reason, history)
