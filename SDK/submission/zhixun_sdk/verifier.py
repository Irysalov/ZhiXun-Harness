"""比较父/候选在开发 gate 上的表现，再核对 SDK 返回的公开测量。"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

from .data_roles import RoundData
from .industrial import predict_rows
from .monitoring import metrics
from .target import Candidate


PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]


@dataclass(frozen=True)
class GateResult:
    """Verifier 的输出：平台候选回执、两级门控结果和最终采纳判断。"""

    submitted_candidate: dict  # SDK 上传后返回的候选产物 ID 和公开测量。
    local_result: dict  # 父/候选在本地开发 gate 的指标与门槛结果。
    platform_result: dict  # 平台公开测量的门槛结果。
    accepted: bool  # 两级门控均通过才为 True。


def local_gate(task_id: str, gate_rows: list[dict], parent_outputs: list[dict],
               candidate_outputs: list[dict], classes: list[str], report: dict,
               wall_seconds: int | None) -> dict:
    """比较父/候选在同一开发 gate 上的表现；gate 不参加训练或模型提示。"""
    parent_metrics = metrics(gate_rows, parent_outputs, task_id, classes)
    candidate_metrics = metrics(gate_rows, candidate_outputs, task_id, classes)
    primary_metric = "macro_f1" if task_id == "A" else "rmse"
    if task_id == "A":
        metric_gain = candidate_metrics[primary_metric] - parent_metrics[primary_metric]
        accepted = metric_gain >= .005
        if min(candidate_metrics["class_support"].values()) < 2:
            accepted = False
        forgotten = [label for label in classes
                     if candidate_metrics["class_f1"][label] < parent_metrics["class_f1"][label] - .05]
        accepted = accepted and not forgotten
    else:
        metric_gain = ((parent_metrics[primary_metric] - candidate_metrics[primary_metric]) /
                       max(parent_metrics[primary_metric], 1e-12))
        accepted = metric_gain >= .001
        forgotten = []
    if wall_seconds is not None and report["training_seconds"] > min(600, wall_seconds):
        accepted = False
    return {"accepted": bool(accepted), "metric": primary_metric,
            "parent": parent_metrics[primary_metric], "candidate": candidate_metrics[primary_metric],
            "gain": metric_gain, "forgotten_classes": forgotten,
            "reason": "开发 gate 通过" if accepted else "开发 gate 未通过"}


def platform_gate(submitted: dict, parent_summary: dict, metric: str) -> dict:
    """平台测量若给出同一指标的父/候选值，也必须满足最低收益。"""
    candidate_metrics = (submitted.get("summary") or {}).get("metrics") or {}
    parent_metrics = (parent_summary or {}).get("metrics") or {}
    candidate_value = candidate_metrics.get(metric)
    parent_value = parent_metrics.get(metric)
    if isinstance(candidate_value, bool) or not isinstance(candidate_value, (int, float)) or not math.isfinite(candidate_value):
        return {"accepted": False, "reason": "平台候选测量缺少有效主指标"}
    if parent_value is None:
        return {"accepted": True, "reason": "平台候选主指标有效；父指标未下发，以本地开发 gate 为准",
                "candidate": candidate_value}
    if isinstance(parent_value, bool) or not isinstance(parent_value, (int, float)) or not math.isfinite(parent_value):
        return {"accepted": False, "reason": "平台父模型测量非法"}
    metric_gain = (candidate_value - parent_value if metric == "macro_f1"
                   else (parent_value - candidate_value) / max(parent_value, 1e-12))
    threshold = .005 if metric == "macro_f1" else .001
    return {"accepted": metric_gain >= threshold,
            "reason": "平台测量达到门槛" if metric_gain >= threshold else "平台测量未达到门槛",
            "parent": parent_value, "candidate": candidate_value, "gain": metric_gain}


def verify_candidate(rnd, candidate: Candidate, round_data: RoundData,
                     parent_checkpoint: Path, task_config: dict, plan: dict,
                     parent_sha: str) -> GateResult:
    """在同一开发 gate 上比较父/候选，再核对平台公开测量。

    输入 ``Target`` 产生的 ``Candidate`` 和 ``RoundData.gate_rows``；
    向 SDK 上传候选，返回 ``GateResult``，其中 ``accepted`` 必须两级门控均通过。
    gate 指标不交给 Improver 或 Strategy。
    """
    parent_outputs = predict_rows(rnd.dataset_key, parent_checkpoint, round_data.gate_rows)
    candidate_outputs = predict_rows(rnd.dataset_key, candidate.checkpoint, round_data.gate_rows)
    local_result = local_gate(rnd.dataset_key, round_data.gate_rows,
                              parent_outputs, candidate_outputs, task_config["classes"],
                              candidate.training_report, rnd.wall_seconds)
    # 向平台传选样统计与训练池摘要，不上传样本 ID 或开发 gate 明细。
    submission_config = {**plan,
                         "pool": {key: value for key, value in candidate.pool_summary.items()
                                  if key != "training_ids"},
                         "parent_sha256": parent_sha, "pool_sha256": candidate.pool_sha256}
    submitted_candidate = rnd.submit_candidate(
        candidate.directory, hypothesis=plan["reason"],
        change_summary="从 SDK 父检查点续训；实际配置和数据摘要见 configuration",
        configuration=submission_config, seed=task_config["seed"],
        checkpoint_paths=["checkpoint.npz"], code_paths=[], predict_argv=PREDICT_ARGV)
    platform_result = platform_gate(submitted_candidate, rnd.frame.get("current_validation"),
                                    local_result["metric"])
    return GateResult(submitted_candidate, local_result, platform_result,
                      local_result["accepted"] and platform_result["accepted"])
