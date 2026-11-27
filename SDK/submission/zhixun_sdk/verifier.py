"""比较父/候选在已公开留出 gate 上的表现，并记录 SDK 返回的公开测量。"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

from .data_roles import RoundData
from .industrial import FeatureCache, predict_rows
from .monitoring import metrics
from .target import Candidate


PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]
MIN_CLASS_GAIN = .005
MAX_CLASS_F1_DROP = .05
MIN_REGRESSION_GAIN = .01
MAX_GROUP_REGRESSION_DROP = .10
_BEARING_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s")
_ENGINE_ID = re.compile(r"^(fd\d+)_train_u\d+_c")


@dataclass(frozen=True)
class GateResult:
    """Verifier 的输出：候选回执、开发 gate、跨组检查和最终采纳判断。"""

    submitted_candidate: dict  # SDK 上传后返回的候选产物 ID 和公开测量。
    local_result: dict  # 父/候选在本地开发 gate 的指标与门槛结果。
    platform_result: dict  # 平台公开测量的记录；仅显式旧验证分支用于门控。
    group_result: dict  # 可识别轴承或工况上的等权收益检查。
    accepted: bool  # 默认由新数据 gate 与其可识别分组决定。


def local_gate(task_id: str, gate_rows: list[dict], parent_outputs: list[dict],
               candidate_outputs: list[dict], classes: list[str], report: dict,
               wall_seconds: int | None) -> dict:
    """比较父/候选在同一留出集上的主指标和辅助指标，输出失败原因供下一候选修正。"""
    parent_metrics = metrics(gate_rows, parent_outputs, task_id, classes)
    candidate_metrics = metrics(gate_rows, candidate_outputs, task_id, classes)
    primary_metric = "macro_f1" if task_id == "A" else "rmse"
    if task_id == "A":
        metric_gain = candidate_metrics[primary_metric] - parent_metrics[primary_metric]
        accepted = metric_gain >= MIN_CLASS_GAIN
        forgotten = [label for label in classes
                     if candidate_metrics["class_support"].get(label, 0) >= 5 and
                     candidate_metrics["class_f1"][label] < parent_metrics["class_f1"][label] - MAX_CLASS_F1_DROP]
        accuracy_gain = candidate_metrics["accuracy"] - parent_metrics["accuracy"]  # A 的辅助指标。
        accepted = accepted and not forgotten and accuracy_gain >= -.02
    else:
        metric_gain = ((parent_metrics[primary_metric] - candidate_metrics[primary_metric]) /
                       max(parent_metrics[primary_metric], 1e-12))
        accepted = metric_gain >= MIN_REGRESSION_GAIN
        forgotten = []
        accuracy_gain = None
    if wall_seconds is not None and report["training_seconds"] > min(600, wall_seconds):
        accepted = False
    return {"accepted": bool(accepted), "metric": primary_metric,
            "parent": parent_metrics[primary_metric], "candidate": candidate_metrics[primary_metric],
            "gain": metric_gain, "required_gain": MIN_CLASS_GAIN if task_id == "A" else MIN_REGRESSION_GAIN,
            "parent_metrics": parent_metrics, "candidate_metrics": candidate_metrics,
            "accuracy_gain": accuracy_gain, "forgotten_classes": forgotten,
            "reason": "开发 gate 通过" if accepted else "开发 gate 未通过"}


def group_guard(task_id: str, evaluation_rows: list[dict], parent_outputs: list[dict],
                candidate_outputs: list[dict]) -> dict:
    """在指定评估行中按设备或工况等权计算收益，避免大组掩盖小组。"""
    pattern = _BEARING_ID if task_id == "B" else _ENGINE_ID
    group_positions: dict[str, list[int]] = {}  # 组名到行位置；只用于本轮门控审计。
    for position, row in enumerate(evaluation_rows):
        match = pattern.match(row["id"])
        if match:
            group_positions.setdefault(match.group(1), []).append(position)
    eligible_groups = {name: positions for name, positions in group_positions.items()
                       if len(positions) >= 20}
    if len(eligible_groups) < 2:
        return {"accepted": True, "status": "unavailable", "groups": {},
                "reason": "评估数据缺少足够的可识别设备或工况组"}
    group_scores = {}  # 每组独立计算父/候选 RMSE，防止大组掩盖小组退化。
    for name, positions in eligible_groups.items():
        group_rows = [evaluation_rows[position] for position in positions]
        parent = metrics(group_rows, [parent_outputs[position] for position in positions], task_id, [])["rmse"]
        candidate = metrics(group_rows, [candidate_outputs[position] for position in positions], task_id, [])["rmse"]
        group_scores[name] = {"rows": len(positions), "parent": parent, "candidate": candidate,
                              "gain": (parent - candidate) / max(parent, 1e-12)}
    group_macro_gain = sum(score["gain"] for score in group_scores.values()) / len(group_scores)
    worst_group_gain = min(score["gain"] for score in group_scores.values())
    accepted = (group_macro_gain >= MIN_REGRESSION_GAIN and
                worst_group_gain >= -MAX_GROUP_REGRESSION_DROP)
    return {"accepted": accepted, "status": "tested", "groups": group_scores,
            "group_macro_gain": group_macro_gain, "worst_group_gain": worst_group_gain,
            "required_gain": MIN_REGRESSION_GAIN, "max_group_drop": MAX_GROUP_REGRESSION_DROP,
            "reason": ("评估数据各组收益与退化限制达标" if accepted else
                       "评估数据各组收益或退化限制未达标")}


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
    threshold = MIN_CLASS_GAIN if metric == "macro_f1" else MIN_REGRESSION_GAIN
    return {"accepted": metric_gain >= threshold,
            "reason": "平台测量达到门槛" if metric_gain >= threshold else "平台测量未达到门槛",
            "parent": parent_value, "candidate": candidate_value, "gain": metric_gain,
            "required_gain": threshold}


def verify_candidate(rnd, candidate: Candidate, round_data: RoundData,
                     parent_checkpoint: Path, task_config: dict, plan: dict,
                     parent_sha: str, validation_rows: list[dict],
                     feature_cache: FeatureCache | None = None) -> GateResult:
    """默认只用新数据 gate 决定是否晋升；显式旧验证分支沿用原门控。

    输入 ``Target`` 产生的 ``Candidate`` 和 ``RoundData.gate_rows``；
    向 SDK 上传候选，返回 ``GateResult`` 和可审阅的平台测量记录。
    gate 指标不交给 Improver 或 Strategy。
    """
    parent_outputs = predict_rows(rnd.dataset_key, parent_checkpoint, round_data.gate_rows, feature_cache)
    candidate_outputs = predict_rows(rnd.dataset_key, candidate.checkpoint, round_data.gate_rows, feature_cache)
    local_result = local_gate(rnd.dataset_key, round_data.gate_rows,
                              parent_outputs, candidate_outputs, task_config["classes"],
                              candidate.training_report, rnd.wall_seconds)
    use_fixed_validation = round_data.role_summary["mode"] == "fixed-validation"
    if rnd.dataset_key == "A":
        group_result = {"accepted": True, "status": "not_applicable", "reason": "A 使用逐类别门控"}
    else:
        if use_fixed_validation:
            evaluation_rows = validation_rows  # 显式旧分支使用公开 validation。
            evaluation_parent_outputs = predict_rows(rnd.dataset_key, parent_checkpoint,
                                                     evaluation_rows, feature_cache)
            evaluation_candidate_outputs = predict_rows(rnd.dataset_key, candidate.checkpoint,
                                                        evaluation_rows, feature_cache)
        else:
            evaluation_rows = round_data.gate_rows  # 默认只在新数据 gate 上检查设备或工况。
            evaluation_parent_outputs = parent_outputs
            evaluation_candidate_outputs = candidate_outputs
        group_result = group_guard(rnd.dataset_key, evaluation_rows,
                                   evaluation_parent_outputs, evaluation_candidate_outputs)
    # 向平台传选样统计与训练池摘要，不上传样本 ID 或开发 gate 明细。
    submission_config = {**plan,
                         "pool": {key: value for key, value in candidate.pool_summary.items()
                                  if key != "training_ids"},
                         "parent_sha256": parent_sha, "pool_sha256": candidate.pool_sha256,
                         "parent_weights_reused": candidate.training_report.get("configuration", {}).get(
                             "parent_weights_reused", True)}
    # B 首次改为单层 CNN 时会重新初始化新网络，提交说明须与训练报告一致。
    reused_parent_weights = submission_config["parent_weights_reused"]
    change_summary = ("从 SDK 父检查点续训；实际配置和数据摘要见 configuration" if reused_parent_weights
                      else "读取 SDK 父检查点后初始化新网络并训练；未沿用父权重，实际配置见 configuration")
    submitted_candidate = rnd.submit_candidate(
        candidate.directory, hypothesis=plan["reason"],
        change_summary=change_summary,
        configuration=submission_config, seed=task_config["seed"],
        checkpoint_paths=["checkpoint.npz"], code_paths=[], predict_argv=PREDICT_ARGV)
    if use_fixed_validation:
        platform_result = platform_gate(submitted_candidate, rnd.frame.get("current_validation"),
                                        local_result["metric"])
    else:
        parent_measurement = ((rnd.frame.get("current_validation") or {}).get("metrics") or {})
        candidate_measurement = ((submitted_candidate.get("summary") or {}).get("metrics") or {})
        platform_result = {"accepted": True, "status": "record_only",
                           "reason": "平台公开测量仅留档，不参与新数据门控",
                           "parent": parent_measurement.get(local_result["metric"]),
                           "candidate": candidate_measurement.get(local_result["metric"])}
    return GateResult(submitted_candidate, local_result, platform_result, group_result,
                      local_result["accepted"] and platform_result["accepted"] and
                      group_result["accepted"])
