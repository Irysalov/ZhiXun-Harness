"""比较父/候选在开发 gate 上的表现，再核对 SDK 返回的公开测量。"""

from __future__ import annotations

import math

from .monitoring import metrics


def local_gate(task_id: str, gate_rows: list[dict], parent_outputs: list[dict],
               candidate_outputs: list[dict], classes: list[str], report: dict,
               wall_seconds: int | None) -> dict:
    """固定开发门槛；gate 不参加训练，也不进入给 Qwen 的提示。"""
    old = metrics(gate_rows, parent_outputs, task_id, classes)
    new = metrics(gate_rows, candidate_outputs, task_id, classes)
    metric = "macro_f1" if task_id == "A" else "rmse"
    if task_id == "A":
        gain = new[metric] - old[metric]
        good = gain >= .005
        if min(new["class_support"].values()) < 2:
            good = False
        forgotten = [label for label in classes
                     if new["class_f1"][label] < old["class_f1"][label] - .05]
        good = good and not forgotten
    else:
        gain = (old[metric] - new[metric]) / max(old[metric], 1e-12)
        good = gain >= .001
        forgotten = []
    if wall_seconds is not None and report["training_seconds"] > min(600, wall_seconds):
        good = False
    return {"accepted": bool(good), "metric": metric, "parent": old[metric],
            "candidate": new[metric], "gain": gain, "forgotten_classes": forgotten,
            "reason": "开发 gate 通过" if good else "开发 gate 未通过"}


def platform_gate(submitted: dict, parent_summary: dict, metric: str) -> dict:
    """平台测量若给出同一指标的父/候选值，也必须满足最低收益。"""
    candidate = (submitted.get("summary") or {}).get("metrics") or {}
    parent = (parent_summary or {}).get("metrics") or {}
    candidate_value = candidate.get(metric)
    parent_value = parent.get(metric)
    if isinstance(candidate_value, bool) or not isinstance(candidate_value, (int, float)) or not math.isfinite(candidate_value):
        return {"accepted": False, "reason": "平台候选测量缺少有效主指标"}
    if parent_value is None:
        return {"accepted": True, "reason": "平台候选主指标有效；父指标未下发，以本地开发 gate 为准",
                "candidate": candidate_value}
    if isinstance(parent_value, bool) or not isinstance(parent_value, (int, float)) or not math.isfinite(parent_value):
        return {"accepted": False, "reason": "平台父模型测量非法"}
    gain = (candidate_value - parent_value if metric == "macro_f1"
            else (parent_value - candidate_value) / max(parent_value, 1e-12))
    threshold = .005 if metric == "macro_f1" else .001
    return {"accepted": gain >= threshold,
            "reason": "平台测量达到门槛" if gain >= threshold else "平台测量未达到门槛",
            "parent": parent_value, "candidate": candidate_value, "gain": gain}
