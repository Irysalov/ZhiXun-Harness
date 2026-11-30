"""比较父/候选在已公开留出 gate 上的表现，并记录 SDK 返回的公开测量。"""

from __future__ import annotations

import math
import json
import os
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
MIN_B_RECENT_GATE_ROWS = 10  # 少于十行时，后续小批次不足以独立支持 B 候选晋升。
_BEARING_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s")
_ENGINE_ID = re.compile(r"^(fd\d+_train_u\d+)_c")


def b_recent_gate_enabled() -> bool:
    """读取 B 近期 gate 的实验开关；提交默认只用累计 gate。"""
    policy = os.environ.get("ZHIXUN_B_RECENT_GATE_POLICY", "off")
    if policy not in ("balanced", "off"):
        raise ValueError("ZHIXUN_B_RECENT_GATE_POLICY 只能为 balanced 或 off")
    return policy == "balanced"


@dataclass(frozen=True)
class GateResult:
    """Verifier 的输出：候选回执、开发 gate、跨组检查和最终采纳判断。"""

    submitted_candidate: dict  # SDK 上传后返回的候选产物 ID 和公开测量。
    local_result: dict  # 父/候选在本地开发 gate 的指标与门槛结果。
    platform_result: dict  # 平台公开测量的记录；仅显式旧验证分支用于门控。
    group_result: dict  # 可识别轴承或工况上的等权收益检查。
    accepted: bool  # 默认由新数据 gate 与其可识别分组决定。
    recent_result: dict | None = None  # B 的近期新增 gate 检查；其他任务为空。


def recent_b_gate_rows(gate_rows: list[dict], first_seen: dict[str, int]) -> list[dict]:
    """取 B 最近两次后续到达的 gate 行，防止首轮大批掩盖小批退化。

    只有首次到达时使用首批；发生后续到达后，首批退出近期窗口。
    空轮沿用最近的到达窗口，已锁定的 gate 角色不会改变。
    """
    arrival_rounds = sorted(set(first_seen.values()))  # 全部公开新行实际首次到达的轮次。
    recent_rounds = set(arrival_rounds[-2:] if len(arrival_rounds) > 2 else
                        arrival_rounds[1:] if len(arrival_rounds) == 2 else arrival_rounds)
    return [row for row in gate_rows if first_seen.get(row["id"]) in recent_rounds]


def recent_b_gate_guard(rows: list[dict], parent_outputs: list[dict],
                        candidate_outputs: list[dict]) -> dict:
    """用同一批近期留出行比较父/候选；样本不足时不晋升候选。"""
    if len(rows) < MIN_B_RECENT_GATE_ROWS:
        return {"accepted": False, "status": "insufficient", "rows": len(rows),
                "required_rows": MIN_B_RECENT_GATE_ROWS,
                "reason": "B 近期新增 gate 行不足，暂缓上线"}
    parent_rmse = metrics(rows, parent_outputs, "B", [])["rmse"]
    candidate_rmse = metrics(rows, candidate_outputs, "B", [])["rmse"]
    gain = (parent_rmse - candidate_rmse) / max(parent_rmse, 1e-12)
    accepted = gain >= -MAX_GROUP_REGRESSION_DROP  # 少量相关时点只拦明显退化。
    return {"accepted": accepted, "status": "tested", "rows": len(rows),
            "parent": parent_rmse, "candidate": candidate_rmse, "gain": gain,
            "max_drop": MAX_GROUP_REGRESSION_DROP,
            "reason": "B 近期 gate 未明显退化" if accepted else "B 近期 gate 明显退化"}


def review_gate(rnd, gate: GateResult, attempts_remaining: int) -> dict:
    """可选地请平台模型审阅候选；输入只有已公开的汇总指标。

    返回 accept、retry 或 keep，交给 Runner 决定是否继承或继续试训。
    模型回复无效时退回原有数值 gate；模型不能访问或修改样本文件。
    """
    mode = os.environ.get("ZHIXUN_GATE_REVIEW", "AC")  # A/C 审阅候选，B 保留固定门槛。
    if mode not in ("fixed", "model", "A", "AC"):
        raise ValueError("ZHIXUN_GATE_REVIEW 必须为 fixed、model、A 或 AC")
    if mode in ("A", "AC"):
        mode = "model" if rnd.dataset_key in mode else "fixed"
    fallback_action = "accept" if gate.accepted else "retry" if attempts_remaining else "keep"
    if mode == "fixed":
        return {"action": fallback_action, "basis": "fixed_gate",
                "reason": (gate.recent_result["reason"] if gate.recent_result and
                           not gate.recent_result["accepted"] else gate.local_result["reason"]),
                "status": "fixed"}

    # 完整设备明细仍留在 gate_ledger；模型只需最差组和总体结论作审查。
    group_scores = gate.group_result.get("groups") or {}  # 每台可见设备的同集 RMSE 收益。
    worst_groups = sorted(group_scores.items(), key=lambda item: item[1]["gain"])[:3]
    group_summary = {key: gate.group_result.get(key) for key in
                     ("status", "accepted", "group_macro_gain", "worst_group_gain",
                      "required_gain", "max_group_drop", "reason")}
    group_summary["group_count"] = len(group_scores)
    group_summary["worst_groups"] = [
        {"name": name, "rows": score["rows"], "parent": score["parent"],
         "candidate": score["candidate"], "gain": score["gain"]}
        for name, score in worst_groups]
    # 候选只可依据同一批 gate 的父/候选对照作主判断；平台开发指标单列作风险参考。
    evidence = {"task": rnd.dataset_key, "round": rnd.round_index,
                "attempts_remaining": attempts_remaining,
                "gate": gate.local_result, "device_groups": group_summary,
                "recent_gate": gate.recent_result,
                "platform_development": gate.platform_result,
                "metric_direction": "higher" if rnd.dataset_key == "A" else "lower"}
    system_prompt = (
        "你是工业模型 Verifier。根据同一批公开 gate 上父模型与候选的汇总指标，"
        "决定 accept、retry 或 keep。accept 要求候选主指标确有改善；"
        "A 还要检查逐类 F1 和 Accuracy，B 要检查可见设备组退化。"
        "C 要同时比较整体 RMSE、设备等权平均收益与最差设备："
        "单台设备退化是风险证据，不是自动否决条件；若整体和多数设备明显改善，"
        "可以接受局部退化，但须说明取舍。若改善仅来自少数设备或风险难以判断，"
        "选择 retry 或 keep。平台开发指标若来自另一批数据，只用于提示风险。"
        "只返回 JSON 对象，字段为 action、basis、reason；basis 填 overall 或 risk。"
        "不要声称 gate 证明了隐藏设备的性能，不要输出命令或文件路径。")
    user_prompt = json.dumps(evidence, ensure_ascii=False, allow_nan=False)
    receipt = None  # 保留本次模型调用回执，校验失败时也能审计原回复。
    try:
        receipt = rnd.model([{"role": "system", "content": system_prompt},
                             {"role": "user", "content": user_prompt}],
                            max_tokens=min(rnd.max_output_tokens, 384),
                            temperature=0, enable_thinking=False)
        raw_text = receipt.text.strip()  # 原回复只用于审计；不作为下游程序指令执行。
        if raw_text.startswith("```") and raw_text.endswith("```"):
            raw_text = raw_text[raw_text.find("\n") + 1:-3].strip()
        reply = json.loads(raw_text)
        if not isinstance(reply, dict) or set(reply) != {"action", "basis", "reason"}:
            raise ValueError("Verifier 回复必须只包含 action、basis、reason")
        action = reply["action"]  # accept 上线，retry 本轮再试，keep 保留父模型。
        if action not in ("accept", "retry", "keep") or (action == "retry" and not attempts_remaining):
            raise ValueError("Verifier 选择了不可执行的动作")
        if reply["basis"] not in ("overall", "risk") or not isinstance(reply["reason"], str) or not reply["reason"].strip():
            raise ValueError("Verifier 的依据或理由无效")
        if action == "accept":
            if reply["basis"] != "overall" or gate.local_result["gain"] <= 0:
                raise ValueError("采纳候选需要同一 gate 主指标改善")
            if rnd.dataset_key == "A":
                if gate.local_result["forgotten_classes"] or gate.local_result["accuracy_gain"] < -.02:
                    raise ValueError("候选存在可见类别退化或 Accuracy 下降")
            elif (rnd.dataset_key == "B" and gate.group_result["status"] == "tested" and
                  (gate.group_result["group_macro_gain"] <= 0 or
                   gate.group_result["worst_group_gain"] < -MAX_GROUP_REGRESSION_DROP)):
                raise ValueError("候选存在可见设备组的显著退化")
            if gate.recent_result is not None and not gate.recent_result["accepted"]:
                raise ValueError("候选未通过 B 近期 gate 检查")
        api_key = os.environ.get("PYTRIO_API_KEY")  # 审计记录不能含本地测试密钥。
        safe_text = receipt.text.replace(api_key, "[已隐藏密钥]") if api_key else receipt.text
        return {"action": action, "basis": reply["basis"], "reason": reply["reason"].strip()[:500],
                "status": "model", "call_id": receipt.call_id,
                "trace": {"system_prompt": system_prompt, "user_prompt": user_prompt,
                          "raw_text": safe_text, "validation": "accepted"}}
    except Exception as error:
        api_key = os.environ.get("PYTRIO_API_KEY")
        raw_text = receipt.text if receipt is not None else None
        if raw_text is not None and api_key:
            raw_text = raw_text.replace(api_key, "[已隐藏密钥]")
        return {"action": fallback_action, "basis": "fixed_gate",
                "reason": gate.local_result["reason"], "status": "fallback",
                "error": f"{type(error).__name__}: {str(error)[:180]}",
                "trace": {"system_prompt": system_prompt, "user_prompt": user_prompt,
                          "call_id": receipt.call_id if receipt is not None else None,
                          "raw_text": raw_text, "validation": "rejected"}}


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
    group_positions: dict[str, list[int]] = {}  # B 按整根轴承、C 按整台发动机审查可见误差。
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
                (task_id == "C" or worst_group_gain >= -MAX_GROUP_REGRESSION_DROP))
    return {"accepted": accepted, "status": "tested", "groups": group_scores,
            "group_macro_gain": group_macro_gain, "worst_group_gain": worst_group_gain,
            "required_gain": MIN_REGRESSION_GAIN, "max_group_drop": MAX_GROUP_REGRESSION_DROP,
            "reason": (("评估设备等权收益达标；最差设备作为审阅风险" if accepted else
                        "评估设备等权收益未达标") if task_id == "C" else
                       ("评估数据各组收益与退化限制达标" if accepted else
                        "评估数据各组收益或退化限制未达标"))}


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
                     feature_cache: FeatureCache | None = None,
                     first_seen: dict[str, int] | None = None) -> GateResult:
    """默认只用新数据 gate 决定是否晋升；显式旧验证分支沿用原门控。

    输入 ``Target`` 产生的 ``Candidate`` 和 ``RoundData.gate_rows``；
    向 SDK 上传候选，返回 ``GateResult`` 和可审阅的平台测量记录。
    本轮失败候选的汇总指标与审查动作会交给 Improver 生成下一次方案；
    原始 gate 样本与标签不进入提示词。
    """
    parent_outputs = predict_rows(rnd.dataset_key, parent_checkpoint, round_data.gate_rows, feature_cache)
    candidate_outputs = predict_rows(rnd.dataset_key, candidate.checkpoint, round_data.gate_rows, feature_cache)
    local_result = local_gate(rnd.dataset_key, round_data.gate_rows,
                              parent_outputs, candidate_outputs, task_config["classes"],
                              candidate.training_report, rnd.wall_seconds)
    recent_result = None  # 只有 B 显式启用实验开关时才增加近期 gate 检查。
    if (rnd.dataset_key == "B" and b_recent_gate_enabled() and first_seen is not None and
            round_data.role_summary["mode"] != "fixed-validation"):
        recent_ids = {row["id"] for row in recent_b_gate_rows(round_data.gate_rows, first_seen)}
        recent_positions = [index for index, row in enumerate(round_data.gate_rows)
                            if row["id"] in recent_ids]
        recent_result = recent_b_gate_guard(
            [round_data.gate_rows[index] for index in recent_positions],
            [parent_outputs[index] for index in recent_positions],
            [candidate_outputs[index] for index in recent_positions])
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
    checkpoint_paths = ["checkpoint.npz"]  # 扩展与父权重在同一候选产物中声明。
    if (candidate.directory / "extension.npz").is_file():
        checkpoint_paths.append("extension.npz")
    submitted_candidate = rnd.submit_candidate(
        candidate.directory, hypothesis=plan["reason"],
        change_summary=change_summary,
        configuration=submission_config, seed=task_config["seed"],
        checkpoint_paths=checkpoint_paths, code_paths=[], predict_argv=PREDICT_ARGV)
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
                      group_result["accepted"] and
                      (recent_result is None or recent_result["accepted"]), recent_result)
