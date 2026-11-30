"""结算本轮改进，保存可继承状态并向 SDK 提交最终模型决定。"""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import sys

from .experiment_tracking import record_round
from .strategy import PLAN_VERSION
from .system_state import save_state


@dataclass(frozen=True)
class RoundDecision:
    """本轮最终决定：选中产物、继承检查点、实际训练样本及审计记录。"""

    event: dict  # 可回流给下轮策略的非 gate 事实摘要。
    selected_artifact_id: str  # 本轮选择的候选或原父模型产物 ID。
    selected_checkpoint_sha: str  # 下一轮应收到的父检查点 SHA。
    training_sample_ids: list[str] | None  # 采纳时实际训练池 ID；保留父模型时为 None。
    gate_record: dict | None  # 完整门控审计记录，不进入下轮模型提示。
    plan: dict | None  # 本轮合法方案，供 SDK 完成帧记录。
    reason: str  # 采纳、拒绝或回退的最终原因。
    plan_trace: dict | None = None  # 完整方案尝试只留在审计状态，不送给下轮模型。


def settle_round(rnd, state: dict, work_dir: Path, decision: RoundDecision,
                 history: list[dict], round_evidence: dict | None = None) -> None:
    """把 ``RoundDecision`` 写入下一轮状态并提交 SDK 完成帧。

    采纳候选时继承其训练样本 ID 与检查点 SHA；保留父模型时不改活跃训练池。
    ``history`` 只用于引用 SDK 已返回的真实历史 ID。
    """
    state["last_round"] = rnd.round_index
    state["expected_parent_sha256"] = decision.selected_checkpoint_sha
    if decision.plan and "next_train_fraction" in decision.plan:
        state["next_train_fraction"] = decision.plan["next_train_fraction"]  # 下批首次到达时才分配新比例。
    state["events"].append(decision.event)
    state["events"] = state["events"][-10:]
    if decision.plan_trace is not None:
        state.setdefault("plan_traces", []).append({"round": rnd.round_index, **decision.plan_trace})
        state["plan_traces"] = state["plan_traces"][-10:]
    if decision.training_sample_ids is not None:
        state["historical_ids"] = sorted(set(state["historical_ids"]) | set(decision.training_sample_ids))
        state["trained_ids"] = decision.training_sample_ids
        state["parent_start_round"] = rnd.round_index
    if decision.gate_record is not None:
        state.setdefault("gate_ledger", []).append(decision.gate_record)
    try:
        tracking_receipt = record_round(rnd, work_dir, decision, round_evidence)
    except Exception as error:
        tracking_receipt = {"round": rnd.round_index, "status": "failed",
                            "error_type": type(error).__name__}
    state.setdefault("experiment_records", []).append(tracking_receipt)
    state["experiment_records"] = state["experiment_records"][-10:]
    if tracking_receipt.get("status") != "recorded":
        print(f"第 {rnd.round_index} 轮 SwanLab 记录失败："
              f"{tracking_receipt.get('error_type', 'UnknownError')}",
              file=sys.stderr)
    elif os.environ.get("SWANLAB_API_KEY") and tracking_receipt.get("mode") == "offline":
        print(f"第 {rnd.round_index} 轮 SwanLab 在线同步未成功，已保存离线记录", file=sys.stderr)
    save_state(rnd, state, work_dir)
    finish_round(rnd, decision.selected_artifact_id, decision.plan, decision.reason,
                 history, (round_evidence or {}).get("device_id_visibility"))


def finish_round(rnd, selected_artifact_id: str, plan: dict | None,
                 reason: str, history: list[dict],
                 device_id_visibility: dict | None = None) -> None:
    """向 SDK 提交最终选择，并在 B 的报告配置中附上公开设备编号统计。"""
    configuration = ({key: value for key, value in plan.items() if key != "reason"}
                     if plan else {"action": "NoTrain", "version": PLAN_VERSION})
    if device_id_visibility is not None:
        configuration["device_id_visibility"] = device_id_visibility
    rnd.finish(selected_artifact_id=selected_artifact_id,
               hypothesis="依据本轮可见数据判断是否续训工业模型",
               change_summary="按本轮方案决定是否训练；候选的初始化方式和门控结果见实验记录",
               reason=reason[:1500], configuration=configuration, seed=42,
               history_ids=[item["id"] for item in history[-3:]],
               model_call_ids=list(rnd.call_ids))


def ensure_model_receipt(rnd) -> None:
    """早期数据出错时取得真实模型调用回执，满足 SDK 的轮次结束要求。"""
    if rnd.call_ids:
        return
    for _ in range(2):
        try:
            rnd.model([{"role": "user", "content": "本轮工业数据处理失败。请确认收到任务，并仅回复“已收到”。"}],
                      max_tokens=min(32, rnd.max_output_tokens), temperature=0,
                      enable_thinking=False)
            return
        except Exception:
            continue
    raise RuntimeError("模型调用均无回执；SDK 不允许无调用 ID 的轮次结束")
