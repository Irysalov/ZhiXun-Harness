"""通过 SDK 大模型网关提出训练方案，并对模型回复作严格的结构校验。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os

from .strategy import (HISTORY_MODES, PLAN_VERSION, POOL_MODES,
                       STRATEGY_VERSION, SYSTEM_INSTRUCTIONS, build_context)
from .system_state import digest


def _audit_text(reply_text: str) -> str:
    """保存模型原文前遮蔽当前进程的 PyTRiO 密钥。"""
    api_key = os.environ.get("PYTRIO_API_KEY")
    return reply_text.replace(api_key, "[已隐藏密钥]") if api_key else reply_text


@dataclass(frozen=True)
class PlanResult:
    """Improver 的输出：合法方案、调用引用及独立的方案审计记录。"""

    plan: dict | None  # 已通过程序边界核验的方案；None 表示两次回复都不合法。
    call_reference: str  # 成功调用的 ID，或便于解释两次失败的简短说明。
    trace: dict  # 逐次原始文本及校验结果；只进审计状态，不进下轮提示。


def request_plan(rnd, round_evidence: dict, experience_events: list[dict],
                 task_config: dict) -> PlanResult:
    """用 Strategy 上下文请求平台绑定模型生成 Train/NoTrain 方案。

    ``rnd`` 提供官方模型网关；输入证据、非 gate 事件和任务参数。
    首次回复非法时只请求一次格式修复；返回 ``PlanResult``，
    其中 ``plan=None`` 表示两次回复均未通过程序校验。
    """
    expected_model = os.environ.get("ZHIXUN_EXPECTED_MODEL")
    if expected_model and rnd.model_name != expected_model:
        raise ValueError("平台绑定的模型与队伍选定模型不一致")
    strategy_context = build_context(rnd, round_evidence, experience_events, task_config)
    plan_trace = {"strategy_version": STRATEGY_VERSION, "plan_version": PLAN_VERSION,
                  "model_name": rnd.model_name,
                  "platform_prompt_version": rnd.frame.get("prompt_version"),
                  "prompt_sha256": digest(SYSTEM_INSTRUCTIONS),
                  "context_sha256": digest(strategy_context), "attempts": []}
    receipt = rnd.model(
        [{"role": "system", "content": SYSTEM_INSTRUCTIONS},
         {"role": "user", "content": json.dumps(strategy_context, ensure_ascii=False, allow_nan=False)}],
        max_tokens=min(768, rnd.max_output_tokens), temperature=0)
    try:
        proposed_plan = json.loads(receipt.text)
        accepted_plan = validate_plan(proposed_plan, round_evidence, task_config)
        plan_trace["attempts"].append({"purpose": "initial", "call_id": receipt.call_id,
                                       "raw_text": _audit_text(receipt.text), "validation": "accepted"})
        return PlanResult(accepted_plan, receipt.call_id, plan_trace)
    except (ValueError, TypeError, KeyError) as error:
        first_error = f"{receipt.call_id}: {type(error).__name__}: {str(error)[:120]}"
        plan_trace["attempts"].append({"purpose": "initial", "call_id": receipt.call_id,
                                       "raw_text": _audit_text(receipt.text), "validation": "rejected",
                                       "error": str(error)[:200]})
    try:
        repair_receipt = rnd.model(
            [{"role": "system", "content": "把已有方案改写成单个合法 JSON 对象；只修复格式，不增加新数据或参数。"},
             {"role": "user", "content": receipt.text[:3000]}],
            max_tokens=min(768, rnd.max_output_tokens), temperature=0)
    except Exception as error:
        plan_trace["attempts"].append({"purpose": "repair", "validation": "call_failed",
                                       "error": f"{type(error).__name__}: {str(error)[:200]}"})
        return PlanResult(None, first_error + "；格式修复调用失败", plan_trace)
    try:
        repaired_plan = json.loads(repair_receipt.text)
        accepted_plan = validate_plan(repaired_plan, round_evidence, task_config)
        plan_trace["attempts"].append({"purpose": "repair", "call_id": repair_receipt.call_id,
                                       "raw_text": _audit_text(repair_receipt.text), "validation": "accepted"})
        return PlanResult(accepted_plan, repair_receipt.call_id, plan_trace)
    except (ValueError, TypeError, KeyError) as error:
        plan_trace["attempts"].append({"purpose": "repair", "call_id": repair_receipt.call_id,
                                       "raw_text": _audit_text(repair_receipt.text), "validation": "rejected",
                                       "error": str(error)[:200]})
        return PlanResult(None, f"{first_error}；{repair_receipt.call_id}: "
                                f"{type(error).__name__}: {str(error)[:120]}", plan_trace)


def validate_plan(proposed_plan: dict, round_evidence: dict, task_config: dict) -> dict:
    """只允许训练器支持的动作与参数；越界时拒绝，不暗中修改模型方案。"""
    if not isinstance(proposed_plan, dict) or proposed_plan.get("action") not in ("Train", "NoTrain"):
        raise ValueError("方案不是 Train/NoTrain 对象")
    reason = proposed_plan.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
        raise ValueError("方案理由缺失或过长")
    if proposed_plan["action"] == "NoTrain":
        return {"version": PLAN_VERSION, "action": "NoTrain", "reason": reason.strip()}
    role_counts = round_evidence.get("data_roles", {})  # 新批留出集不足时不能执行可靠的候选比较。
    if (round_evidence["new_rows"] == 0 or round_evidence["supervised"]["level"] == "insufficient" or
            not role_counts.get("selection") or not role_counts.get("gate")):
        raise ValueError("没有足够新监督证据，不允许训练")
    epochs = proposed_plan.get("epochs")
    learning_rate = proposed_plan.get("learning_rate")
    batch_size = proposed_plan.get("batch_size")
    if type(epochs) is not int or not 1 <= epochs <= 3:
        raise ValueError("epochs 必须在 1..3")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or
            not math.isfinite(learning_rate) or
            not task_config["learning_rate"] / 4 <= learning_rate <= task_config["learning_rate"] * 2):
        raise ValueError("学习率越界")
    if type(batch_size) is not int or not 16 <= batch_size <= task_config["batch_size"] * 2:
        raise ValueError("batch_size 越界")
    if proposed_plan.get("pool_mode") not in POOL_MODES or proposed_plan.get("history_mode") not in HISTORY_MODES:
        raise ValueError("训练池模式未知")
    return {"version": PLAN_VERSION, "action": "Train", "reason": reason.strip(),
            "epochs": epochs, "learning_rate": float(learning_rate), "batch_size": batch_size,
            "pool_mode": proposed_plan["pool_mode"], "history_mode": proposed_plan["history_mode"]}
