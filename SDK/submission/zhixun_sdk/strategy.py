"""组织非 gate 经验，向平台绑定 Qwen 请求结构化方案并核验。"""

from __future__ import annotations

import json
import math
import os


PLAN_VERSION = "sdk-plan-v1"
POOL_MODES = ("all-untrained", "warning-window")
HISTORY_MODES = ("full", "sampled-half", "sampled")


def _hint(evidence: dict, events: list[dict]) -> str:
    """给模型一条可检查的固定规则提示，模型仍需自己决定。"""
    signal = evidence["supervised"]
    if signal["level"] == "insufficient":
        return "NoTrain：新标签覆盖不足"
    previous = events[-1] if events else {}
    persistent = (previous.get("supervised_level") in ("warning", "drift") and
                  previous.get("parent_sha256") == evidence.get("parent_sha256"))
    if signal.get("severe") or signal["level"] == "drift" and (persistent or evidence["input_ks"]["is_drift"]):
        return "Train：严重或重复的监督退化"
    return "NoTrain：目前缺少稳定的退化证据"


def request_plan(rnd, evidence: dict, events: list[dict], profile: dict) -> tuple[dict | None, str]:
    """每轮真实调用 SDK 模型网关；严格解析 JSON，格式错误不伪造训练方案。"""
    expected = os.environ.get("ZHIXUN_EXPECTED_MODEL")
    if expected and rnd.model_name != expected:
        raise ValueError("平台绑定的模型与队伍选定模型不一致")
    context = {"task": rnd.dataset_key, "round": rnd.round_index, "evidence": evidence,
               "recent_experience": events[-3:], "rule_hint": _hint(evidence, events),
               "base_training": {key: profile[key] for key in ("learning_rate", "batch_size")},
               "allowed_pool_modes": POOL_MODES, "allowed_history_modes": HISTORY_MODES}
    instructions = ("你是工业模型训练师。请依据证据和历史决定是否续训，只返回一个 JSON 对象，"
                    "字段为 action(Train/NoTrain)、reason、epochs、learning_rate、batch_size、"
                    "pool_mode、history_mode。NoTrain 可省略参数。不得引用未下发数据，"
                    "不得要求从头训练。检测信号只是线索，最终由程序校验和门控。")
    receipt = rnd.model([{"role": "system", "content": instructions},
                         {"role": "user", "content": json.dumps(context, ensure_ascii=False, allow_nan=False)}],
                        max_tokens=min(768, rnd.max_output_tokens), temperature=0)
    try:
        raw = json.loads(receipt.text)
        return validate_plan(raw, evidence, profile), receipt.call_id
    except (ValueError, TypeError, KeyError) as exc:
        first_error = f"{receipt.call_id}: {type(exc).__name__}: {str(exc)[:120]}"
    repair = rnd.model([{"role": "system", "content": "把已有方案改写成单个合法 JSON 对象；只修复格式，不增加新数据或参数。"},
                        {"role": "user", "content": receipt.text[:3000]}],
                       max_tokens=min(768, rnd.max_output_tokens), temperature=0)
    try:
        raw = json.loads(repair.text)
        return validate_plan(raw, evidence, profile), repair.call_id
    except (ValueError, TypeError, KeyError) as exc:
        return None, f"{first_error}；{repair.call_id}: {type(exc).__name__}: {str(exc)[:120]}"


def validate_plan(plan: dict, evidence: dict, profile: dict) -> dict:
    """模型只能在训练器支持的范围内调整；非法方案拒绝而不静默修正。"""
    if not isinstance(plan, dict) or plan.get("action") not in ("Train", "NoTrain"):
        raise ValueError("方案不是 Train/NoTrain 对象")
    reason = plan.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 500:
        raise ValueError("方案理由缺失或过长")
    if plan["action"] == "NoTrain":
        return {"version": PLAN_VERSION, "action": "NoTrain", "reason": reason.strip()}
    if evidence["new_rows"] == 0 or evidence["supervised"]["level"] == "insufficient":
        raise ValueError("没有足够新监督证据，不允许训练")
    epochs, learning_rate, batch_size = plan.get("epochs"), plan.get("learning_rate"), plan.get("batch_size")
    if type(epochs) is not int or not 1 <= epochs <= 3:
        raise ValueError("epochs 必须在 1..3")
    if (isinstance(learning_rate, bool) or not isinstance(learning_rate, (int, float)) or
            not math.isfinite(learning_rate) or
            not profile["learning_rate"] / 4 <= learning_rate <= profile["learning_rate"] * 2):
        raise ValueError("学习率越界")
    if type(batch_size) is not int or not 16 <= batch_size <= profile["batch_size"] * 2:
        raise ValueError("batch_size 越界")
    if plan.get("pool_mode") not in POOL_MODES or plan.get("history_mode") not in HISTORY_MODES:
        raise ValueError("训练池模式未知")
    return {"version": PLAN_VERSION, "action": "Train", "reason": reason.strip(),
            "epochs": epochs, "learning_rate": float(learning_rate), "batch_size": batch_size,
            "pool_mode": plan["pool_mode"], "history_mode": plan["history_mode"]}
