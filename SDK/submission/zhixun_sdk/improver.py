"""向 SDK 模型网关请求训练方案，并核对模型回复能否由现有程序执行。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os

from .strategy import (OPTIMIZERS, PLAN_VERSION, POOL_MODES, REGULARIZATIONS,
                       STRATEGY_VERSION, SYSTEM_INSTRUCTIONS, build_context,
                       fixed_normalization_blend,
                       training_epoch_limit)
from .system_state import digest


@dataclass(frozen=True)
class PlanResult:
    """合法方案、模型调用引用和完整审阅记录。"""

    plan: dict | None  # None 表示首次回复及一次纠错均不合法。
    call_reference: str  # 模型网关返回的真实调用 ID 或失败说明。
    trace: dict  # 提示、原回复和校验过程，仅保存审计状态。


def _audit_text(text: str) -> str:
    """屏蔽本地测试密钥，避免提示和原始回复进入持久状态时泄露。"""
    api_key = os.environ.get("PYTRIO_API_KEY")
    return text.replace(api_key, "[已隐藏密钥]") if api_key else text


def _parse_reply(text: str) -> dict:
    """接受单个 JSON 对象或被标准 Markdown 代码栏包围的 JSON 对象。"""
    content = text.strip()
    if content.startswith("```") and content.endswith("```"):
        content = content[content.find("\n") + 1:-3].strip()
    parsed = json.loads(content)
    if not isinstance(parsed, dict):
        raise ValueError("模型回复必须是单个 JSON 对象")
    return parsed


def _number(value, name: str, minimum: float, maximum: float,
            *, include_zero: bool = False) -> float:
    """核对有限数及训练器真正支持的数值边界。"""
    if (isinstance(value, bool) or not isinstance(value, (int, float)) or
            not math.isfinite(value) or value < minimum or value > maximum or
            (not include_zero and value == 0)):
        raise ValueError(f"{name} 必须是 {minimum:g}..{maximum:g} 内的有效数值")
    return float(value)


def validate_plan(proposed_plan: dict, round_evidence: dict, task_config: dict) -> dict:
    """校验动作、参数、数据可用性与只读权限，不替大模型决定训练时机。"""
    if not isinstance(proposed_plan, dict) or proposed_plan.get("action") not in ("Train", "NoTrain"):
        raise ValueError("方案必须是 action=Train 或 NoTrain 的 JSON 对象")
    allowed_keys = {"version", "action", "reason", "epochs", "learning_rate", "batch_size", "pool_mode",
                    "new_data_fraction", "old_new_ratio", "optimizer", "weight_decay",
                    "regularization", "regularization_strength", "normalization_blend",
                    "next_train_fraction"}
    unknown_keys = set(proposed_plan) - allowed_keys  # 不接收命令、路径或未支持的代码修改字段。
    if unknown_keys:
        raise ValueError(f"方案包含不支持的字段：{sorted(unknown_keys)}")
    if "version" in proposed_plan and proposed_plan["version"] not in (PLAN_VERSION, "sdk-plan-v2"):
        raise ValueError(f"version 只能是 {PLAN_VERSION} 或 sdk-plan-v2")
    reason = proposed_plan.get("reason")
    if not isinstance(reason, str) or not reason.strip() or len(reason) > 1200:
        raise ValueError("reason 必须是 1..1200 字的解释")
    result = {"version": PLAN_VERSION, "action": proposed_plan["action"],
              "reason": reason.strip()}
    if "next_train_fraction" in proposed_plan:
        result["next_train_fraction"] = _number(
            proposed_plan["next_train_fraction"], "next_train_fraction", .2, .95)
    if result["action"] == "NoTrain":
        return result
    role_counts = round_evidence.get("data_roles", {})
    if not role_counts.get("pending_train") or not role_counts.get("gate"):
        raise ValueError("当前没有可训练新行或可评估的 gate 行")
    epochs = proposed_plan.get("epochs")
    batch_size = proposed_plan.get("batch_size")
    epoch_limit = training_epoch_limit(task_config.get("profile"))  # C 默认、B 实验开关的有效上限。
    if type(epochs) is not int or epochs < 1 or (epoch_limit is None and epochs > 10000):
        raise ValueError("epochs 必须是正整数；未启用单候选上限时训练器最多支持 10000")
    if type(batch_size) is not int or not 1 <= batch_size <= 65536:
        raise ValueError("batch_size 必须是训练器支持的 1..65536 整数")
    effective_epochs = min(epochs, epoch_limit) if epoch_limit is not None else epochs
    result.update(epochs=effective_epochs, batch_size=batch_size,
                  learning_rate=_number(proposed_plan.get("learning_rate"), "learning_rate", 0, 1),
                  pool_mode=proposed_plan.get("pool_mode"))
    if effective_epochs != epochs:
        result["requested_epochs"] = epochs  # 审阅记录同时保留模型原请求和真正执行的轮数。
    if result["pool_mode"] not in POOL_MODES:
        raise ValueError(f"pool_mode 只能是 {POOL_MODES}")
    result["new_data_fraction"] = _number(
        proposed_plan.get("new_data_fraction", 1), "new_data_fraction", 0, 1)
    if proposed_plan.get("old_new_ratio") is not None:
        result["old_new_ratio"] = _number(
            proposed_plan["old_new_ratio"], "old_new_ratio", 0, 100,
            include_zero=True)
    else:
        result["old_new_ratio"] = None  # 省略或 JSON null 均表示回放全部合法旧行。
    result["optimizer"] = proposed_plan.get("optimizer", "AdamW")
    if result["optimizer"] not in OPTIMIZERS:
        raise ValueError(f"optimizer 只能是 {OPTIMIZERS}")
    result["weight_decay"] = _number(
        proposed_plan.get("weight_decay", .01 if result["optimizer"] == "AdamW" else 0),
        "weight_decay", 0, 1, include_zero=True)
    if result["optimizer"] == "Adam" and result["weight_decay"]:
        raise ValueError("Adam 不使用解耦 weight_decay；改选 AdamW 或设为 0")
    result["regularization"] = proposed_plan.get("regularization", "none")
    if result["regularization"] not in REGULARIZATIONS:
        raise ValueError(f"regularization 只能是 {REGULARIZATIONS}")
    if result["regularization"] == "kl" and task_config["task"] != "classification":
        raise ValueError("KL 正则化只适用于 A 分类任务")
    result["regularization_strength"] = _number(
        proposed_plan.get("regularization_strength", 0), "regularization_strength",
        0, 10, include_zero=True)
    if result["regularization"] == "none" and result["regularization_strength"]:
        raise ValueError("regularization=none 时 regularization_strength 必须为 0")
    requested_blend = _number(
        proposed_plan.get("normalization_blend", 0), "normalization_blend",
        0, 1, include_zero=True)
    fixed_blend = fixed_normalization_blend(task_config.get("profile"))
    result["normalization_blend"] = requested_blend if fixed_blend is None else fixed_blend
    if fixed_blend is not None and requested_blend != fixed_blend:
        result["requested_normalization_blend"] = requested_blend  # 审阅时可区分提议与实际执行。
    return result


def request_plan(rnd, round_evidence: dict, experience_events: list[dict],
                 task_config: dict, state_summary: dict,
                 previous_trial: dict | None = None) -> PlanResult:
    """读取本轮可见事实请求模型决策；错误时附具体原因再请求修复一次。"""
    expected_model = os.environ.get("ZHIXUN_EXPECTED_MODEL")
    if expected_model and rnd.model_name != expected_model:
        raise ValueError("平台绑定模型与队伍选定模型不一致")
    context = build_context(rnd, round_evidence, experience_events,
                            task_config, state_summary, previous_trial)
    user_prompt = json.dumps(context, ensure_ascii=False, allow_nan=False, indent=2)
    trace = {"strategy_version": STRATEGY_VERSION, "plan_version": PLAN_VERSION,
             "model_name": rnd.model_name, "platform_prompt_version": rnd.prompt_version,
             "system_prompt": SYSTEM_INSTRUCTIONS, "user_prompt": _audit_text(user_prompt),
             "prompt_sha256": digest(SYSTEM_INSTRUCTIONS), "context_sha256": digest(context),
             "attempts": []}
    messages = [{"role": "system", "content": SYSTEM_INSTRUCTIONS},
                {"role": "user", "content": user_prompt}]
    first_error = ""
    for attempt in range(2):
        try:
            receipt = rnd.model(messages, max_tokens=rnd.max_output_tokens,
                                temperature=0, enable_thinking=False)
        except Exception as error:
            if attempt == 0:
                raise  # 首次调用失败时由 Runner 按 SDK 失败路径处理。
            trace["attempts"].append({"purpose": "repair", "validation": "call_failed",
                                      "error": f"{type(error).__name__}: {str(error)[:200]}"})
            return PlanResult(None, first_error + "；纠错调用失败", trace)
        try:
            plan = validate_plan(_parse_reply(receipt.text), round_evidence, task_config)
            trace["attempts"].append({"purpose": "initial" if attempt == 0 else "repair",
                                      "call_id": receipt.call_id,
                                      "raw_text": _audit_text(receipt.text),
                                      "validation": "accepted"})
            return PlanResult(plan, receipt.call_id, trace)
        except (ValueError, TypeError, KeyError) as error:
            explanation = f"{type(error).__name__}: {error}"
            trace["attempts"].append({"purpose": "initial" if attempt == 0 else "repair",
                                      "call_id": receipt.call_id,
                                      "raw_text": _audit_text(receipt.text),
                                      "validation": "rejected", "error": explanation[:300]})
            first_error = f"{receipt.call_id}: {explanation[:180]}"
            messages = [{"role": "system", "content": SYSTEM_INSTRUCTIONS},
                        {"role": "user", "content": user_prompt},
                        {"role": "assistant", "content": receipt.text[:2500]},
                        {"role": "user", "content":
                         f"上一个 JSON 无法执行：{explanation[:300]}。只修正错误字段，"
                         "按原证据重新输出一个完整 JSON 对象；不要写命令或路径。"}]
    return PlanResult(None, first_error, trace)
