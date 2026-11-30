"""向 SDK 模型网关请求训练方案，并核对模型回复能否由现有程序执行。"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os

from .strategy import (OPTIMIZERS, PLAN_VERSION, POOL_MODES, REGULARIZATIONS,
                       STRATEGY_VERSION, SYSTEM_INSTRUCTIONS,
                       TRAINING_DECISION_INSTRUCTIONS, build_context,
                       c_train_policy, fixed_normalization_blend,
                       training_epoch_limit)
from .system_state import digest


@dataclass(frozen=True)
class PlanResult:
    """合法方案、模型调用引用和完整审阅记录。"""

    plan: dict | None  # None 表示首次回复及一次纠错均不合法。
    call_reference: str  # 模型网关返回的真实调用 ID 或失败说明。
    trace: dict  # 提示、原回复和校验过程，仅保存审计状态。


@dataclass(frozen=True)
class TrainingDecisionResult:
    """Gate_1 的训练判断与调用记录；无效回复时由原方案入口接管。"""

    decision: dict | None  # 合法回复只包含 need_train 和 reason。
    trace: dict  # 每次模型原回复、校验错误和调用 ID。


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
                    "next_train_fraction", "model_type"}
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
    if proposed_plan.get("next_train_fraction") is not None:
        result["next_train_fraction"] = _number(
            proposed_plan["next_train_fraction"], "next_train_fraction", .2, .95)
    if result["action"] == "NoTrain":
        return result
    task_id = task_config.get("profile")  # C 可选择 MLP、UKF 扩展或轻量树。
    model_type = proposed_plan.get("model_type", "baseline-mlp")
    if task_id == "C":
        if model_type not in ("baseline-mlp", "c-ukf", "c-l-tree"):
            raise ValueError("C 的 model_type 只能为 baseline-mlp、c-ukf 或 c-l-tree")
        if os.environ.get("ZHIXUN_C_ALLOWED_MODEL_TYPE") == "baseline-mlp" and model_type != "baseline-mlp":
            raise ValueError("本次 C 隔离实验只比较 MLP 与固定残差结构")
        if c_train_policy() == "baseline-only" and model_type != "baseline-mlp":
            raise ValueError("C 保守模式只允许从父 MLP 短训")
        if task_config.get("parent_model_type") == "c-l-tree" and model_type != "c-l-tree":
            raise ValueError("当前父模型是 C 树检查点，本轮只能继续拟合 C 树或保留父模型")
        result["model_type"] = model_type
    elif "model_type" in proposed_plan:
        raise ValueError("A/B 的网络结构由当前提交配置固定")
    role_counts = round_evidence.get("data_roles", {})
    if not role_counts.get("pending_train") or not role_counts.get("gate"):
        raise ValueError("当前没有可训练新行或可评估的 gate 行")
    epochs = proposed_plan.get("epochs")
    batch_size = proposed_plan.get("batch_size")
    epoch_limit = training_epoch_limit(task_id)  # 仅实验开关设置的候选上限。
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
        result["requested_weight_decay"] = result["weight_decay"]  # 留下模型原建议供审阅。
        result["weight_decay"] = 0.0  # Adam 训练器没有解耦衰减，保留所选优化器。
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


def request_training_decision(rnd, round_evidence: dict, experience_events: list[dict],
                              task_config: dict, state_summary: dict) -> TrainingDecisionResult:
    """先请模型判断是否试训；仅传公开汇总，格式错误时保留原方案入口。"""
    context = build_context(rnd, round_evidence, experience_events, task_config, state_summary)
    context.pop("plan_options")  # Gate_1 决定训练时机，具体参数由下一阶段生成。
    context.pop("base_training")
    context["decision_stage"] = "gate_1"
    user_prompt = json.dumps(context, ensure_ascii=False, allow_nan=False)
    trace = {"stage": "gate_1", "model_name": rnd.model_name,
             "system_prompt": TRAINING_DECISION_INSTRUCTIONS,
             "user_prompt": _audit_text(user_prompt), "attempts": []}
    messages = [{"role": "system", "content": TRAINING_DECISION_INSTRUCTIONS},
                {"role": "user", "content": user_prompt}]
    for attempt in range(2):
        try:
            receipt = rnd.model(messages, max_tokens=min(rnd.max_output_tokens, 384),
                                temperature=0, enable_thinking=False)
            decision = _parse_reply(receipt.text)
            if (set(decision) != {"need_train", "reason"} or
                    type(decision["need_train"]) is not bool or
                    not isinstance(decision["reason"], str) or
                    not 1 <= len(decision["reason"].strip()) <= 500):
                raise ValueError("Gate_1 必须返回 need_train 布尔值和非空 reason")
            trace["attempts"].append({"call_id": receipt.call_id,
                                      "raw_text": _audit_text(receipt.text),
                                      "validation": "accepted"})
            return TrainingDecisionResult({"need_train": decision["need_train"],
                                           "reason": decision["reason"].strip()}, trace)
        except Exception as error:
            trace["attempts"].append({"validation": "rejected",
                                      "error": f"{type(error).__name__}: {str(error)[:200]}"})
            messages.append({"role": "user", "content":
                             "上次回复无效。只返回含 need_train 布尔值和 reason 字符串的 JSON 对象。"})
    return TrainingDecisionResult(None, trace)


def request_plan(rnd, round_evidence: dict, experience_events: list[dict],
                 task_config: dict, state_summary: dict,
                 previous_trial: dict | None = None,
                 training_decision: dict | None = None) -> PlanResult:
    """读取本轮可见事实请求模型决策；错误时附具体原因再请求修复一次。"""
    expected_model = os.environ.get("ZHIXUN_EXPECTED_MODEL")
    if expected_model and rnd.model_name != expected_model:
        raise ValueError("平台绑定模型与队伍选定模型不一致")
    context = build_context(rnd, round_evidence, experience_events,
                            task_config, state_summary, previous_trial, training_decision)
    user_prompt = json.dumps(context, ensure_ascii=False, allow_nan=False,
                             separators=(",", ":"))  # 保持 JSON 结构，省去重复空白。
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
