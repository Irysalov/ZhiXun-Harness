"""整理可回流给下一轮的实验经验，过滤门控审计信息。"""

from __future__ import annotations


def make_event(rnd, parent_sha: str, round_evidence: dict | None,
               plan: dict | None, decision: str, reason: str,
               selection_gain: float | None = None) -> dict:
    """记录本轮事实；下一轮模型只接收 model_experience() 筛出的字段。"""
    return {"round": rnd.round_index, "parent_sha256": parent_sha,
            "new_rows": round_evidence["new_rows"] if round_evidence else None,
            "supervised_level": round_evidence["supervised"]["level"] if round_evidence else None,
            "ks_alarm": round_evidence["input_ks"]["is_drift"] if round_evidence else None,
            "plan": plan, "decision": decision, "reason": reason,
            "selection_gain": selection_gain}


def model_experience(events: list[dict]) -> list[dict]:
    """只向训练师提供方案、监测信号和 selection 收益，兼容旧状态事件。"""
    allowed_fields = ("round", "new_rows", "supervised_level", "ks_alarm", "plan", "selection_gain")
    return [{key: event[key] for key in allowed_fields if key in event}
            for event in events[-3:]]


def selection_gain(task_id: str, training_report: dict) -> float:
    """从训练器的 selection 指标计算方向统一的收益，正数代表改善。"""
    metric = "macro_f1" if task_id == "A" else "rmse"
    before = training_report["validation_before"][metric]
    after = training_report["validation_after"][metric]
    return after - before if task_id == "A" else before - after
