"""整理可回流给下一轮的实验经验；开发 gate 明细留在审计状态中。"""

from __future__ import annotations


def make_event(rnd, parent_sha: str, round_evidence: dict | None,
               plan: dict | None, decision: str, reason: str,
               selection_gain: float | None = None) -> dict:
    """记录本轮非 gate 事实；下一轮 Strategy 只读取这种摘要。"""
    return {"round": rnd.round_index, "parent_sha256": parent_sha,
            "new_rows": round_evidence["new_rows"] if round_evidence else None,
            "supervised_level": round_evidence["supervised"]["level"] if round_evidence else None,
            "ks_alarm": round_evidence["input_ks"]["is_drift"] if round_evidence else None,
            "plan": plan, "decision": decision, "reason": reason,
            "selection_gain": selection_gain}


def selection_gain(task_id: str, training_report: dict) -> float:
    """从训练器的 selection 指标计算方向统一的收益，正数代表改善。"""
    metric = "macro_f1" if task_id == "A" else "rmse"
    before = training_report["validation_before"][metric]
    after = training_report["validation_after"][metric]
    return after - before if task_id == "A" else before - after
