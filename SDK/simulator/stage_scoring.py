"""模拟平台独立持有 validation 阶段，并按公开客观评分公式汇总结果。"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import math


STAGE_END_ROUNDS = (2, 5, 8, 10)


def _hash(identity: str) -> bytes:
    """给平台侧的阶段分组提供稳定排序，不依赖 Python 进程的随机种子。"""
    return hashlib.sha256(identity.encode("utf-8")).digest()


def freeze_validation_stages(task: str, validation: list[dict], group_key) -> list[dict]:
    """运行前把旧 validation 锁成四个互斥阶段；行及答案不进入 Harness。

    A 按类别均分，B 在每根轴承内按时间切段，C 按 FD 分层分配整台发动机。
    返回的 rows 仅供模拟宿主预测；写报告时只保存 ID 摘要和行数。
    """
    stages = [[] for _ in STAGE_END_ROUNDS]
    if task == "A":
        by_class = defaultdict(list)
        for row in validation:
            by_class[row["answer"]].append(row)
        for rows in by_class.values():
            for index, row in enumerate(sorted(rows, key=lambda item: _hash(item["id"]))):
                stages[index % len(stages)].append(row)
    elif task == "B":
        by_bearing = defaultdict(list)
        for row in validation:
            by_bearing[group_key(task, row)].append(row)
        for rows in by_bearing.values():
            ordered = sorted(rows, key=lambda item: item["id"])
            for index, row in enumerate(ordered):
                stages[min(len(stages) - 1, index * len(stages) // len(ordered))].append(row)
    elif task == "C":
        by_engine = defaultdict(list)
        for row in validation:
            by_engine[group_key(task, row)].append(row)
        by_subset = defaultdict(list)
        for engine, rows in by_engine.items():
            by_subset[engine.split(":", 1)[0]].append((engine, rows))
        for engines in by_subset.values():
            loads = [0] * len(stages)
            for engine, rows in sorted(engines, key=lambda item: (-len(item[1]), _hash(item[0]))):
                index = min(range(len(stages)), key=lambda slot: (loads[slot], slot))
                stages[index].extend(rows)
                loads[index] += len(rows)
    else:
        raise ValueError(f"未知任务：{task}")
    if any(not rows for rows in stages):
        raise ValueError("validation 不足以组成四个非空阶段")
    if len({row["id"] for rows in stages for row in rows}) != len(validation):
        raise ValueError("validation 阶段存在重复或遗漏")
    return [{"stage": index + 1, "end_round": round_number, "rows": rows,
             "row_count": len(rows),
             "row_ids_sha256": hashlib.sha256("\n".join(sorted(row["id"] for row in rows)).encode()).hexdigest()}
            for index, (round_number, rows) in enumerate(zip(STAGE_END_ROUNDS, stages))]


def reference_metric(task: str, baseline: float) -> float:
    """给本地演示固定可复现的参考目标；它不是赛事保密的参考值。"""
    return baseline + max(.001, .1 * (1 - baseline)) if task == "A" else baseline - max(.001, baseline * .1)


def stage_gain(task: str, baseline: float, measured: float, reference: float) -> float:
    """按组委会公式计算单个阶段的原始 G，保留负值和大于 1 的值。"""
    denominator = reference - baseline if task == "A" else baseline - reference
    if denominator <= 0:
        raise ValueError("本地参考指标必须优于静态基线")
    return ((measured - baseline) if task == "A" else (baseline - measured)) / denominator


def drift_stages(task: str, baseline_values: list[float]) -> set[int]:
    """只从冻结阶段的基线表现标注本地漂移事件，不查看候选结果。"""
    return {index + 1 for index in range(1, len(baseline_values))
            if (baseline_values[index] < baseline_values[index - 1] * .9 if task == "A" else
                baseline_values[index] > baseline_values[index - 1] / .9)}


def score_task(task: str, stages: list[dict], final_values: list[float]) -> dict:
    """计算一个任务的四个阶段分项；final_values 要在对应旧阶段原行上重测。"""
    if len(stages) != len(final_values) or not stages:
        raise ValueError("最终模型必须在每个阶段的相同行上重测")
    raw_gains = [stage["gain"] for stage in stages]
    stream = 15 * _clip(sum(raw_gains) / len(raw_gains))
    worst = 5 * _clip(min(raw_gains))
    drift_indices = [index for index, stage in enumerate(stages) if stage["drift_event"]]
    recovery_events = []
    for offset, start in enumerate(drift_indices):
        before = stages[start - 1]["selected_metric"]
        stop = drift_indices[offset + 1] if offset + 1 < len(drift_indices) else len(stages)
        recovered = next((index - start + 1 for index in range(start, stop)
                          if (stages[index]["selected_metric"] >= before * .9 if task == "A" else
                              stages[index]["selected_metric"] <= before / .9)), None)
        recovery_events.append({"stage": start + 1, "stages_to_recover": recovered,
                                "points": 5 / recovered if recovered else 0.0})
    recovery = (sum(item["points"] for item in recovery_events) / len(recovery_events)
                if recovery_events else 5.0)
    retention = []
    for stage, final in zip(stages[:-1], final_values[:-1]):
        old = stage["selected_metric"]
        denominator = old if task == "A" else final
        ratio = 1.0 if denominator == 0 else (final / old if task == "A" else old / final)
        retention.append({"stage": stage["stage"], "ratio": ratio,
                          "points": 5 * _clip(ratio / .95)})
    stability = sum(item["points"] for item in retention) / len(retention) if retention else 5.0
    return {"task": task, "raw_mean_gain": sum(raw_gains) / len(raw_gains),
            "worst_gain": min(raw_gains), "stream_points": stream,
            "worst_points": worst, "recovery_points": recovery,
            "stability_points": stability, "recovery_events": recovery_events,
            "old_stage_retention": retention}


def score_objective(tasks: list[dict], *, cpu_core_seconds: float | None = None,
                    gpu_seconds: float = 0.0, settled_tokens: int = 0,
                    released_labels: int = 0,
                    competitor_efficiencies: list[float] | None = None) -> dict:
    """三任务等权合成；缺失真实 CPU 计量或同行效率时不臆造资源排名分。"""
    if {item["task"] for item in tasks} != {"A", "B", "C"}:
        raise ValueError("客观评分须同时具备 A/B/C 三包")
    components = {name: sum(item[name] for item in tasks) / 3 for name in
                  ("stream_points", "worst_points", "recovery_points", "stability_points")}
    benefit_mean = sum(item["raw_mean_gain"] for item in tasks) / 3
    benefit = 0.0 if abs(benefit_mean) <= 1e-12 else max(0.0, benefit_mean)
    cost = (cpu_core_seconds / 3600 + gpu_seconds / 3600 +
            settled_tokens / 1_000_000 + released_labels / 1000) if cpu_core_seconds is not None else None
    efficiency = benefit / cost if cost is not None and cost > 0 else None
    resource_points = None
    rank = None
    if efficiency is not None and competitor_efficiencies is not None:
        if benefit == 0:
            resource_points = 0
        elif not competitor_efficiencies:
            resource_points, rank = 5, 1.0
        else:
            competitors_above = sum(value > efficiency for value in competitor_efficiencies)
            competitors_equal = sum(value == efficiency for value in competitor_efficiencies)
            rank = 1 + competitors_above + competitors_equal / 2
            resource_points = max(1, 5 - math.floor(5 * (rank - 1) / len(competitor_efficiencies)))
    subtotal = sum(components.values())
    return {"stage_components": components, "stage_subtotal_30": subtotal,
            "raw_mean_gain_all_tasks": benefit_mean, "resource_benefit": benefit,
            "resource_cost": cost, "raw_efficiency": efficiency,
            "resource_rank": rank, "resource_points": resource_points,
            "objective_total_35": subtotal + resource_points if resource_points is not None else None}


def _clip(value: float) -> float:
    """评分细则中的 clip(x)，仅在指定分项汇总后使用。"""
    return max(0.0, min(1.0, value))
