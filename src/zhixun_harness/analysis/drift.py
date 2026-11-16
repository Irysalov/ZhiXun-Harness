"""从父模型更新前预测形成当前批次的非 gate 性能与输入变化证据。"""

from collections import Counter
import math

from zhixun_harness.analysis.metrics import calculate
from zhixun_harness.analysis.ks_drift import detect_ks_drift
from zhixun_harness.data.audit import group_key


def _numbers(value):
    """按固定键顺序展开模型输入中的数值特征。"""
    if isinstance(value, dict):
        for key in sorted(value):
            yield from _numbers(value[key])
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item)
    else:
        yield float(value)


def _mean_shift(reference_rows, current_rows):
    """返回当前均值相对参考标准差的平均变化量，仅作诊断证据。"""
    if not current_rows:
        return None
    reference = [tuple(_numbers(row["inputs"])) for row in reference_rows]
    current = [tuple(_numbers(row["inputs"])) for row in current_rows]
    dimension = len(reference[0])
    if any(len(item) != dimension for item in reference + current):
        raise ValueError("drift feature dimensions differ")
    shifts = []
    for index in range(dimension):
        values = [item[index] for item in reference]
        old_mean = sum(values) / len(values)
        new_mean = sum(item[index] for item in current) / len(current)
        variance = sum((value - old_mean) ** 2 for value in values) / len(values)
        scale = max(math.sqrt(variance), 1e-6)
        shifts.append(abs(new_mean - old_mean) / scale)
    return sum(shifts) / dimension


def round_evidence(spec, reference_rows, new_rows, outputs, selection_metrics, *,
                   monitor_rows=None, input_drift_enabled=True, ks_min_distance=0.0):
    """汇总本轮新增样本的监督指标、覆盖情况及输入均值变化。

    ``selection_metrics`` 来自原模型在非 gate 公开验证部分的预测。
    返回值不含 gate 样本或 gate 指标；没有新增样本时不计算监督指标。
    ``monitor_rows`` 为当前父模型尚未训练过的已到达 train 角色样本。
    """
    if monitor_rows is None:
        monitor_rows = new_rows
    groups = sorted({group_key(row, spec["task_id"]) for row in new_rows})
    classes = dict(Counter(row["answer"] for row in new_rows)) if spec["task_id"] == "A" else None
    if input_drift_enabled:
        window_ks = detect_ks_drift(reference_rows, monitor_rows, spec,
                                    min_distance=ks_min_distance)
        batch_ks = (window_ks if len(monitor_rows) == len(new_rows) else
                    detect_ks_drift(reference_rows, new_rows, spec,
                                    min_distance=ks_min_distance))
    else:
        # 消融时保留明确的“已关闭”状态，避免误当成样本不足或未漂移。
        window_ks = {"status": "disabled", "is_drift": None,
                     "reference_rows": len(reference_rows), "monitor_rows": len(monitor_rows),
                     "drifted_feature_indices": []}
        batch_ks = {**window_ks, "monitor_rows": len(new_rows)}
    return {"task_id": spec["task_id"], "new_rows": len(new_rows), "groups": groups,
            "class_support": classes, "selection_reference": selection_metrics[spec["metric"]],
            "selection_class_f1": selection_metrics.get("class_f1"),
            "current_metrics": calculate(new_rows, outputs, spec) if new_rows else None,
            "mean_feature_shift": (_mean_shift(reference_rows, new_rows)
                                   if input_drift_enabled else None),
            "ks_drift": window_ks, "batch_ks_drift": batch_ks}
