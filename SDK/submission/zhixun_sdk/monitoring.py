"""计算更新前监督性能和逐特征 K-S 输入变化，只提供决策证据。"""

from __future__ import annotations

from collections import Counter
import hashlib
import math

import numpy as np
from scipy.stats import ks_2samp

from .industrial import original_modules


def metrics(rows: list[dict], outputs: list[dict], task_id: str, classes: list[str]) -> dict:
    """A 返回 Macro-F1/准确率；B/C 返回原单位 RMSE/MAE。"""
    if not rows or len(rows) != len(outputs):
        raise ValueError("指标计算的行数或预测数不一致")
    if task_id == "A":
        actual = [row["answer"] for row in rows]
        predicted = []
        for output in outputs:
            scores = output["outputs"]
            if [item["label"] for item in scores] != classes:
                raise ValueError("A 输出标签顺序与父模型不一致")
            predicted.append(max(scores, key=lambda item: item["score"])["label"])
        by_class = {}
        for label in classes:
            support = sum(item == label for item in actual)
            count = sum(item == label for item in predicted)
            true_positive = sum(a == label and p == label for a, p in zip(actual, predicted))
            by_class[label] = 2 * true_positive / (support + count) if support + count else 0.0
        return {"macro_f1": sum(by_class.values()) / len(classes),
                "accuracy": sum(a == p for a, p in zip(actual, predicted)) / len(rows),
                "class_f1": by_class, "class_support": dict(Counter(actual))}
    errors = [output["outputs"]["value"] - row["answer"] for row, output in zip(rows, outputs)]
    return {"rmse": math.sqrt(sum(value * value for value in errors) / len(errors)),
            "mae": sum(abs(value) for value in errors) / len(errors)}


def _limited(rows: list[dict], limit: int = 2048) -> list[dict]:
    """按 ID 稳定限量，避免累计数据令 K-S 成本持续增大。"""
    if len(rows) <= limit:
        return rows
    return sorted(rows, key=lambda row: hashlib.sha256(row["id"].encode()).digest())[:limit]


def ks_drift(task_id: str, reference: list[dict], current: list[dict]) -> dict:
    """复用旧版 Alibi 思路：逐特征双样本 K-S、Bonferroni 和实际幅度线。"""
    result = {"status": "insufficient", "reference_rows": len(reference),
              "current_rows": len(current), "drifted_features": 0, "is_drift": None}
    if len(reference) < 20 or len(current) < 20:
        return result
    _, data = original_modules(task_id)
    reference, current = _limited(reference), _limited(current)
    old = np.asarray([data.flatten(row["inputs"])[1] for row in reference], dtype=np.float64)
    new = np.asarray([data.flatten(row["inputs"])[1] for row in current], dtype=np.float64)
    if old.shape[1] != new.shape[1]:
        raise ValueError("K-S 输入维数变化")
    threshold = 0.05 / old.shape[1]
    flagged = []
    for index in range(old.shape[1]):
        test = ks_2samp(old[:, index], new[:, index], method="asymp")
        if test.pvalue < threshold and test.statistic >= 0.10:
            flagged.append(index)
    result.update(status="tested", reference_sampled=len(reference), current_sampled=len(current),
                  p_threshold=threshold, min_distance=0.10, drifted_features=len(flagged),
                  drifted_indices=flagged, is_drift=bool(flagged))
    return result


def evidence(task_id: str, new_rows: list[dict], reference_rows: list[dict],
             selection_rows: list[dict], parent_checkpoint, classes: list[str], predictor) -> dict:
    """用更新前父模型形成可交给 Strategy 的非 gate 证据。

    ``new_rows`` 是本轮新到的监测行；``reference_rows`` 供 K-S 比较；
    ``selection_rows`` 供监督性能参考。``predictor`` 只对输入特征预测。
    返回监督退化级别、K-S 报警和两侧指标，不读取 gate。
    """
    selection_metrics = metrics(selection_rows,
                                predictor(task_id, parent_checkpoint, selection_rows), task_id, classes)
    new_batch_metrics = (metrics(new_rows, predictor(task_id, parent_checkpoint, new_rows), task_id, classes)
                         if new_rows else None)
    input_drift = ks_drift(task_id, reference_rows, new_rows)
    if not new_rows:
        supervised_signal = {"level": "insufficient", "drop": None}
    elif task_id == "A":
        class_support = new_batch_metrics["class_support"]
        enough_labels = len(class_support) >= 2 and min(class_support.values()) >= 10
        present_classes = list(class_support)
        selection_f1 = sum(selection_metrics["class_f1"][label] for label in present_classes) / len(present_classes)
        new_batch_f1 = sum(new_batch_metrics["class_f1"][label] for label in present_classes) / len(present_classes)
        performance_drop = selection_f1 - new_batch_f1
        supervised_signal = {"level": ("insufficient" if not enough_labels else "drift" if performance_drop >= .03
                                       else "warning" if performance_drop >= .02 else "safe"),
                             "drop": performance_drop, "severe": performance_drop >= .10}
    else:
        enough_labels = len(new_rows) >= 20
        selection_rmse = selection_metrics["rmse"]
        new_batch_rmse = new_batch_metrics["rmse"]
        performance_drop = new_batch_rmse - selection_rmse
        supervised_signal = {"level": ("insufficient" if not enough_labels else "drift"
                                       if new_batch_rmse >= max(selection_rmse * 1.10, selection_rmse + 1)
                                       else "warning" if new_batch_rmse >= max(selection_rmse * 1.05, selection_rmse + .5)
                                       else "safe"),
                             "drop": performance_drop,
                             "severe": new_batch_rmse >= max(selection_rmse * 1.30, selection_rmse + 2)}
    return {"new_rows": len(new_rows), "reference_metric": selection_metrics,
            "current_metric": new_batch_metrics, "supervised": supervised_signal,
            "input_ks": input_drift, "group_metadata_available": False}

