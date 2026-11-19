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
    """只向策略返回新行与 selection 的证据，不读取 gate。"""
    reference = metrics(selection_rows, predictor(task_id, parent_checkpoint, selection_rows), task_id, classes)
    current = (metrics(new_rows, predictor(task_id, parent_checkpoint, new_rows), task_id, classes)
               if new_rows else None)
    drift = ks_drift(task_id, reference_rows, new_rows)
    if not new_rows:
        supervised = {"level": "insufficient", "drop": None}
    elif task_id == "A":
        support = current["class_support"]
        enough = len(support) >= 2 and min(support.values()) >= 10
        present = list(support)
        baseline = sum(reference["class_f1"][label] for label in present) / len(present)
        observed = sum(current["class_f1"][label] for label in present) / len(present)
        drop = baseline - observed
        supervised = {"level": ("insufficient" if not enough else "drift" if drop >= .03
                                else "warning" if drop >= .02 else "safe"),
                      "drop": drop, "severe": drop >= .10}
    else:
        enough = len(new_rows) >= 20
        baseline, observed = reference["rmse"], current["rmse"]
        drop = observed - baseline
        supervised = {"level": ("insufficient" if not enough else "drift" if observed >= max(baseline * 1.10, baseline + 1)
                                else "warning" if observed >= max(baseline * 1.05, baseline + .5) else "safe"),
                      "drop": drop, "severe": observed >= max(baseline * 1.30, baseline + 2)}
    return {"new_rows": len(new_rows), "reference_metric": reference,
            "current_metric": current, "supervised": supervised,
            "input_ks": drift, "group_metadata_available": False}

