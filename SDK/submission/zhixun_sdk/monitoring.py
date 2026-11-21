"""计算更新前监督性能和逐特征 K-S 输入变化，只提供决策证据。"""

from __future__ import annotations

from collections import Counter
import hashlib
import math

import numpy as np
from scipy.stats import ks_2samp

from .industrial import FeatureCache, original_modules


def recent_reference_rows(training_rows: list[dict], first_seen: dict[str, int],
                          round_index: int, fallback_rows: list[dict]) -> tuple[list[dict], str]:
    """选最近两个已到达批次作 K-S 参考；尚无历史新批时使用 selection。"""
    # 可比较的历史轮次只包含上一轮之前到达且获准监测的训练角色样本。
    available_rounds = sorted({first_seen.get(row["id"], 0) for row in training_rows
                               if 0 < first_seen.get(row["id"], 0) < round_index})
    if not available_rounds:
        return fallback_rows, "selection"
    reference_rounds = set(available_rounds[-2:])
    return ([row for row in training_rows if first_seen.get(row["id"]) in reference_rounds],
            "recent_arrivals")


def supervised_window_rows(training_rows: list[dict], first_seen: dict[str, int],
                           round_index: int, parent_start_round: int) -> list[dict]:
    """合并当前父模型上线后最近三个已到达批次，供有标签的性能判断。"""
    # 只取当前父模型上线后首次到达的训练角色行；首轮新批也在窗口内。
    available_rounds = sorted({first_seen.get(row["id"], 0) for row in training_rows
                               if parent_start_round < first_seen.get(row["id"], 0) <= round_index})
    selected_rounds = set(available_rounds[-3:])
    return [row for row in training_rows if first_seen.get(row["id"]) in selected_rounds]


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


def ks_drift(task_id: str, reference: list[dict], current: list[dict],
             feature_cache: FeatureCache | None = None) -> dict:
    """复用旧版 Alibi 思路：逐特征双样本 K-S、Bonferroni 和实际幅度线。"""
    result = {"status": "insufficient", "reference_rows": len(reference),
              "current_rows": len(current), "feature_count": None,
              "drifted_features": 0, "drifted_fraction": None, "is_drift": None}
    if len(reference) < 20 or len(current) < 20:
        return result
    reference, current = _limited(reference), _limited(current)
    if feature_cache is None:
        _, data_module = original_modules(task_id)
        reference_features = [data_module.flatten(row["inputs"])[1] for row in reference]
        current_features = [data_module.flatten(row["inputs"])[1] for row in current]
    else:
        reference_features = [feature_cache.values(task_id, row) for row in reference]
        current_features = [feature_cache.values(task_id, row) for row in current]
    old = np.asarray(reference_features, dtype=np.float64)
    new = np.asarray(current_features, dtype=np.float64)
    if old.shape[1] != new.shape[1]:
        raise ValueError("K-S 输入维数变化")
    threshold = 0.05 / old.shape[1]
    flagged = []
    for index in range(old.shape[1]):
        test = ks_2samp(old[:, index], new[:, index], method="asymp")
        if test.pvalue < threshold and test.statistic >= 0.10:
            flagged.append(index)
    result.update(status="tested", reference_sampled=len(reference), current_sampled=len(current),
                  p_threshold=threshold, min_distance=0.10, feature_count=old.shape[1],
                  drifted_features=len(flagged), drifted_fraction=len(flagged) / old.shape[1],
                  drifted_indices=flagged, is_drift=bool(flagged))
    return result


def evidence(task_id: str, new_rows: list[dict], reference_rows: list[dict],
             selection_rows: list[dict], parent_checkpoint, classes: list[str], predictor,
             feature_cache: FeatureCache | None = None,
             reference_source: str = "selection",
             performance_rows: list[dict] | None = None) -> dict:
    """用更新前父模型形成可交给 Strategy 的非 gate 证据。

    ``new_rows`` 是本轮新到的监测行；``reference_rows`` 供 K-S 比较；
    ``selection_rows`` 供监督性能参考；``performance_rows`` 合并同一父模型下的近期新行。
    ``predictor`` 只对输入特征预测。返回监督退化级别、K-S 报警和两侧指标，不读取 gate。
    """
    performance_rows = new_rows if performance_rows is None else performance_rows
    selection_metrics = (metrics(selection_rows,
                                 predictor(task_id, parent_checkpoint, selection_rows, feature_cache), task_id, classes)
                         if selection_rows else None)
    # 同一次预测供本批指标和跨批监督判断复用，避免重复调用工业模型。
    performance_outputs = (predictor(task_id, parent_checkpoint, performance_rows, feature_cache)
                           if performance_rows else [])
    output_by_id = {row["id"]: output for row, output in zip(performance_rows, performance_outputs)}
    new_batch_metrics = (metrics(new_rows, [output_by_id[row["id"]] for row in new_rows], task_id, classes)
                         if new_rows else None)
    performance_metrics = (metrics(performance_rows, performance_outputs, task_id, classes)
                           if performance_rows else None)
    input_drift = ks_drift(task_id, reference_rows, new_rows, feature_cache)
    input_drift["reference_source"] = reference_source
    if not performance_rows or selection_metrics is None:
        supervised_signal = {"level": "insufficient", "drop": None}
    elif task_id == "A":
        class_support = performance_metrics["class_support"]
        enough_labels = len(class_support) >= 2 and min(class_support.values()) >= 10
        present_classes = list(class_support)
        selection_f1 = sum(selection_metrics["class_f1"][label] for label in present_classes) / len(present_classes)
        window_f1 = sum(performance_metrics["class_f1"][label] for label in present_classes) / len(present_classes)
        performance_drop = selection_f1 - window_f1
        supervised_signal = {"level": ("insufficient" if not enough_labels else "drift" if performance_drop >= .03
                                       else "warning" if performance_drop >= .02 else "safe"),
                             "drop": performance_drop, "severe": performance_drop >= .10}
    else:
        enough_labels = len(performance_rows) >= 20
        selection_rmse = selection_metrics["rmse"]
        window_rmse = performance_metrics["rmse"]
        performance_drop = window_rmse - selection_rmse
        supervised_signal = {"level": ("insufficient" if not enough_labels else "drift"
                                       if window_rmse >= max(selection_rmse * 1.10, selection_rmse + 1)
                                       else "warning" if window_rmse >= max(selection_rmse * 1.05, selection_rmse + .5)
                                       else "safe"),
                             "drop": performance_drop,
                             "severe": window_rmse >= max(selection_rmse * 1.30, selection_rmse + 2)}
    return {"new_rows": len(new_rows), "reference_metric": selection_metrics,
            "current_metric": new_batch_metrics, "supervised_rows": len(performance_rows),
            "supervised_metric": performance_metrics, "supervised": supervised_signal,
            "input_ks": input_drift, "group_metadata_available": False}

