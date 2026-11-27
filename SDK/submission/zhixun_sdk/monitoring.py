"""计算更新前监督性能和逐特征 K-S 输入变化，只提供决策证据。"""

from __future__ import annotations

from collections import Counter
import hashlib
import math
import os

import numpy as np
from scipy.stats import ks_2samp

from .analysis_tools import analyze_visible_data
from .industrial import FeatureCache, original_modules


PERFORMANCE_HISTORY_MODES = ("recent", "all")
DEFAULT_PERFORMANCE_HISTORY_MAX_BATCHES = 3
TRAIN_TRIGGER_POLICIES = ("model", "performance-drift")


def training_permission(round_evidence: dict, policy: str) -> dict:
    """判断程序是否允许执行模型提出的训练方案。

    model 保留模型自主决定；performance-drift 要求本轮监测 RMSE/F1
    相对当前父模型上线后的历史监测池达到现有 drift 阈值。
    无可比历史时先积累批次，不读取 gate 或封存评分。
    """
    if policy not in TRAIN_TRIGGER_POLICIES:
        raise ValueError(f"训练触发策略只能是 {TRAIN_TRIGGER_POLICIES}")
    supervised_level = round_evidence["supervised"]["level"]  # 本轮监督性能的现有分级。
    allowed = policy == "model" or supervised_level == "drift"  # 硬门槛只限制 Train，不强迫模型训练。
    return {"policy": policy, "allowed": allowed,
            "supervised_level": supervised_level,
            "reference_rows": round_evidence["reference_rows"],
            "current_rows": round_evidence["new_rows"]}


def performance_history_settings() -> tuple[str, int]:
    """读取本轮历史性能池的选择方式；recent 的批次数上限默认是三批。"""
    history_mode = os.environ.get("ZHIXUN_PERFORMANCE_HISTORY_MODE", "recent")  # 本轮选近期历史还是全部历史。
    max_batches_text = os.environ.get("ZHIXUN_PERFORMANCE_HISTORY_MAX_BATCHES", "3")  # recent 可回看的批数上限。
    if history_mode not in PERFORMANCE_HISTORY_MODES:
        raise ValueError("历史性能池模式必须是 recent 或 all")
    try:
        max_batches = int(max_batches_text)
    except ValueError as error:
        raise ValueError("历史性能池最大批数必须是正整数") from error
    if max_batches < 1:
        raise ValueError("历史性能池最大批数必须是正整数")
    return history_mode, max_batches


def recent_reference_rows(training_rows: list[dict], first_seen: dict[str, int],
                          round_index: int) -> tuple[list[dict], str]:
    """选最近两个已到达的监测批次作 K-S 参考；首批没有历史参考。"""
    # 可比较的历史轮次只包含上一轮之前到达且获准监测的训练角色样本。
    available_rounds = sorted({first_seen.get(row["id"], 0) for row in training_rows
                               if 0 < first_seen.get(row["id"], 0) < round_index})
    if not available_rounds:
        return [], "no_history"
    reference_rounds = set(available_rounds[-2:])
    return ([row for row in training_rows if first_seen.get(row["id"]) in reference_rounds],
            "recent_arrivals")


def _enough_labels(rows: list[dict], task_id: str) -> bool:
    """检查一段监测行是否足以计算可比较的任务指标。"""
    if task_id == "A":
        class_counts = Counter(row["answer"] for row in rows)
        return sum(count >= 10 for count in class_counts.values()) >= 2
    return len(rows) >= 20


def available_monitoring_history(training_rows: list[dict], first_seen: dict[str, int],
                                 round_index: int, parent_start_round: int) -> list[dict]:
    """返回父模型上线后、本轮新批到达前的全部监测行，不读取 selection/gate。"""
    return [row for row in training_rows
            if parent_start_round < first_seen.get(row["id"], 0) < round_index]


def select_performance_history(available_rows: list[dict], first_seen: dict[str, int],
                               mode: str, max_batches: int) -> tuple[list[dict], dict]:
    """从全部可用历史中选本轮性能参照，并返回可审计的批次和行数。"""
    if mode not in PERFORMANCE_HISTORY_MODES or type(max_batches) is not int or max_batches < 1:
        raise ValueError("历史性能池选择参数非法")
    available_rounds = sorted({first_seen[row["id"]] for row in available_rows})  # 当前父模型上线后的全部既往批次。
    # n 是实际可用的既往批数；recent 只取其中最近的 min(n, max_batches) 批。
    selected_rounds = available_rounds if mode == "all" else available_rounds[-max_batches:]
    selected_round_set = set(selected_rounds)  # 用于从全部可用历史中快速定位本轮参照。
    selected_rows = [row for row in available_rows if first_seen[row["id"]] in selected_round_set]
    summary = {"mode": mode, "max_batches": max_batches,
               "available_rounds": available_rounds, "available_rows": len(available_rows),
               "selected_rounds": selected_rounds, "selected_rows": len(selected_rows)}
    return selected_rows, summary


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


def evidence(task_id: str, new_rows: list[dict], ks_reference_rows: list[dict],
             performance_reference_rows: list[dict], parent_checkpoint,
             classes: list[str], predictor,
             feature_cache: FeatureCache | None = None,
             ks_reference_source: str = "no_history") -> dict:
    """用更新前父模型形成可交给 Strategy 的非 gate 证据。

    ``new_rows`` 是本轮新到的监测行；``ks_reference_rows`` 供 K-S 比较；
    历史性能池仅含当前父模型上线后的既往监测行；当前性能只用本轮新行。
    ``predictor`` 只对输入特征预测。返回监督退化级别、K-S 报警和两侧指标，不读取 gate。
    """
    reference_outputs = (predictor(task_id, parent_checkpoint, performance_reference_rows, feature_cache)
                         if performance_reference_rows else [])
    reference_metrics = (metrics(performance_reference_rows, reference_outputs, task_id, classes)
                         if performance_reference_rows else None)
    new_outputs = (predictor(task_id, parent_checkpoint, new_rows, feature_cache) if new_rows else [])
    new_batch_metrics = metrics(new_rows, new_outputs, task_id, classes) if new_rows else None
    input_drift = ks_drift(task_id, ks_reference_rows, new_rows, feature_cache)
    input_drift["reference_source"] = ks_reference_source
    if not _enough_labels(new_rows, task_id):
        supervised_signal = {"level": "insufficient", "drop": None, "reason": "current_labels"}
    elif not performance_reference_rows:
        supervised_signal = {"level": "no_reference", "drop": None, "reason": "no_history"}
    elif not _enough_labels(performance_reference_rows, task_id):
        supervised_signal = {"level": "no_reference", "drop": None, "reason": "history_labels"}
    elif task_id == "A":
        # 只比较两侧都有至少十条真实标签的类别，避免批次类别构成改变制造虚假退化。
        comparable_classes = [label for label in classes
                              if min(reference_metrics["class_support"].get(label, 0),
                                     new_batch_metrics["class_support"].get(label, 0)) >= 10]
        if len(comparable_classes) < 2:
            supervised_signal = {"level": "no_reference", "drop": None, "reason": "class_overlap"}
        else:
            reference_f1 = sum(reference_metrics["class_f1"][label] for label in comparable_classes) / len(comparable_classes)
            current_f1 = sum(new_batch_metrics["class_f1"][label] for label in comparable_classes) / len(comparable_classes)
            performance_drop = reference_f1 - current_f1
            supervised_signal = {"level": ("drift" if performance_drop >= .03
                                           else "warning" if performance_drop >= .02 else "safe"),
                                 "drop": performance_drop, "severe": performance_drop >= .10,
                                 "compared_classes": comparable_classes,
                                 "reference_f1": reference_f1, "current_f1": current_f1}
    else:
        reference_rmse = reference_metrics["rmse"]
        window_rmse = new_batch_metrics["rmse"]
        performance_drop = window_rmse - reference_rmse
        supervised_signal = {"level": ("drift" if window_rmse >= max(reference_rmse * 1.10, reference_rmse + 1)
                                       else "warning" if window_rmse >= max(reference_rmse * 1.05, reference_rmse + .5)
                                       else "safe"),
                             "drop": performance_drop,
                             "severe": window_rmse >= max(reference_rmse * 1.30, reference_rmse + 2)}
    analysis_tools = analyze_visible_data(task_id, new_rows, ks_reference_rows, new_outputs,
                                          classes, parent_checkpoint, feature_cache)
    return {"new_rows": len(new_rows), "reference_rows": len(performance_reference_rows),
            "reference_metric": reference_metrics, "current_metric": new_batch_metrics,
            "supervised_rows": len(new_rows),
            "supervised_metric": new_batch_metrics, "supervised": supervised_signal,
            "input_ks": input_drift, "analysis_tools": analysis_tools,
            "group_metadata_available": False}

