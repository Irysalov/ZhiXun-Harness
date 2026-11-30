"""仅分析已公开的监测行；结果是训练师的证据，不直接触发训练。"""

from __future__ import annotations

from collections import Counter, defaultdict
import re

import numpy as np

from .industrial import FeatureCache, load_model


def _js_divergence(old_counts: dict, new_counts: dict, labels: list[str]) -> float | None:
    """计算类别比例的 Jensen-Shannon 散度，单位 bit，范围 0..1。"""
    old_total, new_total = sum(old_counts.values()), sum(new_counts.values())
    if old_total == 0 or new_total == 0:
        return None
    old = np.asarray([old_counts.get(label, 0) / old_total for label in labels])
    new = np.asarray([new_counts.get(label, 0) / new_total for label in labels])
    middle = (old + new) / 2
    def kl(left, right):
        """跳过零概率项，避免对不存在的类别取对数。"""
        present = left > 0
        return float(np.sum(left[present] * np.log2(left[present] / right[present])))
    return (kl(old, middle) + kl(new, middle)) / 2


def _classification_analysis(rows: list[dict], history_rows: list[dict],
                             outputs: list[dict], classes: list[str],
                             checkpoint, cache: FeatureCache) -> dict:
    """输出类别比例、混淆矩阵与同类中心偏移；各项只读公开标签。"""
    old_counts = Counter(row["answer"] for row in history_rows)  # 历史只含可见监测行。
    new_counts = Counter(row["answer"] for row in rows)  # 当前只含本轮监测行。
    distribution = {
        "status": "tested" if history_rows and rows else "insufficient",
        "method": "Jensen-Shannon divergence of visible class proportions; 0 means same mix, 1 means disjoint mix",
        "sample_scope": "previous visible monitor rows versus current monitor rows; no gate or hidden rows",
        "reference_counts": dict(old_counts), "current_counts": dict(new_counts),
        "js_divergence_bits": _js_divergence(old_counts, new_counts, classes),
    }
    confusion = {label: {guess: 0 for guess in classes} for label in classes}
    for row, output in zip(rows, outputs):
        guess = max(output["outputs"], key=lambda item: item["score"])["label"]
        confusion[row["answer"]][guess] += 1
    by_class = {}
    for label in classes:
        correct = confusion[label][label]
        support = sum(confusion[label].values())
        predicted = sum(confusion[truth][label] for truth in classes)
        by_class[label] = {"support": support,
                           "precision": correct / predicted if predicted else None,
                           "recall": correct / support if support else None,
                           "f1": 2 * correct / (support + predicted) if support + predicted else None}
    mistakes = sorted(({"actual": truth, "predicted": guess, "rows": count}
                       for truth in classes for guess, count in confusion[truth].items()
                       if truth != guess and count), key=lambda item: -item["rows"])[:6]
    confusion_result = {
        "status": "tested" if rows else "insufficient",
        "method": "current parent prediction; matrix rows are true gas and columns are predicted gas",
        "sample_scope": "current monitor rows only; no gate or hidden rows",
        "matrix": confusion, "class_metrics": by_class, "largest_confusions": mistakes,
    }
    model = load_model("A", str(checkpoint))
    shifts = {}
    for label in classes:
        old_class = [row for row in history_rows if row["answer"] == label]
        new_class = [row for row in rows if row["answer"] == label]
        if min(len(old_class), len(new_class)) < 5:
            shifts[label] = {"status": "insufficient", "reference_rows": len(old_class),
                             "current_rows": len(new_class)}
            continue
        old_features = np.asarray([cache.values("A", row) for row in old_class], dtype=np.float64)
        new_features = np.asarray([cache.values("A", row) for row in new_class], dtype=np.float64)
        center_shift = (new_features.mean(axis=0) - old_features.mean(axis=0)) / model.scale
        top = np.argsort(np.abs(center_shift))[-5:][::-1]
        shifts[label] = {"status": "tested", "reference_rows": len(old_class),
                         "current_rows": len(new_class),
                         "rms_shift_parent_std": float(np.sqrt(np.mean(center_shift ** 2))),
                         "largest_feature_shifts": [
                             {"feature_index_1_based": int(index + 1),
                              "signed_parent_std": float(center_shift[index])} for index in top]}
    geometry = {"status": ("tested" if any(item.get("status") == "tested"
                                            for item in shifts.values()) else "insufficient"),
                "method": "same-class feature-center difference divided by parent checkpoint training std",
                "sample_scope": "previous visible monitor rows versus current monitor rows",
                "interpretation": "larger RMS means a larger within-class location shift; small classes are not scored",
                "by_class": shifts}
    return {"class_distribution": distribution, "confusion_matrix": confusion_result,
            "class_geometry": geometry}


def _regression_analysis(task_id: str, rows: list[dict], outputs: list[dict]) -> dict:
    """按当前可见标签汇总残差方向及可识别设备组的误差。"""
    if not rows:
        result = {"prediction_errors": {"status": "insufficient"}}
        if task_id == "C":
            result["life_range_errors"] = {"status": "insufficient", "rows": 0}
        return result
    errors = np.asarray([output["outputs"]["value"] - row["answer"]
                         for row, output in zip(rows, outputs)], dtype=np.float64)
    group_pattern = (r"^xjtu_(Bearing\d+_\d+)_s" if task_id == "B" else
                     r"^(fd\d+)_train_u(\d+)_c")
    grouped = defaultdict(list)
    for index, row in enumerate(rows):
        match = re.match(group_pattern, row["id"])
        if match:
            group_id = ":".join(match.groups())
            grouped[group_id].append(float(errors[index]))
    group_metrics = {key: {"rows": len(values),
                           "mae": float(np.mean(np.abs(values))),
                           "rmse": float(np.sqrt(np.mean(np.square(values))))}
                     for key, values in grouped.items() if len(values) >= 5}
    worst_groups = dict(sorted(group_metrics.items(),
                               key=lambda item: item[1]["rmse"], reverse=True)[:8])
    unit = "minutes" if task_id == "B" else "cycles"
    result = {"prediction_errors": {
        "status": "tested", "method": "parent prediction minus true remaining life on current visible monitor rows",
        "sample_scope": "current monitor rows only; no gate or hidden rows",
        "unit": unit, "signed_bias": float(np.mean(errors)),
        "absolute_error_median": float(np.median(np.abs(errors))),
        "absolute_error_p90": float(np.percentile(np.abs(errors), 90)),
        "eligible_group_count": len(group_metrics), "worst_group_metrics": worst_groups,
        "group_note": "only the eight highest-RMSE groups with visible IDs and at least five rows are shown"}}
    if task_id == "C":
        result["life_range_errors"] = _c_life_range_analysis(rows, outputs, errors)
    return result


def _c_life_range_analysis(rows: list[dict], outputs: list[dict],
                           errors: np.ndarray) -> dict:
    """按真实剩余寿命和可见设备编号汇总 C 的偏差，只提供诊断证据。"""
    true_life = np.asarray([row["answer"] for row in rows], dtype=np.float64)
    predicted_life = np.asarray([output["outputs"]["value"] for output in outputs],
                                dtype=np.float64)
    life_ranges = {"high_rul": true_life >= 150, "low_rul": true_life < 60}
    by_range = {}
    for name, selected in life_ranges.items():
        count = int(selected.sum())
        by_range[name] = {"status": "tested" if count >= 20 else "insufficient",
                          "rows": count}
        if count >= 20:
            by_range[name].update({
                "mean_true_rul": float(true_life[selected].mean()),
                "mean_predicted_rul": float(predicted_life[selected].mean()),
                "signed_bias_pred_minus_true": float(errors[selected].mean()),
                "rmse": float(np.sqrt(np.mean(np.square(errors[selected])))),
                "underestimate_fraction": float(np.mean(errors[selected] < 0)),
                "overestimate_fraction": float(np.mean(errors[selected] > 0)),
            })

    # 设备编号只用于已公开监测行的误差归因，预测入口仍只接收单行特征。
    high_device_errors = defaultdict(list)
    for row, error, high in zip(rows, errors, life_ranges["high_rul"]):
        match = re.match(r"^(fd\d+)_train_u(\d+)_c", row["id"])
        if high and match:
            high_device_errors[":".join(match.groups())].append(float(error))
    device_biases = sorted(({"device": device, "rows": len(values),
                             "signed_bias_pred_minus_true": float(np.mean(values))}
                            for device, values in high_device_errors.items() if len(values) >= 20),
                           key=lambda item: item["signed_bias_pred_minus_true"])
    return {
        "status": "tested" if any(item["status"] == "tested" for item in by_range.values())
                  else "insufficient",
        "method": "parent prediction minus true RUL; high: true RUL >= 150, low: true RUL < 60",
        "sample_scope": "current labeled monitor rows only; no gate or hidden rows",
        "unit": "cycles", "minimum_rows_per_range_or_device": 20,
        "high_rul": by_range["high_rul"], "low_rul": by_range["low_rul"],
        "high_rul_device_summary": {
            "eligible_devices": len(device_biases),
            "highest_signed_bias_device": device_biases[-1] if device_biases else None,
            "lowest_signed_bias_devices": device_biases[:3],
        },
    }


def _normalization_analysis(task_id: str, rows: list[dict], checkpoint,
                            cache: FeatureCache) -> dict:
    """只用本轮监测行量化父检查点归一化后的偏移与特征裁剪。"""
    if not rows:
        return {"status": "insufficient", "sample_scope": "current monitor rows only"}
    model = load_model(task_id, str(checkpoint))
    features = np.asarray([cache.values(task_id, row) for row in rows], dtype=np.float64)
    standardized = (features - model.mean) / model.scale
    clip_fraction = np.mean(np.abs(standardized) > 10, axis=0)
    strongest = np.argsort(clip_fraction)[-5:][::-1]
    return {
        "status": "tested",
        "method": "current monitor inputs compared with the parent checkpoint mean/std before clipping",
        "sample_scope": "current monitor rows only; no gate or hidden rows",
        "feature_value_clip_fraction": float(np.mean(np.abs(standardized) > 10)),
        "row_any_clip_fraction": float(np.mean(np.any(np.abs(standardized) > 10, axis=1))),
        "feature_value_over_three_std_fraction": float(np.mean(np.abs(standardized) > 3)),
        "highest_clip_features": [
            {"feature": model.meta["paths"][index], "clip_fraction": float(clip_fraction[index])}
            for index in strongest if clip_fraction[index] > 0],
    }


def analyze_visible_data(task_id: str, rows: list[dict], history_rows: list[dict],
                         outputs: list[dict], classes: list[str], checkpoint,
                         cache: FeatureCache | None) -> dict:
    """按 A 分类或 B/C 回归选择分析器，输入均来自本轮合法监测角色。"""
    if len(rows) != len(outputs):
        raise ValueError("分析工具的监测行与预测结果数不一致")
    active_cache = cache or FeatureCache(load_model(task_id, str(checkpoint)).meta["paths"])
    result = (_classification_analysis(rows, history_rows, outputs, classes, checkpoint, active_cache)
              if task_id == "A" else _regression_analysis(task_id, rows, outputs))
    result["normalization_diagnostics"] = _normalization_analysis(
        task_id, rows, checkpoint, active_cache)
    return result
