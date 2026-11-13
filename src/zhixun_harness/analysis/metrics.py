"""用公开标签独立计算模型指标，并检查预测输出是否符合任务协议。"""

from collections import Counter
import math


def calculate(rows, outputs, spec):
    """按任务计算预测指标，返回供 Verifier 使用的指标字典。

    ``rows`` 与 ``outputs`` 必须按调用顺序逐行对应。A 检查六类分数，
    计算 Macro-F1 和准确率；B/C 检查非负、有限的 RUL 预测值，计算
    RMSE 和 MAE，单位由 ``spec`` 指定。输入行数或预测格式不符时直接报错。
    """
    if len(rows) != len(outputs):
        raise ValueError("prediction count mismatch")
    if spec["task"] == "classification":
        classes = spec["classes"]
        actual, predicted = [], []
        for row, output in zip(rows, outputs):
            scores = output.get("outputs")
            if not isinstance(scores, list) or [item.get("label") for item in scores] != classes:
                raise ValueError("classification output labels differ from task classes")
            values = [item.get("score") for item in scores]
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) or
                   not math.isfinite(value) or value < 0 or value > 1 for value in values):
                raise ValueError("invalid classification score")
            actual.append(row["answer"])
            predicted.append(classes[max(range(len(classes)), key=lambda i: values[i])])
        f1 = {}
        for label in classes:
            tp = sum(a == label and p == label for a, p in zip(actual, predicted))
            support = sum(a == label for a in actual)
            predicted_count = sum(p == label for p in predicted)
            f1[label] = 2 * tp / (support + predicted_count) if support + predicted_count else 0.0
        return {"rows": len(rows), "macro_f1": sum(f1.values()) / len(classes),
                "accuracy": sum(a == p for a, p in zip(actual, predicted)) / len(rows),
                "class_f1": f1, "class_support": dict(Counter(actual))}
    errors = []
    for row, output in zip(rows, outputs):
        value = output.get("outputs")
        if not isinstance(value, dict) or set(value) != {"value"}:
            raise ValueError("regression output must contain only value")
        prediction = value["value"]
        if isinstance(prediction, bool) or not isinstance(prediction, (int, float)) or not math.isfinite(prediction) or prediction < 0:
            raise ValueError("invalid nonnegative regression prediction")
        errors.append(prediction - row["answer"])
    return {"rows": len(rows), "rmse": math.sqrt(sum(error * error for error in errors) / len(errors)),
            "mae": sum(abs(error) for error in errors) / len(errors), "unit": spec["unit"]}
