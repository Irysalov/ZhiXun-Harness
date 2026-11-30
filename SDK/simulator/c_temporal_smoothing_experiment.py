"""检验 C 任务匿名逐行预测的因果平滑，实验代码不进入提交镜像。

连续性规则只用模拟平台已下发的训练行标定。封存发动机仅在规则
固定后用于评分；额外打乱预测顺序，检验无设备编号时的适用边界。
"""

from __future__ import annotations

import argparse
from collections import defaultdict, deque
import json
from pathlib import Path
import re
import sys

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.experiments import load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.c_prediction_smoothing import DISTANCE_LIMIT, PREDICTION_JUMP_LIMIT  # noqa: E402
from zhixun_sdk.industrial import load_model, original_modules, predict_rows  # noqa: E402


ENGINE = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")
def predictions(rows: list[dict], checkpoint: Path) -> np.ndarray:
    """调用现有 C 预测适配器，保持模型计算与正式提交版本一致。"""
    import os
    from unittest.mock import patch

    with patch.dict(os.environ, {"ZHIXUN_C_CAUSAL_SMOOTHING": "off"}):
        return np.asarray([result["outputs"]["value"] for result in
                           predict_rows("C", checkpoint, rows)], dtype=np.float64)


def normalized_distance(left: np.ndarray, right: np.ndarray, scale: np.ndarray) -> float:
    """按父检查点的特征尺度计算两行传感器的中位绝对差。"""
    return float(np.median(np.abs((right - left) / scale)))


def calibrate(available: list[dict], checkpoint: Path) -> dict:
    """仅从可见完整发动机的相邻循环估计预测与特征连续性范围。"""
    model = load_model("C", str(checkpoint))
    rows_by_engine = defaultdict(list)  # 公开训练行的发动机编号仅用于标定。
    for row in available:
        match = ENGINE.fullmatch(row["id"])
        if match:
            rows_by_engine[match.group(1), match.group(2)].append((int(match.group(3)), row))
    pairs = []  # 待测的同机连续行；不跨循环缺口。
    for trajectory in rows_by_engine.values():
        trajectory.sort()
        pairs.extend((previous[1], current[1]) for previous, current in
                     zip(trajectory, trajectory[1:]) if current[0] == previous[0] + 1)
    if not pairs:
        raise ValueError("没有可标定的同机相邻循环")
    previous_rows, current_rows = zip(*pairs)
    previous_prediction = predictions(list(previous_rows), checkpoint)
    current_prediction = predictions(list(current_rows), checkpoint)
    # 距离的列顺序必须与父模型的归一化尺度完全一致。
    _, data_module = original_modules("C")
    ordered_previous = np.asarray([data_module.flatten(row["inputs"])[1] for row in previous_rows])
    ordered_current = np.asarray([data_module.flatten(row["inputs"])[1] for row in current_rows])
    distance = np.median(np.abs((ordered_current - ordered_previous) / model.scale), axis=1)
    upward_jump = current_prediction - previous_prediction
    return {"pairs": len(pairs),
            "distance_q50": float(np.quantile(distance, .50)),
            "distance_q90": float(np.quantile(distance, .90)),
            "distance_q99": float(np.quantile(distance, .99)),
            "jump_q90": float(np.quantile(upward_jump, .90)),
            "jump_q99": float(np.quantile(upward_jump, .99)),
            "jump_max": float(upward_jump.max()),
            "delta_abs_q50": float(np.quantile(np.abs(upward_jump), .50)),
            "delta_abs_q90": float(np.quantile(np.abs(upward_jump), .90))}


def smooth(raw: np.ndarray, features: np.ndarray, scale: np.ndarray,
           *, current_weight: float, history_size: int = 6,
           required_hits: int = 6) -> tuple[np.ndarray, dict]:
    """只借用已见上一行；连续性不足则直接输出当前模型预测。"""
    result = raw.copy()
    continued = 0  # 被认为属于同一条连续轨迹的预测行数。
    recent = deque(maxlen=history_size)  # 最近几次相邻转换是否可信。
    for index in range(1, len(raw)):
        distance = normalized_distance(features[index - 1], features[index], scale)
        delta = raw[index] - raw[index - 1]
        connected = distance <= DISTANCE_LIMIT and abs(delta) <= PREDICTION_JUMP_LIMIT
        recent.append(connected)
        if connected and len(recent) == history_size and sum(recent) >= required_hits:
            result[index] = max(0.0, current_weight * raw[index] +
                                (1.0 - current_weight) * (result[index - 1] - 1.0))
            continued += 1
    return result, {"continued": continued, "total": max(0, len(raw) - 1)}


def rmse(rows: list[dict], value: np.ndarray) -> float:
    """在封存行上按官方主指标 RMSE 计分。"""
    truth = np.asarray([row["answer"] for row in rows], dtype=np.float64)
    return float(np.sqrt(np.mean((value - truth) ** 2)))


def evaluate(fold: int, rules: dict[str, dict]) -> dict:
    """固定规则后评测一折完整发动机，并复测打乱后的逐行输入。"""
    _, _, available, hidden = load_public("C", fold, 20261123, "task-grouped")
    checkpoint = baseline_fixture_root("C") / "checkpoint.npz"
    model = load_model("C", str(checkpoint))
    calibration = calibrate(available, checkpoint)
    _, data_module = original_modules("C")
    ordered_features = np.asarray([data_module.flatten(row["inputs"])[1] for row in hidden])
    ordered_predictions = predictions(hidden, checkpoint)
    permutation = np.random.default_rng(42).permutation(len(hidden))
    shuffled = [hidden[index] for index in permutation]
    shuffled_features = ordered_features[permutation]
    shuffled_predictions = ordered_predictions[permutation]
    reversed_rows = hidden[::-1]  # 平台若反向读取，同一设备也不能依赖正向循环。
    reversed_features = ordered_features[::-1]
    reversed_predictions = ordered_predictions[::-1]
    results = {}
    for name, settings in rules.items():
        ordered_value, ordered_usage = smooth(
            ordered_predictions, ordered_features, model.scale,
            current_weight=settings["current_weight"],
            history_size=settings["history_size"], required_hits=settings["required_hits"])
        shuffled_value, shuffled_usage = smooth(
            shuffled_predictions, shuffled_features, model.scale,
            current_weight=settings["current_weight"],
            history_size=settings["history_size"], required_hits=settings["required_hits"])
        reversed_value, reversed_usage = smooth(
            reversed_predictions, reversed_features, model.scale,
            current_weight=settings["current_weight"],
            history_size=settings["history_size"], required_hits=settings["required_hits"])
        results[name] = {"ordered_rmse": rmse(hidden, ordered_value),
                         "shuffled_rmse": rmse(shuffled, shuffled_value),
                         "reversed_rmse": rmse(reversed_rows, reversed_value),
                         "ordered_usage": ordered_usage,
                         "shuffled_usage": shuffled_usage,
                         "reversed_usage": reversed_usage,
                         "distance_threshold": DISTANCE_LIMIT,
                         "absolute_jump_threshold": PREDICTION_JUMP_LIMIT}
    return {"fold": fold, "rows": len(hidden),
            "parent_rmse": rmse(hidden, ordered_predictions),
            "calibration": calibration, "rules": results}


def main() -> None:
    """打印紧凑结果；没有导入 Harness 状态或修改官方代码。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 4, 6))
    args = parser.parse_args()
    rules = {"strict-6": {"current_weight": .5, "history_size": 6,
                          "required_hits": 6},
             "six-of-eight": {"current_weight": .5, "history_size": 8,
                              "required_hits": 6},
             "seven-of-nine": {"current_weight": .5, "history_size": 9,
                               "required_hits": 7}}
    for fold in args.folds:
        print(json.dumps(evaluate(fold, rules), ensure_ascii=False))


if __name__ == "__main__":
    main()
