"""隔离比较 C 任务的因果平滑、线性 KF 与非线性 UKF。

实验只读取公开数据和模拟平台封存折，不改 Harness 或提交镜像。设备编号
仅用于事后统计及标为 oracle 的边界对照；正式可用的匿名组完全不读取编号。
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import sys
import time
from unittest.mock import patch

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]  # 当前 SDK 工程根目录。
VENDOR_ROOT = SDK_ROOT.parents[1] / "_experiments" / "c-kalman" / "vendor"  # 隔离安装的 FilterPy。
sys.path[:0] = [str(VENDOR_ROOT), str(SDK_ROOT),
                str(SDK_ROOT / "contest-harness-sdk-1.0.5"), str(SDK_ROOT / "submission")]

from filterpy.kalman import KalmanFilter, MerweScaledSigmaPoints, UnscentedKalmanFilter  # noqa: E402
from simulator.experiments import load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.c_prediction_smoothing import (CausalPredictionSmoother, DISTANCE_LIMIT,  # noqa: E402
                                                HISTORY_SIZE, PREDICTION_JUMP_LIMIT,
                                                REQUIRED_MATCHES)
from zhixun_sdk.industrial import load_model, original_modules, predict_rows  # noqa: E402


ENGINE_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c\d+$")  # 仅本地诊断使用的公开行编号格式。
MEASUREMENT_VARIANCE = 400.0  # MLP 原始预测的观测噪声方差，单位为循环平方。
PROCESS_VARIANCE = 25.0  # 连续两步状态允许的偏差方差，单位为循环平方。


def engine_key(sample_id: str) -> tuple[str, str]:
    """从模拟平台的评分行读取设备键；不把它传给匿名滤波器。"""
    match = ENGINE_ID.fullmatch(sample_id)
    if match is None:
        raise ValueError(f"无法识别本地评分行编号：{sample_id}")
    return match.group(1), match.group(2)


def new_filter(method: str, first_prediction: float):
    """以当前 MLP 预测初始化滤波器，不使用真实寿命或封存标签。"""
    if method == "kf":
        estimator = KalmanFilter(dim_x=1, dim_z=1)
        estimator.x = np.array([[first_prediction]], dtype=float)
        estimator.F = np.array([[1.0]])
        estimator.H = np.array([[1.0]])
        estimator.P = np.array([[MEASUREMENT_VARIANCE]])
        estimator.Q = np.array([[PROCESS_VARIANCE]])
        estimator.R = np.array([[MEASUREMENT_VARIANCE]])
        return estimator

    # UKF 同时跟踪剩余寿命与对数退化速度；exp() 使状态转移非线性。
    sigma_points = MerweScaledSigmaPoints(n=2, alpha=0.8, beta=2.0, kappa=0.0)

    def transition(state: np.ndarray, dt: float) -> np.ndarray:
        """按当前退化速度推进一个已观察到的循环。"""
        return np.array([max(0.0, state[0] - dt * np.exp(np.clip(state[1], -0.7, 0.7))),
                         state[1]])

    def observe(state: np.ndarray) -> np.ndarray:
        """MLP 提供带噪声的当前剩余寿命观测。"""
        return np.array([state[0]])

    estimator = UnscentedKalmanFilter(dim_x=2, dim_z=1, dt=1.0,
                                     fx=transition, hx=observe, points=sigma_points)
    estimator.x = np.array([first_prediction, 0.0])
    estimator.P = np.diag([MEASUREMENT_VARIANCE, 0.09])
    estimator.Q = np.diag([PROCESS_VARIANCE, 0.001])
    estimator.R = np.array([[MEASUREMENT_VARIANCE]])
    return estimator


def adjacent_rows_match(previous_features: np.ndarray, current_features: np.ndarray,
                        scale: np.ndarray, previous_prediction: float,
                        current_prediction: float) -> bool:
    """使用提交版本的两个阈值判断相邻行能否连续更新状态。"""
    distance = float(np.median(np.abs((current_features - previous_features) / scale)))
    return (distance <= DISTANCE_LIMIT and
            abs(current_prediction - previous_prediction) <= PREDICTION_JUMP_LIMIT)


def filter_stream(method: str, raw: np.ndarray, features: np.ndarray,
                  scale: np.ndarray, engine_keys: list[tuple[str, str]] | None = None
                  ) -> tuple[np.ndarray, dict]:
    """逐行更新状态；匿名组不接收设备键，oracle 组额外使用真实边界。"""
    output = raw.copy()  # 与平台逐行输出同长度的预测结果。
    recent_matches = deque(maxlen=HISTORY_SIZE)  # 最近相邻行的匿名连续性证据。
    estimator = None  # 当前连续段的 KF 或 UKF 状态。
    used = 0  # 真正返回滤波预测的行数。
    for index, value in enumerate(raw):
        if index == 0:
            estimator = new_filter(method, float(value))
            continue
        connected = adjacent_rows_match(features[index - 1], features[index], scale,
                                        float(raw[index - 1]), float(value))
        if engine_keys is not None and engine_keys[index] != engine_keys[index - 1]:
            connected = False
        recent_matches.append(connected)
        if not connected:
            estimator = new_filter(method, float(value))
            continue
        if method == "kf":
            estimator.x[0, 0] -= 1.0  # 一个真实相邻循环的剩余寿命应减少 1。
        estimator.predict()
        estimator.update(np.array([float(value)]))
        if len(recent_matches) == HISTORY_SIZE and sum(recent_matches) >= REQUIRED_MATCHES:
            output[index] = max(0.0, float(np.ravel(estimator.x)[0]))
            used += 1
    return output, {"filtered_rows": used}


def metrics(rows: list[dict], prediction: np.ndarray) -> dict:
    """仅在完成预测后读取封存标签，计算整体及高寿命阶段误差。"""
    truth = np.asarray([row["answer"] for row in rows], dtype=float)
    difference = prediction - truth
    high_life = truth >= 150.0  # 高寿命组检验系统性低估是否得到改善。
    return {"rmse": float(np.sqrt(np.mean(difference ** 2))),
            "bias": float(np.mean(difference)),
            "high_life_rows": int(high_life.sum()),
            "high_life_bias": float(np.mean(difference[high_life])) if high_life.any() else None}


def evaluate(fold: int, *, order_stress: bool = False) -> dict:
    """对一个未下发的整机折执行固定参数对照，不依据封存分数调整规则。"""
    _, _, _, hidden = load_public("C", fold, 20261123, "task-grouped")
    checkpoint = baseline_fixture_root("C") / "checkpoint.npz"  # 官方 C 初始父检查点。
    model = load_model("C", str(checkpoint))
    _, data_module = original_modules("C")
    features = np.asarray([data_module.flatten(row["inputs"])[1] for row in hidden], dtype=float)
    engine_keys = [engine_key(row["id"]) for row in hidden]  # 仅供诊断和 oracle 对照。
    with patch.dict(os.environ, {"ZHIXUN_C_CAUSAL_SMOOTHING": "off"}):
        raw = np.asarray([row["outputs"]["value"] for row in
                          predict_rows("C", checkpoint, hidden)], dtype=float)
    smoother = CausalPredictionSmoother(model.scale)  # 当前提交版本的因果平滑原样对照。
    smooth_prediction = np.asarray([smoother.predict(feature, value)
                                    for feature, value in zip(features, raw)], dtype=float)
    scores = {"raw": metrics(hidden, raw), "current_smoother": metrics(hidden, smooth_prediction)}
    # 评分 ID 只在预测完成后统计匿名规则是否把两台发动机接在一起。
    false_connections = sum(
        engine_keys[index] != engine_keys[index - 1] and
        adjacent_rows_match(features[index - 1], features[index], model.scale,
                            float(raw[index - 1]), float(raw[index]))
        for index in range(1, len(hidden)))
    for method in ("kf", "ukf"):
        for oracle in (False, True):
            started = time.perf_counter()
            prediction, usage = filter_stream(method, raw, features, model.scale,
                                              engine_keys if oracle else None)
            name = f"{method}_{'oracle' if oracle else 'anonymous'}"
            scores[name] = {**metrics(hidden, prediction), **usage,
                            "filter_seconds": round(time.perf_counter() - started, 3)}
    result = {"fold": fold, "rows": len(hidden), "false_connections": false_connections,
              "engine_count": len(set(engine_keys)), "scores": scores}
    if order_stress:
        permutation = np.random.default_rng(42).permutation(len(hidden))  # 固定顺序扰动。
        shuffled_rows = [hidden[index] for index in permutation]
        shuffled_features = features[permutation]
        shuffled_raw = raw[permutation]
        shuffled_smoother = CausalPredictionSmoother(model.scale)
        shuffled_smooth = np.asarray(
            [shuffled_smoother.predict(feature, value)
             for feature, value in zip(shuffled_features, shuffled_raw)], dtype=float)
        stress_scores = {"raw": metrics(shuffled_rows, shuffled_raw),
                         "current_smoother": metrics(shuffled_rows, shuffled_smooth)}
        for method in ("kf", "ukf"):
            prediction, usage = filter_stream(method, shuffled_raw, shuffled_features, model.scale)
            stress_scores[method] = {**metrics(shuffled_rows, prediction), **usage}
        result["shuffled_order"] = stress_scores
    return result


def main() -> None:
    """运行预先指定的封存折，并将可复核结果写到镜像外。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 4, 6))
    parser.add_argument("--order-stress", action="store_true",
                        help="额外打乱封存行顺序，检查匿名连续性规则的适用边界")
    parser.add_argument("--output", type=Path,
                        default=SDK_ROOT.parents[1] / "_experiments" / "c-kalman" / "results.json")
    args = parser.parse_args()
    result = {"method": "C baseline checkpoint; ordered task-grouped folds; fixed Q=25 R=400",
              "folds": [evaluate(fold, order_stress=args.order_stress) for fold in args.folds]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
