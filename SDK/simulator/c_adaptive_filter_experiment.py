"""隔离检验：根据近期预测波动，在现有因果平滑与 KF 中逐行选择。

每折只用已下发的公开发动机及标签选择波动阈值；封存整机仅用于最终
评分。所有预测候选仍只读取当前与更早的输入，不使用评分行的设备编号。
"""

from __future__ import annotations

import argparse
from collections import deque
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]  # SDK 工程根目录。
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_kalman_experiment import adjacent_rows_match, filter_stream, metrics  # noqa: E402
from simulator.experiments import load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.c_prediction_smoothing import CausalPredictionSmoother  # noqa: E402
from zhixun_sdk.industrial import load_model, original_modules, predict_rows  # noqa: E402


THRESHOLDS = (0.0, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0, float("inf"))
VOLATILITY_WINDOW = 8  # 近期八次相邻原始预测的变化，用于判断波动程度。
MIN_PUBLIC_GAIN = 0.1  # 公开数据上相对现有平滑至少改善 0.1 循环才切换。


def prepare_predictions(rows: list[dict], checkpoint: Path, scale: np.ndarray
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """同一行序分别计算原始预测、现有平滑、KF 和不含标签的波动证据。"""
    _, data_module = original_modules("C")
    features = np.asarray([data_module.flatten(row["inputs"])[1] for row in rows], dtype=float)
    with patch.dict(os.environ, {"ZHIXUN_C_CAUSAL_SMOOTHING": "off"}):
        raw = np.asarray([item["outputs"]["value"] for item in
                          predict_rows("C", checkpoint, rows)], dtype=float)
    smoother = CausalPredictionSmoother(scale)
    smooth = np.asarray([smoother.predict(feature, value)
                         for feature, value in zip(features, raw)], dtype=float)
    kalman, _ = filter_stream("kf", raw, features, scale)
    volatility = np.zeros(len(rows), dtype=float)  # 当前可用的短期波动统计。
    recent = deque(maxlen=VOLATILITY_WINDOW)  # 当前匿名连续段的历史预测变化。
    for index in range(1, len(rows)):
        connected = adjacent_rows_match(features[index - 1], features[index], scale,
                                        float(raw[index - 1]), float(raw[index]))
        if not connected:
            recent.clear()
            continue
        recent.append(abs(float(raw[index] - raw[index - 1] + 1.0)))
        volatility[index] = float(np.median(recent))
    return raw, smooth, kalman, volatility


def switch_prediction(smooth: np.ndarray, kalman: np.ndarray,
                      volatility: np.ndarray, threshold: float) -> tuple[np.ndarray, float]:
    """近期波动达到阈值时取 KF，否则取现有平滑。"""
    use_kalman = volatility >= threshold
    return np.where(use_kalman, kalman, smooth), float(np.mean(use_kalman))


def select_threshold(visible_rows: list[dict], smooth: np.ndarray,
                     kalman: np.ndarray, volatility: np.ndarray) -> tuple[float, dict]:
    """仅凭公开可见标签选择阈值，小收益时维持现有平滑。"""
    scores = {}  # 每个预定阈值在可见数据上的 RMSE。
    for threshold in THRESHOLDS:
        selected, _ = switch_prediction(smooth, kalman, volatility, threshold)
        scores[str(threshold)] = metrics(visible_rows, selected)["rmse"]
    incumbent = scores[str(float("inf"))]
    best = min(THRESHOLDS, key=lambda threshold: scores[str(threshold)])
    if incumbent - scores[str(best)] < MIN_PUBLIC_GAIN:
        best = float("inf")
    return best, scores


def evaluate(fold: int) -> dict:
    """按整机封存，先在可见行锁定阈值，再测未下发发动机。"""
    _, _, visible, hidden = load_public("C", fold, 20261123, "task-grouped")
    checkpoint = baseline_fixture_root("C") / "checkpoint.npz"  # 同一官方初始父模型。
    model = load_model("C", str(checkpoint))
    _, visible_smooth, visible_kalman, visible_volatility = prepare_predictions(
        visible, checkpoint, model.scale)
    threshold, public_scores = select_threshold(
        visible, visible_smooth, visible_kalman, visible_volatility)
    hidden_raw, hidden_smooth, hidden_kalman, hidden_volatility = prepare_predictions(
        hidden, checkpoint, model.scale)
    selected, selected_fraction = switch_prediction(
        hidden_smooth, hidden_kalman, hidden_volatility, threshold)
    fixed, fixed_fraction = switch_prediction(
        hidden_smooth, hidden_kalman, hidden_volatility, 4.0)
    high_threshold, high_threshold_fraction = switch_prediction(
        hidden_smooth, hidden_kalman, hidden_volatility, 20.0)
    return {"fold": fold, "visible_rows": len(visible), "hidden_rows": len(hidden),
            "selected_threshold": threshold, "public_threshold_scores": public_scores,
            "hidden": {"raw": metrics(hidden, hidden_raw),
                       "smooth": metrics(hidden, hidden_smooth),
                       "kf": metrics(hidden, hidden_kalman),
                       "adaptive": {**metrics(hidden, selected),
                                    "kf_fraction": selected_fraction},
                       "fixed_threshold_4": {**metrics(hidden, fixed),
                                             "kf_fraction": fixed_fraction},
                       "fixed_threshold_20": {**metrics(hidden, high_threshold),
                                              "kf_fraction": high_threshold_fraction}}}


def main() -> None:
    """运行预定封存折，结果写到提交目录外。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=tuple(range(11)))
    parser.add_argument("--output", type=Path,
                        default=SDK_ROOT.parents[1] / "_experiments" / "c-kalman" / "adaptive-results.json")
    args = parser.parse_args()
    results = {"design": "rolling prediction volatility; visible-only threshold selection",
               "thresholds": THRESHOLDS, "min_public_gain": MIN_PUBLIC_GAIN,
               "folds": []}
    for fold in args.folds:
        result = evaluate(fold)
        results["folds"].append(result)
        print(f"折 {fold:02d}：可见阈值 {result['selected_threshold']}，"
              f"封存平滑 {result['hidden']['smooth']['rmse']:.2f}，"
              f"自适应 {result['hidden']['adaptive']['rmse']:.2f}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果：{args.output}", flush=True)


if __name__ == "__main__":
    main()
