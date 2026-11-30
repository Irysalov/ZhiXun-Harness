"""C 任务高寿命低估隔离实验：可见特征识别与受约束的损失修正。

训练只使用已下发且划为训练的完整发动机；gate 按整机隔离，封存设备
仅在 gate 决策锁定后评分。模型预测只读取当前行特征，不读取真实 RUL 或 ID。
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_dual_mixer import ParentMLP, parent_features  # noqa: E402
from simulator.c_lightweight_methods import predict_network  # noqa: E402
from simulator.c_whole_device_adaptation import (device_roles,  # noqa: E402
                                                 equal_device_weights)
from simulator.experiments import device_trajectory_batches, load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_rows  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402

FOLDS = (0, 4, 6)  # 与上一组整设备适配实验共用封存折和下发种子。
NETWORK_ARMS = ("head-plain", "head-high-life", "full-plain", "full-high-life")
ARMS = ("range-stretch", *NETWORK_ARMS)
HIGH_RUL = 150.0  # 训练标签达到 150 循环时，检验其低估是否成系统性问题。
HIGH_UNDER_WEIGHT = 1.0  # 高 RUL 且被低估的误差在原 MSE 之外再计一次。
PARENT_PENALTY = 0.1  # 候选参数在标准化目标空间内向官方父权重收缩。
RIDGE_PENALTY = 0.1  # 高 RUL 识别探针只作诊断，不直接修改预测。
STRETCH_PENALTY = 0.1  # 高低预测区间斜率向父模型原状收缩。
MAX_STRETCH = 0.5  # 每侧最多增加 50% 的斜率，限制校准幅度。


def output_values(outputs: list[dict]) -> np.ndarray:
    """读取逐行预测的原始循环数，不使用标签或设备编号。"""
    return np.asarray([item["outputs"]["value"] for item in outputs], dtype=np.float64)


def score_region(rows: list[dict], outputs: list[dict]) -> dict:
    """用评分时才可读的标签报告总体、高寿命及低寿命误差方向。"""
    truth = np.asarray([row["answer"] for row in rows], dtype=np.float64)
    prediction = output_values(outputs)
    regions = {"all": np.ones(len(rows), dtype=bool),
               "high_rul": truth >= HIGH_RUL,
               "low_rul": truth < 60}
    return {name: {"rows": int(mask.sum()),
                   "rmse": float(np.sqrt(np.mean((prediction[mask] - truth[mask]) ** 2))),
                   "bias_pred_minus_true": float(np.mean(prediction[mask] - truth[mask]))}
            for name, mask in regions.items() if mask.any()}


def early_trajectory_bias(rows: list[dict], outputs: list[dict]) -> list[dict]:
    """仅作事后诊断：每台完整设备前四分之一轨迹的真实值与预测值。"""
    by_engine = {}  # 公开 ID 或封存评分 ID 到同台设备的循环位置。
    for position, row in enumerate(rows):
        by_engine.setdefault(_engine_id(row["id"]), []).append(position)
    if None in by_engine:
        raise ValueError("完整轨迹诊断需要本地评分行含发动机编号")
    prediction = output_values(outputs)
    result = []
    for engine, positions in sorted(by_engine.items()):
        ordered = sorted(positions, key=lambda index: int(rows[index]["id"].rsplit("_c", 1)[1]))
        early = ordered[:max(1, math.ceil(len(ordered) / 4))]
        truth = np.asarray([rows[index]["answer"] for index in early], dtype=np.float64)
        guessed = prediction[early]
        result.append({"engine": engine, "trajectory_rows": len(ordered),
                       "early_rows": len(early), "early_true_mean": float(truth.mean()),
                       "early_prediction_mean": float(guessed.mean()),
                       "early_bias": float((guessed - truth).mean()),
                       "early_prediction_span": float(np.ptp(guessed))})
    return result


def rank_auc(scores: np.ndarray, labels: np.ndarray) -> float | None:
    """计算高 RUL 识别排序的 AUC；只有单一类别时返回空。"""
    positive = labels.astype(bool)
    count_positive = int(positive.sum())
    count_negative = len(labels) - count_positive
    if count_positive == 0 or count_negative == 0:
        return None
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    # 相同分数取平均秩，避免排序次序人为增加 AUC。
    unique, inverse, counts = np.unique(scores, return_inverse=True, return_counts=True)
    if len(unique) < len(scores):
        rank_sums = np.bincount(inverse, weights=ranks)
        ranks = rank_sums[inverse] / counts[inverse]
    return float((ranks[positive].sum() - count_positive * (count_positive + 1) / 2) /
                 (count_positive * count_negative))


def probe_features(parent, rows: list[dict]) -> np.ndarray:
    """从当前行的标准化传感器中提取父 MLP 隐层，不使用设备 ID 和历史。"""
    values = torch.from_numpy(parent_features(rows, parent))
    with torch.no_grad():
        encoded = ParentMLP(parent).encode(values).numpy()
    return np.column_stack((encoded, np.ones(len(rows), dtype=np.float32))).astype(np.float64)


def fit_high_rul_probe(parent, training: list[dict], weights: np.ndarray) -> np.ndarray:
    """训练一个小型线性探针，检查高寿命能否从单行可见特征中识别。"""
    features = probe_features(parent, training)
    labels = np.asarray([row["answer"] >= HIGH_RUL for row in training], dtype=np.float64)
    normalized = weights.astype(np.float64) / weights.sum()
    penalty = np.diag([RIDGE_PENALTY] * (features.shape[1] - 1) + [1e-8])
    return np.linalg.solve(features.T @ (normalized[:, None] * features) + penalty,
                           features.T @ (normalized * labels))


def fit_range_stretch(parent_predictions: np.ndarray, labels: np.ndarray,
                      weights: np.ndarray, target_scale: float) -> dict:
    """仅用训练设备拟合预测值两侧的斜率，扩大寿命范围且保持单调。"""
    pivot = float(np.median(parent_predictions))  # 当前训练设备父预测的中位数。
    centered = (parent_predictions - pivot) / target_scale
    residual = (labels - parent_predictions) / target_scale
    normalized = weights.astype(np.float64) / weights.sum()
    coefficients = []
    for basis in (np.minimum(centered, 0), np.maximum(centered, 0)):
        numerator = float(np.sum(normalized * basis * residual))
        denominator = float(np.sum(normalized * basis ** 2) + STRETCH_PENALTY)
        coefficients.append(float(np.clip(numerator / denominator, 0, MAX_STRETCH)))
    return {"pivot": pivot, "low_slope_increase": coefficients[0],
            "high_slope_increase": coefficients[1]}


def stretched_outputs(parent_outputs: list[dict], calibration: dict) -> list[dict]:
    """用父模型当前行预测值作唯一输入，在中位数两侧作有界单调校准。"""
    original = output_values(parent_outputs)
    centered = original - calibration["pivot"]
    corrected = (original + calibration["low_slope_increase"] * np.minimum(centered, 0) +
                 calibration["high_slope_increase"] * np.maximum(centered, 0))
    return [{"outputs": {"value": float(max(0.0, value))}} for value in corrected]


def fit_candidate(parent, training: list[dict], weights: np.ndarray, arm: str,
                  *, epochs: int, learning_rate: float) -> tuple[ParentMLP, dict]:
    """对称 MSE 与高寿命低估加权共享父权重、样本顺序和训练预算。"""
    torch.manual_seed(42)
    network = ParentMLP(parent)
    reference = {name: parameter.detach().clone()
                 for name, parameter in network.named_parameters()}  # 四组共用父参数。
    if arm.startswith("head"):
        for parameter in network.hidden.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW((parameter for parameter in network.parameters()
                                   if parameter.requires_grad), lr=learning_rate, weight_decay=0.0)
    features = torch.from_numpy(parent_features(training, parent))
    truth = np.asarray([row["answer"] for row in training], dtype=np.float32)
    target = torch.from_numpy((truth - parent.meta["target_mean"]) /
                              parent.meta["target_scale"])
    device_weights = torch.from_numpy(weights)
    high_mask = torch.from_numpy(truth >= HIGH_RUL)
    started = time.perf_counter()
    for epoch in range(epochs):
        random = np.random.default_rng(42 + epoch)
        order = random.permutation(len(training))
        for start in range(0, len(order), 256):
            indices = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            error = network(features[indices]) - target[indices]
            loss = (device_weights[indices] * error.square()).mean()
            if arm.endswith("high-life"):
                under_error = torch.relu(-error)
                loss = loss + HIGH_UNDER_WEIGHT * (
                    device_weights[indices] * high_mask[indices] * under_error.square()).mean()
            loss = loss + PARENT_PENALTY * sum(
                (parameter - reference[name]).square().mean()
                for name, parameter in network.named_parameters() if parameter.requires_grad)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            if not torch.isfinite(loss):
                raise ValueError("高寿命候选的训练损失不是有限数")
    return network, {"epochs": epochs, "learning_rate": learning_rate,
                     "training_seconds": time.perf_counter() - started,
                     "high_under_weight": HIGH_UNDER_WEIGHT if arm.endswith("high-life") else 0.0}


def run_fold(fold: int, *, epochs: int, learning_rate: float) -> dict:
    """先根据公开训练与 gate 锁定决定，再评分未下发的整机封存折。"""
    _, _, available, hidden = load_public("C", fold, 20261123, "task-grouped")
    arrival_seed = 20261123 + fold * 1009  # 与前次整设备实验相同的公开设备选择。
    arrivals, undelivered = device_trajectory_batches("C", available, arrival_seed)
    training, gate, rounds = device_roles(arrivals)
    role_engines = [{_engine_id(row["id"]) for row in rows}
                    for rows in (training, gate, hidden, undelivered)]
    if any(role_engines[left] & role_engines[right]
           for left in range(4) for right in range(left + 1, 4)):
        raise ValueError("训练、gate、封存或未下发设备发生交叉")

    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    parent_gate = predict_rows("C", parent_path, gate)
    gate_features = torch.from_numpy(parent_features(gate, parent))
    parent_parity = predict_network(ParentMLP(parent), gate_features, parent)
    parity_delta = float(np.max(np.abs(output_values(parent_gate) - output_values(parent_parity))))
    if parity_delta > .001:
        raise ValueError("实验网络与 SDK 父模型预测不一致")

    weights = equal_device_weights(training)
    probe = fit_high_rul_probe(parent, training, weights)
    parent_train = predict_rows("C", parent_path, training)
    calibration = fit_range_stretch(
        output_values(parent_train),
        np.asarray([row["answer"] for row in training], dtype=np.float64),
        weights, parent.meta["target_scale"])
    probe_summary = {}  # 探针不参加 gate 决策，只测输入是否可识别高寿命。
    for name, rows in (("train", training), ("gate", gate)):
        scores = probe_features(parent, rows) @ probe
        high_truth = np.asarray([row["answer"] >= HIGH_RUL for row in rows])
        parent_score = output_values(predict_rows("C", parent_path, rows))
        probe_summary[name] = {"rows": len(rows), "high_rows": int(high_truth.sum()),
                               "probe_auc": rank_auc(scores, high_truth),
                               "parent_prediction_auc": rank_auc(parent_score, high_truth)}

    candidates = {"range-stretch": {
        "report": {"training_seconds": 0.0, "calibration": calibration},
        "outputs": stretched_outputs(parent_gate, calibration),
    }}  # 所有候选使用同一份训练设备，不读取 gate 标签作训练。
    for arm in NETWORK_ARMS:
        network, report = fit_candidate(parent, training, weights, arm,
                                        epochs=epochs, learning_rate=learning_rate)
        candidates[arm] = {"network": network, "report": report,
                           "outputs": predict_network(network, gate_features, parent)}
    for arm, candidate in candidates.items():
        outputs = candidate["outputs"]
        report = candidate["report"]
        overall = local_gate("C", gate, parent_gate, outputs, [],
                             {"training_seconds": report["training_seconds"]}, None)
        groups = group_guard("C", gate, parent_gate, outputs)
        candidate["gate"] = {"overall": score_region(gate, outputs),
                             "relative_gain": overall["gain"],
                             "device_macro_gain": groups.get("group_macro_gain"),
                             "worst_device_gain": groups.get("worst_group_gain"),
                             "accepted": bool(overall["accepted"] and groups["accepted"])}
    accepted = [arm for arm in ARMS if candidates[arm]["gate"]["accepted"]]
    chosen = min(accepted, key=lambda arm: candidates[arm]["gate"]["overall"]["all"]["rmse"]) if accepted else "parent"

    # 只在 gate 完成选择后读取封存标签；所有候选仍报告封存表现供事后诊断。
    parent_hidden = predict_rows("C", parent_path, hidden)
    hidden_features = torch.from_numpy(parent_features(hidden, parent))
    hidden_truth = np.asarray([row["answer"] >= HIGH_RUL for row in hidden])
    probe_summary["hidden"] = {
        "rows": len(hidden), "high_rows": int(hidden_truth.sum()),
        "probe_auc": rank_auc(probe_features(parent, hidden) @ probe, hidden_truth),
        "parent_prediction_auc": rank_auc(output_values(parent_hidden), hidden_truth)}
    for arm, candidate in candidates.items():
        outputs = (stretched_outputs(parent_hidden, calibration)
                   if arm == "range-stretch" else
                   predict_network(candidate["network"], hidden_features, parent))
        candidate["hidden"] = score_region(hidden, outputs)
    return {"fold": fold, "arrival_seed": arrival_seed,
            "rounds": rounds, "train_engines": len(role_engines[0]),
            "gate_engines": len(role_engines[1]),
            "hidden_engines": len(role_engines[2]),
            "parent_parity_max_delta": parity_delta,
            "high_rul_probe": probe_summary,
            "parent_gate": score_region(gate, parent_gate),
            "parent_hidden": score_region(hidden, parent_hidden),
            "parent_hidden_early": early_trajectory_bias(hidden, parent_hidden),
            "gate_selected": chosen,
            "candidates": {arm: {"training": item["report"], "gate": item["gate"],
                                  "hidden": item["hidden"]}
                           for arm, item in candidates.items()}}


def main() -> None:
    """运行预定整机封存折，保存高寿命偏差与修正候选的简明结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=.0002)
    parser.add_argument("--output-root", type=Path,
                        default=SDK_ROOT.parents[1] / "_reviews" / "c-high-life-bias")
    args = parser.parse_args()
    if (len(set(args.folds)) != len(args.folds) or any(fold not in range(11) for fold in args.folds)
            or not 1 <= args.epochs <= 1000 or not 0 < args.learning_rate <= .1):
        parser.error("折号、epoch 或学习率无效")
    torch.set_num_threads(1)
    started = time.perf_counter()
    results = []
    for fold in args.folds:
        result = run_fold(fold, epochs=args.epochs, learning_rate=args.learning_rate)
        results.append(result)
        print(f"C 折 {fold:02d}：高寿命 gate AUC "
              f"{result['high_rul_probe']['gate']['probe_auc']:.3f}；"
              f"gate 选择 {result['gate_selected']}", flush=True)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "results.json").write_text(json.dumps({
        "design": "c-high-life-bias-v1", "folds": args.folds,
        "high_rul_threshold": HIGH_RUL, "high_under_weight": HIGH_UNDER_WEIGHT,
        "parent_penalty": PARENT_PENALTY, "probe_penalty": RIDGE_PENALTY,
        "stretch_penalty": STRETCH_PENALTY, "max_stretch": MAX_STRETCH,
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "elapsed_seconds": time.perf_counter() - started, "results": results,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果：{output_root / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
