"""C 整设备到达隔离实验：小幅校准、父权重约束和轨迹损失。

仅从公开新流构建训练与 gate；官方父检查点只用于初始化和对照。
每个封存折先依据 gate 锁定上线决定，再读取封存设备标签评分。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as functional

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_dual_mixer import ParentMLP, parent_features  # noqa: E402
from simulator.c_lightweight_methods import (predict_network, score_rows,  # noqa: E402
                                             trajectory_pairs)
from simulator.experiments import device_trajectory_batches, load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_rows  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402

FOLDS = (0, 4, 6)  # 运行前锁定三个整机封存折，不根据结果替换。
ARMS = ("calibration", "head-parent", "full-mse", "full-device-parent",
        "full-device-parent-trend")
PARENT_PENALTY = 0.1  # 标准化目标空间中，候选参数偏离父检查点的损失权重。
TREND_PENALTY = 0.05  # 同一训练发动机间隔五循环的预测差约束权重。
CALIBRATION_PENALTY = 0.1  # 两参数校准向恒等变换 a=1、b=0 收缩。


def device_roles(arrivals: list[list[dict]]) -> tuple[list[dict], list[dict], list[dict]]:
    """每个 FD 工况的第一台已到发动机训练、第二台 gate；不查看封存数据。"""
    training, gate = [], []  # 两组公开行按整机隔离，后续不得互换身份。
    seen_by_fd = defaultdict(int)  # 每个工况已到达的完整发动机数。
    round_log = []  # 十轮新设备及其用途，空轮也保留记录。
    for round_index, batch in enumerate(arrivals, 1):
        if not batch:
            round_log.append({"round": round_index, "new_rows": 0, "role": "empty"})
            continue
        engines = {_engine_id(row["id"]) for row in batch}
        if None in engines or len(engines) != 1:
            raise ValueError("非空轮必须恰好包含一台可识别发动机的完整轨迹")
        engine = engines.pop()  # 仅使用公开训练行 ID，预测入口不依赖设备编号。
        fd = engine.split(":", 1)[0]
        role = "train" if seen_by_fd[fd] == 0 else "gate"
        if seen_by_fd[fd] >= 2:
            raise ValueError("本对照每个工况最多使用两台已到发动机")
        (training if role == "train" else gate).extend(batch)
        seen_by_fd[fd] += 1
        round_log.append({"round": round_index, "engine": engine,
                          "new_rows": len(batch), "role": role})
    if set(seen_by_fd) != {"fd001", "fd002", "fd003", "fd004"} or set(seen_by_fd.values()) != {2}:
        raise ValueError("训练与 gate 未能各覆盖四个工况")
    return training, gate, round_log


def equal_device_weights(rows: list[dict]) -> np.ndarray:
    """让每台训练发动机的损失总权重相同，返回平均值为一的逐行权重。"""
    counts = defaultdict(int)  # 训练设备到其完整轨迹行数。
    for row in rows:
        counts[_engine_id(row["id"])] += 1
    if None in counts:
        raise ValueError("发动机等权需要公开训练行可解析设备编号")
    weights = np.asarray([len(rows) / (len(counts) * counts[_engine_id(row["id"])])
                          for row in rows], dtype=np.float32)
    return weights


def fit_calibration(parent_values: np.ndarray, labels: np.ndarray,
                    parent, weights: np.ndarray) -> np.ndarray:
    """在训练设备上拟合两个参数，惩罚其偏离父模型恒等输出。"""
    target_mean = parent.meta["target_mean"]  # 父检查点原有目标均值。
    target_scale = parent.meta["target_scale"]  # 父检查点原有目标尺度。
    predictor = (parent_values - target_mean) / target_scale
    target = (labels - target_mean) / target_scale
    design = np.column_stack((predictor, np.ones(len(predictor))))
    normalized = weights.astype(np.float64) / weights.sum()
    identity = np.asarray((1.0, 0.0))  # 无新证据时保持父模型预测。
    matrix = design.T @ (normalized[:, None] * design) + CALIBRATION_PENALTY * np.eye(2)
    vector = design.T @ (normalized * target) + CALIBRATION_PENALTY * identity
    return np.linalg.solve(matrix, vector)


def calibrated_outputs(parent_outputs: list[dict], parent,
                       coefficients: np.ndarray) -> list[dict]:
    """将两参数校准应用于父模型逐行预测，输出与 SDK 相同的非负 RUL 格式。"""
    mean = parent.meta["target_mean"]
    scale = parent.meta["target_scale"]
    original = np.asarray([item["outputs"]["value"] for item in parent_outputs])
    values = (coefficients[0] * (original - mean) / scale + coefficients[1]) * scale + mean
    return [{"outputs": {"value": float(max(0.0, value))}} for value in values]


def fit_network(parent, features: torch.Tensor, labels: np.ndarray,
                weights: np.ndarray, pairs: np.ndarray, arm: str,
                *, epochs: int, learning_rate: float) -> tuple[ParentMLP, dict]:
    """同一父权重和预算训练四种候选；设备等权、父约束、轨迹项逐项增加。"""
    torch.manual_seed(42)
    network = ParentMLP(parent)
    reference = {name: parameter.detach().clone()
                 for name, parameter in network.named_parameters()}  # 不参与梯度的父参数。
    if arm == "head-parent":
        for parameter in network.hidden.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW((parameter for parameter in network.parameters()
                                   if parameter.requires_grad), lr=learning_rate,
                                  weight_decay=0.0)
    target = torch.from_numpy(((labels - parent.meta["target_mean"]) /
                               parent.meta["target_scale"]).astype(np.float32))
    device_weights = torch.from_numpy(weights)
    use_device_weights = arm.startswith("full-device")
    use_parent_penalty = arm != "full-mse"
    use_trend = arm.endswith("trend")
    started = time.perf_counter()
    last_loss = float("nan")
    for epoch in range(epochs):
        random = np.random.default_rng(42 + epoch)  # 所有候选使用同一训练行顺序。
        order = random.permutation(len(labels))
        for start in range(0, len(order), 256):
            indices = order[start:start + 256]
            optimizer.zero_grad(set_to_none=True)
            error = network(features[indices]) - target[indices]
            loss = (device_weights[indices] * error.square()).mean() if use_device_weights else error.square().mean()
            if use_parent_penalty:
                loss = loss + PARENT_PENALTY * sum(
                    (parameter - reference[name]).square().mean()
                    for name, parameter in network.named_parameters() if parameter.requires_grad)
            if use_trend:
                selected = pairs[random.integers(0, len(pairs), size=min(64, len(indices)))]
                left, right = selected[:, 0], selected[:, 1]
                expected_change = torch.from_numpy(
                    ((labels[left] - labels[right]) / parent.meta["target_scale"]).astype(np.float32))
                predicted_change = network(features[left]) - network(features[right])
                loss = loss + TREND_PENALTY * functional.mse_loss(predicted_change, expected_change)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5.0)
            optimizer.step()
            last_loss = float(loss.detach())
        if not math.isfinite(last_loss):
            raise ValueError("候选训练损失不是有限数")
    return network, {"epochs": epochs, "learning_rate": learning_rate,
                     "loss": last_loss, "training_seconds": time.perf_counter() - started,
                     "device_equal": use_device_weights,
                     "parent_penalty": PARENT_PENALTY if use_parent_penalty else 0.0,
                     "trend_penalty": TREND_PENALTY if use_trend else 0.0}


def digest(rows: list[dict]) -> str:
    """只保存样本身份摘要，不在结果文件复制原始训练或封存标签。"""
    return hashlib.sha256("\n".join(sorted(row["id"] for row in rows)).encode()).hexdigest()


def run_fold(fold: int, *, epochs: int, learning_rate: float) -> dict:
    """完成一个封存折：先固定全部 gate 决策，再读取封存标签评分。"""
    _, _, available, hidden = load_public("C", fold, 20261123, "task-grouped")
    arrival_seed = 20261123 + fold * 1009  # 封存折固定，但每折选不同的公开训练/gate 设备。
    arrivals, undelivered = device_trajectory_batches("C", available, arrival_seed)
    training, gate, round_log = device_roles(arrivals)
    role_ids = [{row["id"] for row in rows} for rows in (training, gate, hidden, undelivered)]
    if any(role_ids[left] & role_ids[right] for left in range(4) for right in range(left + 1, 4)):
        raise ValueError("训练、gate、封存或未下发数据存在重叠")
    role_engines = [{_engine_id(row["id"]) for row in rows} for rows in
                    (training, gate, hidden, undelivered)]
    if any(role_engines[left] & role_engines[right]
           for left in range(4) for right in range(left + 1, 4)):
        raise ValueError("一台发动机被分给了多种用途")

    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    parent_train = predict_rows("C", parent_path, training)
    parent_gate = predict_rows("C", parent_path, gate)
    train_features = torch.from_numpy(parent_features(training, parent))
    gate_features = torch.from_numpy(parent_features(gate, parent))
    parity = predict_network(ParentMLP(parent), gate_features, parent)
    max_delta = max(abs(one["outputs"]["value"] - two["outputs"]["value"])
                    for one, two in zip(parent_gate, parity))
    if max_delta > .001:
        raise ValueError(f"实验网络与 SDK 父模型预测不一致：{max_delta:.6g}")

    labels = np.asarray([row["answer"] for row in training], dtype=np.float32)
    weights = equal_device_weights(training)
    pairs = trajectory_pairs(training)  # 只由同一训练发动机相隔五循环的样本组成。
    coefficients = fit_calibration(
        np.asarray([item["outputs"]["value"] for item in parent_train]),
        labels, parent, weights)
    candidates = {"calibration": {"gate_outputs": calibrated_outputs(parent_gate, parent, coefficients),
                                  "training": {"coefficients": coefficients.tolist(),
                                               "training_seconds": 0.0}}}
    for arm in ARMS[1:]:
        network, report = fit_network(parent, train_features, labels, weights, pairs,
                                      arm, epochs=epochs, learning_rate=learning_rate)
        candidates[arm] = {"network": network,
                           "gate_outputs": predict_network(network, gate_features, parent),
                           "training": report}

    for arm, candidate in candidates.items():
        gate_result = local_gate("C", gate, parent_gate, candidate["gate_outputs"],
                                 [], {"training_seconds": candidate["training"]["training_seconds"]}, None)
        device_check = group_guard("C", gate, parent_gate, candidate["gate_outputs"])
        candidate["gate"] = {"rmse": gate_result["candidate"], "relative_gain": gate_result["gain"],
                             "standard_accept": bool(gate_result["accepted"] and device_check["accepted"]),
                             "device_macro_gain": device_check.get("group_macro_gain"),
                             "worst_device_gain": device_check.get("worst_group_gain"),
                             "per_device": device_check.get("groups", {})}
    eligible = [arm for arm in ARMS if candidates[arm]["gate"]["standard_accept"]]
    selected = min(eligible, key=lambda arm: candidates[arm]["gate"]["rmse"]) if eligible else "parent"

    # 上线身份先由 gate 锁定；以下封存标签只用于最终研究评分。
    parent_hidden = predict_rows("C", parent_path, hidden)
    hidden_features = torch.from_numpy(parent_features(hidden, parent))
    parent_hidden_rmse = score_rows(hidden, parent_hidden)["rmse"]
    hidden_scores = {}
    for arm, candidate in candidates.items():
        outputs = (calibrated_outputs(parent_hidden, parent, coefficients)
                   if arm == "calibration" else
                   predict_network(candidate["network"], hidden_features, parent))
        hidden_scores[arm] = score_rows(hidden, outputs)["rmse"]
    return {"fold": fold, "arrival_seed": arrival_seed, "rounds": round_log,
            "roles": {name: {"rows": len(rows), "engines": len(role_engines[index]),
                              "id_sha256": digest(rows)}
                      for index, (name, rows) in enumerate(zip(
                          ("train", "gate", "hidden", "undelivered"),
                          (training, gate, hidden, undelivered)))},
            "parent_prediction_max_delta": max_delta,
            "parent_gate_rmse": score_rows(gate, parent_gate)["rmse"],
            "parent_hidden_rmse": parent_hidden_rmse,
            "candidates": {arm: {"training": item["training"], "gate": item["gate"],
                                  "hidden_rmse": hidden_scores[arm]}
                           for arm, item in candidates.items()},
            "gate_selected": selected,
            "gate_selected_hidden_rmse": (parent_hidden_rmse if selected == "parent" else
                                          hidden_scores[selected])}


def main() -> None:
    """顺序运行预定封存折，写出简短可复核结果；不构建或修改镜像。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=FOLDS)
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--output-root", type=Path,
                        default=SDK_ROOT.parents[1] / "_reviews" / "c-whole-device-adaptation")
    args = parser.parse_args()
    if not 1 <= args.epochs <= 1000 or not 0 < args.learning_rate <= .1:
        parser.error("epoch 或学习率超出本实验允许范围")
    if len(set(args.folds)) != len(args.folds) or any(fold not in range(11) for fold in args.folds):
        parser.error("封存折需为不重复的 0..10 编号")
    torch.set_num_threads(1)
    results = []
    started = time.perf_counter()
    for fold in args.folds:
        result = run_fold(fold, epochs=args.epochs, learning_rate=args.learning_rate)
        results.append(result)
        print(f"C 折 {fold:02d}：gate 选 {result['gate_selected']}；封存父模型 "
              f"{result['parent_hidden_rmse']:.2f}，所选 {result['gate_selected_hidden_rmse']:.2f}",
              flush=True)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "results.json").write_text(
        json.dumps({"design": "whole-device-c-fixed-v1", "folds": args.folds,
                    "epochs": args.epochs, "learning_rate": args.learning_rate,
                    "parent_penalty": PARENT_PENALTY,
                    "calibration_penalty": CALIBRATION_PENALTY,
                    "trend_penalty": TREND_PENALTY,
                    "elapsed_seconds": time.perf_counter() - started,
                    "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果：{output_root / 'results.json'}", flush=True)


if __name__ == "__main__":
    main()
