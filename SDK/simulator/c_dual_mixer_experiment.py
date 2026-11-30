"""在同一 C 数据流上比较父 MLP、Dual-Mixer 与 FSGRI 的四组对照。

仅模拟十批累计下发、合法训练/gate 划分和最终整机封存评分；不改官方 SDK
或提交镜像。第十批到达后四组使用相同训练目标、固定参数和独立 gate。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.c_dual_mixer import (DualMixer, ParentMLP, parent_features,  # noqa: E402
                                    raw_features, save_experimental_checkpoint)
from simulator.c_paper_networks import (CNN_SENSOR_COLUMNS, WINDOW_LENGTH,  # noqa: E402
                                        causal_windows, fit_preprocessing,
                                        transform_features)
from simulator.experiments import grouped_arrival_batches, load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id, assign_structured_roles  # noqa: E402
from zhixun_sdk.industrial import (load_model, original_modules,  # noqa: E402
                                   predict_rows as predict_baseline)
from zhixun_sdk.monitoring import metrics  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402


ARMS = (("parent-mlp-mse", "mlp", False),
        ("parent-mlp-fsgri", "mlp", True),
        ("dual-mixer-mse", "mixer", False),
        ("dual-mixer-fsgri", "mixer", True))


def prepare_public_stream(fold: int) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """十轮只接收已准许下发的新行；按整机稳定划分训练与 gate。"""
    _, _, available, hidden = load_public("C", fold, 20261123, "task-grouped")
    batches = grouped_arrival_batches("C", available, 20261123, fold)
    training_rows = []  # 十批累计后可用于候选训练的公开行。
    gate_rows = []  # 与训练设备隔离的公开开发门控行。
    assigned_ids = set()  # 验证累计下发不会重复引入同一条样本。
    engine_roles = {}  # 发动机一旦分配 train/gate，后续不能改变。
    round_log = []  # 前九轮统一保留父模型，第十轮才比较四个候选。
    for number, batch in enumerate(batches, 1):
        roles = assign_structured_roles("C", batch, prior_engine_roles=engine_roles)
        if roles is None:
            raise ValueError("当前公开 C 行缺少可识别的发动机编号")
        for row in batch:
            identity = row["id"]
            device = _engine_id(identity)
            if identity in assigned_ids or (device in engine_roles and
                                            engine_roles[device] != roles[identity]):
                raise ValueError("下发样本重复，或同一发动机跨批改变角色")
            assigned_ids.add(identity)
            engine_roles[device] = roles[identity]
            (training_rows if roles[identity] == "train" else gate_rows).append(row)
        round_log.append({"round": number, "new_rows": len(batch),
                          "cumulative_train": len(training_rows),
                          "cumulative_gate": len(gate_rows),
                          "action": "NoTrain" if number < 10 else "CompareFourArms"})
    hidden_ids = {row["id"] for row in hidden}
    hidden_devices = {_engine_id(identity) for identity in hidden_ids}
    training_devices = {_engine_id(row["id"]) for row in training_rows}
    gate_devices = {_engine_id(row["id"]) for row in gate_rows}
    if (len(batches) != 10 or not training_rows or not gate_rows or
            assigned_ids & hidden_ids or hidden_devices & set(engine_roles) or
            training_devices & gate_devices):
        raise ValueError("整机封存、训练与 gate 之间发生设备重叠")
    return training_rows, gate_rows, hidden, round_log


def negative_pairs(rows: list[dict], labels: np.ndarray,
                   *, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """按同一发动机内远离锚点的循环抽五个负例，保留统一锚点清单。"""
    by_engine = defaultdict(list)  # 发动机到其可训窗口的位置。
    for index, row in enumerate(rows):
        by_engine[_engine_id(row["id"])].append(index)
    generator = np.random.default_rng(seed)
    anchors, negatives = [], []  # 所有四组都使用 anchors；负例只用于 FSGRI。
    for positions in by_engine.values():
        if len(positions) < 10:
            continue
        sequence = np.asarray(positions, dtype=np.int64)
        excluded_radius = math.ceil(.2 * len(sequence))  # 论文 beta=0.4 的中心禁采区。
        for local_index, anchor in enumerate(sequence):
            distance = np.abs(np.arange(len(sequence)) - local_index)
            choices = sequence[distance > excluded_radius]
            if len(choices) < 5:
                continue
            scaled_distance = distance[distance > excluded_radius] / len(sequence)
            probability = np.exp(-.5 * (scaled_distance / .3) ** 2)
            probability /= probability.sum()
            anchors.append(anchor)
            negatives.append(generator.choice(choices, size=5, replace=False,
                                               p=probability))
    if not anchors:
        raise ValueError("合法训练数据不足以构造同机远距离对比样本")
    anchor_positions = np.asarray(anchors, dtype=np.int64)
    negative_positions = np.asarray(negatives, dtype=np.int64)
    if np.any(np.abs(labels[anchor_positions, None] - labels[negative_positions]) < 1):
        raise ValueError("对比负例没有形成有效寿命间隔")
    return anchor_positions, negative_positions


def training_arrays(rows: list[dict], parent, scaler: dict) -> tuple[dict, dict]:
    """为四组建立同一批具备 30 点历史的目标与同机负例。"""
    sensor_values = transform_features(rows, "cnn", scaler)
    windows, complete = causal_windows(rows, sensor_values)
    complete_rows = [row for row, valid in zip(rows, complete) if valid]
    labels = np.asarray([row["answer"] for row in complete_rows], dtype=np.float32)
    anchors, negatives = negative_pairs(complete_rows, labels)
    if len(anchors) < 64:
        raise ValueError("具备完整窗口与对比负例的共同训练目标不足 64 条")
    arrays = {"mlp": torch.from_numpy(parent_features(complete_rows, parent)),
              "mixer": torch.from_numpy(windows[complete]),
              "labels": torch.from_numpy(labels),
              "anchors": torch.from_numpy(anchors),
              "negatives": torch.from_numpy(negatives)}
    audit = {"available_training_rows": len(rows),
             "complete_window_rows": len(complete_rows),
             "shared_anchor_rows": len(anchors),
             "shared_engines": len({_engine_id(row["id"]) for row in complete_rows})}
    return arrays, audit


def fit_arm(network: nn.Module, architecture: str, use_fsgri: bool,
            arrays: dict, target_mean: float, target_scale: float,
            *, epochs: int, batch_size: int, learning_rate: float) -> dict:
    """固定相同锚点、轮数、批量和 Adam 参数；仅切换网络及对比项。"""
    values = arrays[architecture]  # MLP 为单行，Mixer 为 30 点窗口。
    labels = arrays["labels"]  # 比赛原始 RUL，训练时仅做可逆标准化。
    anchors = arrays["anchors"]
    negatives = arrays["negatives"]
    normalized_target = (labels - target_mean) / target_scale
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate)
    started = time.perf_counter()
    first_loss, last_loss = None, None
    for epoch in range(epochs):
        ordering = torch.randperm(len(anchors),
                                  generator=torch.Generator().manual_seed(42 + epoch))
        epoch_loss = 0.0
        network.train()
        for positions in ordering.split(batch_size):
            source_indices = anchors[positions]
            inputs = values[source_indices]
            targets = normalized_target[source_indices]
            optimizer.zero_grad(set_to_none=True)
            features = network.encode(inputs)
            prediction = network.regress(features)
            regression_loss = functional.mse_loss(prediction, targets)
            if use_fsgri:
                negative_indices = negatives[positions]
                negative_values = values[negative_indices]
                negative_features = network.encode(negative_values.flatten(0, 1))
                negative_features = negative_features.reshape(len(positions), 5, -1)
                noisy_features = network.encode(inputs +
                    torch.randn(inputs.shape, generator=torch.Generator().manual_seed(
                        900_000 + epoch * len(anchors) + int(positions[0])),
                        dtype=inputs.dtype) * .15)
                augmented_rul = network.regress(noisy_features)
                negative_rul = network.regress(negative_features.flatten(0, 1)).reshape(-1, 5)
                negative_targets = normalized_target[negative_indices]
                regression_loss = (regression_loss +
                                   functional.mse_loss(augmented_rul, targets) +
                                   functional.mse_loss(negative_rul, negative_targets))
                similarity_positive = functional.cosine_similarity(features, noisy_features)
                similarity_negative = functional.cosine_similarity(
                    features[:, None, :], negative_features, dim=-1)
                distance_weight = (2 * (labels[source_indices, None] -
                                        labels[negative_indices]).abs() / 125).clamp(max=2)
                logits = torch.cat((similarity_positive[:, None],
                                    similarity_negative * distance_weight), dim=1) / .2
                contrastive_loss = (torch.logsumexp(logits, dim=1) - logits[:, 0]).mean()
                loss = regression_loss + contrastive_loss
            else:
                loss = regression_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5)
            optimizer.step()
            epoch_loss += float(loss.detach()) * len(positions)
        current_loss = epoch_loss / len(anchors)
        if not math.isfinite(current_loss):
            raise ValueError("训练损失出现非有限值")
        if first_loss is None:
            first_loss = current_loss
        last_loss = current_loss
    return {"epochs": epochs, "batch_size": batch_size, "learning_rate": learning_rate,
            "optimizer": "Adam", "first_loss": first_loss, "last_loss": last_loss,
            "training_seconds": time.perf_counter() - started}


def predict_candidate(network: nn.Module, architecture: str, rows: list[dict],
                      parent, scaler: dict, target_mean: float, target_scale: float,
                      *, anonymous: bool, continuity: dict) -> list[dict]:
    """按当前行输出原始 RUL；warm 模式同时读取父特征与因果窗口。"""
    if architecture == "mlp":
        values = parent_features(rows, parent)
    elif anonymous:
        _, source_data = original_modules("C")
        stream = source_data.OnlineWindows(WINDOW_LENGTH,
                                           continuity["scale"], continuity["threshold"])
        minimum = np.asarray(scaler["minimum"])
        maximum = np.asarray(scaler["maximum"])
        span = np.where(maximum - minimum < 1e-12, 1, maximum - minimum)
        windows = []  # 逐行读 inputs，历史只保存在本次预测进程内。
        for row in rows:
            current = np.asarray(row["inputs"]["sensors"] +
                                 row["inputs"]["settings"], dtype=np.float64)
            raw_window = stream.push(current)[:, CNN_SENSOR_COLUMNS]
            windows.append((2 * (raw_window - minimum) / span - 1).astype(np.float32))
        values = np.asarray(windows, dtype=np.float32)
    else:
        sensor_values = transform_features(rows, "cnn", scaler)
        values, _ = causal_windows(rows, sensor_values)
    if architecture == "warm":
        parent_values = parent_features(rows, parent)
        repeated_parent = np.broadcast_to(parent_values[:, None, :],
                                          (len(rows), WINDOW_LENGTH, parent_values.shape[1]))
        values = np.concatenate((values, repeated_parent), axis=2)
    network.eval()
    predictions = []  # 对每行生成 SDK 所需的非负循环数。
    with torch.no_grad():
        for start in range(0, len(values), 256):
            batch = torch.from_numpy(values[start:start + 256])
            estimated = network(batch).numpy() * target_scale + target_mean
            predictions.extend({"outputs": {"value": float(max(0, item))}}
                               for item in estimated)
    return predictions


def run(fold: int, output_root: Path, *, epochs: int, batch_size: int,
        learning_rate: float) -> dict:
    """完整执行十批下发、四组同源训练与 gate，最后才评估封存集。"""
    if output_root.exists():
        raise FileExistsError(f"实验目录已存在：{output_root}")
    output_root.mkdir(parents=True)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    training_rows, gate_rows, hidden_rows, rounds = prepare_public_stream(fold)
    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    scaler = fit_preprocessing(training_rows, "cnn")  # 论文传感器缩放只拟合合法训练行。
    arrays, shared = training_arrays(training_rows, parent, scaler)
    raw = raw_features(training_rows)
    raw_scale = raw.std(axis=0)
    raw_scale[raw_scale < 1e-12] = 1
    _, source_data = original_modules("C")
    threshold, threshold_report = source_data.continuity_threshold(
        [row["id"] for row in training_rows], raw, raw_scale)
    continuity = {"scale": raw_scale, "threshold": threshold}
    parent_gate = predict_baseline("C", parent_path, gate_rows)
    arms = {}  # 四个候选在读封存集之前先完成训练和 gate。
    started = time.perf_counter()
    for name, architecture, use_fsgri in ARMS:
        torch.manual_seed(42)
        network = ParentMLP(parent) if architecture == "mlp" else DualMixer()
        target_mean = (parent.meta["target_mean"] if architecture == "mlp"
                       else float(arrays["labels"].numpy().mean()))
        target_scale = (parent.meta["target_scale"] if architecture == "mlp"
                        else float(max(arrays["labels"].numpy().std(), 1)))
        report = fit_arm(network, architecture, use_fsgri, arrays,
                         target_mean, target_scale, epochs=epochs,
                         batch_size=batch_size, learning_rate=learning_rate)
        candidate_path = output_root / name / "checkpoint.npz"
        checkpoint_sha = save_experimental_checkpoint(candidate_path, network,
            {"architecture": architecture, "fsgri": use_fsgri, "fold": fold,
             "parent_path": str(parent_path), "target_mean": target_mean,
             "target_scale": target_scale, "train_rows": len(training_rows),
             "source": "Fu et al., RESS 2024, DOI 10.1016/j.ress.2024.110398"})
        candidate_gate = predict_candidate(network, architecture, gate_rows,
            parent, scaler, target_mean, target_scale, anonymous=True,
            continuity=continuity)
        gate = local_gate("C", gate_rows, parent_gate, candidate_gate, [], report, None)
        groups = group_guard("C", gate_rows, parent_gate, candidate_gate)
        accepted = bool(gate["accepted"] and groups["accepted"])
        arms[name] = {"network": network, "architecture": architecture,
                      "target_mean": target_mean, "target_scale": target_scale,
                      "report": report, "checkpoint_sha256": checkpoint_sha,
                      "gate": gate, "group_gate": groups, "accepted": accepted}
        print(f"{name}: gate RMSE {gate['parent']:.2f} -> {gate['candidate']:.2f}, "
              f"{'accepted' if accepted else 'rejected'}", flush=True)
    training_seconds = time.perf_counter() - started
    scoring_started = time.perf_counter()
    parent_hidden = metrics(hidden_rows, predict_baseline("C", parent_path, hidden_rows),
                            "C", [])
    results = {}  # 最后统一读取隐藏标签；候选与最终上线模型分别评分。
    for name, arm in arms.items():
        candidate_hidden = predict_candidate(
            arm["network"], arm["architecture"], hidden_rows, parent, scaler,
            arm["target_mean"], arm["target_scale"], anonymous=True,
            continuity=continuity)
        oracle_hidden = predict_candidate(
            arm["network"], arm["architecture"], hidden_rows, parent, scaler,
            arm["target_mean"], arm["target_scale"], anonymous=False,
            continuity=continuity)
        results[name] = {key: value for key, value in arm.items() if key != "network"}
        results[name]["candidate_hidden"] = metrics(hidden_rows, candidate_hidden, "C", [])
        results[name]["oracle_hidden"] = metrics(hidden_rows, oracle_hidden, "C", [])
        results[name]["selected_hidden"] = (results[name]["candidate_hidden"]
                                            if arm["accepted"] else parent_hidden)
    summary = {"task": "C", "fold": fold, "rounds": rounds,
               "sdk_reference": "1.0.5", "official_submission_artifact": False,
               "training_policy": "NoTrain for rounds 1-9; one fixed candidate in round 10",
               "shared_data": {**shared, "gate_rows": len(gate_rows),
                               "hidden_rows": len(hidden_rows),
                               "hidden_engine_overlap": 0},
               "continuity": {"threshold": threshold, **threshold_report},
               "paper_adaptations": ["仅使用已下发的训练角色行，旧基线数据不入池",
                                     "第十轮固定训练，不让 gate 或封存集调整参数",
                                     "主目标和最终评分为原始 RUL 循环数，不截断为 125",
                                     "论文网络使用 CPU；FSGRI 负例只来自同机合法训练窗口",
                                     "默认逐行匿名预测，已知发动机边界只作诊断"],
               "parent_hidden": parent_hidden, "arms": results,
               "training_seconds": training_seconds,
               "scoring_seconds": time.perf_counter() - scoring_started}
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False,
                                                           indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """从命令行选择整机封存折、固定训练预算和全新输出目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=6, choices=range(11))
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    result = run(options.fold, options.output_root, epochs=options.epochs,
                 batch_size=options.batch_size, learning_rate=options.learning_rate)
    for name, arm in result["arms"].items():
        print(f"{name}: candidate={arm['candidate_hidden']['rmse']:.2f}, "
              f"selected={arm['selected_hidden']['rmse']:.2f}, "
              f"oracle={arm['oracle_hidden']['rmse']:.2f}")


if __name__ == "__main__":
    main()
