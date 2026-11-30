"""C 任务轻量方法对照：只在模拟器中训练，不修改提交镜像或官方 SDK。

参考 Barry 与 Hafsi 的寿命分布平衡和特征投票思路，以及 Zhou 等人的
预测轨迹角度思路。这里检验的是适配赛事逐行 RMSE 的简化实现，不宣称复现论文网络。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import kendalltau, pearsonr, spearmanr
import torch
from torch.nn import functional as functional

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_dual_mixer import ParentMLP, parent_features  # noqa: E402
from simulator.c_dual_mixer_experiment import prepare_public_stream  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_rows  # noqa: E402
from zhixun_sdk.monitoring import metrics  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402

ARMS = ("ordinary", "rul-balanced", "spearman-nine", "vote-nine", "trajectory-angle")
RUL_BOUNDS = (30, 60, 120)  # 仅按获准训练行的真实剩余循环数划分采样区间。
FEATURE_COUNT = 9  # 两种特征筛选均保留九个传感器，三项工况设置始终保留。
PAIR_GAP = 5  # 轨迹项比较同一发动机相距五个循环的两个训练时点。
ANGLE_WEIGHT = 0.3  # 角度项相对标准化 MSE 的预设权重，不用 gate 调整。
GATE_GRID = tuple((epochs, learning_rate) for epochs in (30, 100, 200)
                  for learning_rate in (.0002, .001, .002))


def row_labels(rows: list[dict]) -> np.ndarray:
    """从已指定用途的行中读取真实 RUL；仅在训练或最终评分步骤调用。"""
    return np.asarray([row["answer"] for row in rows], dtype=np.float32)


def score_rows(rows: list[dict], outputs: list[dict]) -> dict:
    """按比赛单位计算总体、四个寿命区间及四种工况的误差。"""
    result = metrics(rows, outputs, "C", [])
    values = np.asarray([item["outputs"]["value"] for item in outputs])
    truth = row_labels(rows)
    groups = {"rul_bins": {}, "fd_groups": {}}
    bin_indices = np.digitize(truth, RUL_BOUNDS)
    for index, label in enumerate(("<30", "30-59", "60-119", ">=120")):
        mask = bin_indices == index
        if np.any(mask):
            groups["rul_bins"][label] = {"rows": int(mask.sum()),
                                         "rmse": float(np.sqrt(np.mean((values[mask] - truth[mask]) ** 2)))}
    for fd in sorted({row["id"].split("_")[0] for row in rows}):
        mask = np.asarray([row["id"].startswith(fd + "_") for row in rows])
        groups["fd_groups"][fd] = {"rows": int(mask.sum()),
                                    "rmse": float(np.sqrt(np.mean((values[mask] - truth[mask]) ** 2)))}
    return {"rmse": result["rmse"], "mae": result["mae"], **groups}


def sampled_rul_probabilities(labels: np.ndarray) -> tuple[np.ndarray, dict]:
    """四个 RUL 区间等概率抽样；每个 epoch 的样本总数仍等于训练行数。"""
    bins = np.digitize(labels, RUL_BOUNDS)
    counts = np.bincount(bins, minlength=4)
    if np.any(counts == 0):
        raise ValueError("训练池未覆盖预设的四个寿命区间")
    probabilities = (1.0 / counts[bins]).astype(np.float64)
    probabilities /= probabilities.sum()
    return probabilities, {name: int(count) for name, count in zip(
        ("<30", "30-59", "60-119", ">=120"), counts)}


def selected_sensors(rows: list[dict]) -> dict:
    """只用训练发动机计算三种相关性，返回 Spearman 与投票各自的九列。

    每台发动机最多等间隔取 48 个循环，各机先独立计分再取中位数，
    避免长寿命发动机凭行数支配筛选结果。Kendall 只处理这 48 个点。
    """
    by_engine = defaultdict(list)  # 已获准训练的发动机到其行位置。
    for index, row in enumerate(rows):
        engine = _engine_id(row["id"])
        if engine is None:
            raise ValueError("特征投票需要可识别的训练发动机编号")
        by_engine[engine].append(index)
    sensors = np.asarray([row["inputs"]["sensors"] for row in rows], dtype=np.float64)
    labels = row_labels(rows).astype(np.float64)
    evidence = {name: [[] for _ in range(sensors.shape[1])]
                for name in ("pearson", "spearman", "kendall")}
    for positions in by_engine.values():
        chosen = np.asarray(positions)[np.linspace(0, len(positions) - 1,
                                                  min(48, len(positions)), dtype=int)]
        if len(chosen) < 6:
            continue
        for column in range(sensors.shape[1]):
            x, y = sensors[chosen, column], labels[chosen]
            if np.ptp(x) < 1e-12:
                continue
            for name, test in (("pearson", pearsonr), ("spearman", spearmanr),
                               ("kendall", kendalltau)):
                correlation = float(test(x, y).statistic)
                if math.isfinite(correlation):
                    evidence[name][column].append(abs(correlation))
    strengths = {name: np.asarray([np.median(values) if values else 0.0
                                   for values in columns])
                 for name, columns in evidence.items()}
    rankings = {name: np.argsort(-values, kind="stable")
                for name, values in strengths.items()}
    vote_counts = np.zeros(sensors.shape[1], dtype=int)
    rank_sum = np.zeros(sensors.shape[1], dtype=int)
    for order in rankings.values():
        vote_counts[order[:FEATURE_COUNT]] += 1
        rank_sum[order] += np.arange(len(order))
    voted = sorted(range(sensors.shape[1]),
                   key=lambda index: (-vote_counts[index], rank_sum[index], index))[:FEATURE_COUNT]
    return {"spearman": sorted(map(int, rankings["spearman"][:FEATURE_COUNT])),
            "vote": sorted(voted),
            "votes": {str(index): int(vote_counts[index]) for index in voted},
            "engines": len(by_engine)}


def trajectory_pairs(rows: list[dict]) -> np.ndarray:
    """只连接同一台训练发动机中相距五循环的行，绝不跨设备拼接。"""
    by_engine = defaultdict(dict)  # 发动机到循环号与训练行位置。
    for position, row in enumerate(rows):
        engine = _engine_id(row["id"])
        if engine is None:
            raise ValueError("轨迹角度需要可识别的训练发动机编号")
        cycle = int(row["id"].rsplit("_c", 1)[1])
        by_engine[engine][cycle] = position
    pairs = [(earlier, cycles[cycle + PAIR_GAP])
             for cycles in by_engine.values()
             for cycle, earlier in cycles.items() if cycle + PAIR_GAP in cycles]
    if not pairs:
        raise ValueError("训练池中没有同机连续轨迹")
    return np.asarray(pairs, dtype=np.int64)


def predict_network(network: ParentMLP, features: torch.Tensor,
                    parent) -> list[dict]:
    """按原 SDK 单行目标输出非负循环数；特征掩码由调用者预先应用。"""
    network.eval()
    predicted = []
    with torch.no_grad():
        for batch in features.split(512):
            values = (network(batch).numpy() * parent.meta["target_scale"] +
                      parent.meta["target_mean"])
            predicted.extend({"outputs": {"value": float(max(0, value))}}
                             for value in values)
    return predicted


def masked_features(features: torch.Tensor, chosen: list[int] | None) -> torch.Tensor:
    """仅屏蔽未选传感器；零值代表父检查点的均值，输入仍保持 24 维。"""
    if chosen is None:
        return features
    result = features.clone()
    excluded = sorted(set(range(21)) - set(chosen))
    result[:, excluded] = 0
    return result


def fit_candidate(parent, features: torch.Tensor, labels: np.ndarray,
                  arm: str, pairs: np.ndarray, probabilities: np.ndarray,
                  *, epochs: int, batch_size: int, learning_rate: float) -> tuple[ParentMLP, dict]:
    """同父权重、同优化器和训练预算；只切换一种待检验的训练机制。"""
    torch.manual_seed(42)
    network = ParentMLP(parent)
    optimizer = torch.optim.AdamW(network.parameters(), lr=learning_rate, weight_decay=.01)
    target = torch.from_numpy((labels - parent.meta["target_mean"]) /
                              parent.meta["target_scale"])
    started = time.perf_counter()
    first_loss = last_loss = None
    for epoch in range(epochs):
        random = np.random.default_rng(42 + epoch)  # 各组使用相同的普通样本顺序种子。
        order = (random.choice(len(labels), size=len(labels), replace=True, p=probabilities)
                 if arm == "rul-balanced" else random.permutation(len(labels)))
        network.train()
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start:start + batch_size]
            optimizer.zero_grad(set_to_none=True)
            loss = functional.mse_loss(network(features[indices]), target[indices])
            if arm == "trajectory-angle":
                chosen_pairs = pairs[random.integers(0, len(pairs), size=min(64, len(indices)))]
                left, right = chosen_pairs[:, 0], chosen_pairs[:, 1]
                predicted_change = ((network(features[right]) - network(features[left])) *
                                    parent.meta["target_scale"])
                actual_change = torch.from_numpy(labels[right] - labels[left])
                interval = torch.full_like(predicted_change, float(PAIR_GAP))
                predicted_vector = torch.stack((interval, predicted_change), dim=1)
                actual_vector = torch.stack((interval, actual_change), dim=1)
                angle_loss = (1 - functional.cosine_similarity(predicted_vector,
                                                                actual_vector)).mean()
                loss = loss + ANGLE_WEIGHT * angle_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5)
            optimizer.step()
            total_loss += float(loss.detach()) * len(indices)
        last_loss = total_loss / len(labels)
        if first_loss is None:
            first_loss = last_loss
        if not math.isfinite(last_loss):
            raise ValueError("训练损失出现非有限值")
    return network, {"epochs": epochs, "learning_rate": learning_rate,
                     "batch_size": batch_size, "optimizer": "AdamW",
                     "first_loss": first_loss, "last_loss": last_loss,
                     "training_seconds": time.perf_counter() - started}


def engine_bootstrap(rows: list[dict], parent_outputs: list[dict],
                     candidate_outputs: list[dict], seed: int) -> dict:
    """按 FD 分层、有放回抽取完整 gate 发动机，测量父/候选 RMSE 收益的波动。"""
    groups = defaultdict(list)  # 每台 gate 发动机的所有行一起进入重采样。
    for position, row in enumerate(rows):
        engine = _engine_id(row["id"])
        if engine is None:
            raise ValueError("逐发动机门控需要可识别的 gate 编号")
        groups[engine].append(position)
    labels = row_labels(rows)
    parent_values = np.asarray([item["outputs"]["value"] for item in parent_outputs])
    candidate_values = np.asarray([item["outputs"]["value"] for item in candidate_outputs])
    sums = {engine: (len(positions),
                     float(np.sum((parent_values[positions] - labels[positions]) ** 2)),
                     float(np.sum((candidate_values[positions] - labels[positions]) ** 2)))
            for engine, positions in groups.items()}
    by_fd = defaultdict(list)
    for engine in groups:
        by_fd[engine.split(":")[0]].append(engine)
    random = np.random.default_rng(seed)
    improvements = []
    for _ in range(500):
        chosen = [engine for engines in by_fd.values()
                  for engine in random.choice(engines, size=len(engines), replace=True)]
        count = sum(sums[engine][0] for engine in chosen)
        parent_rmse = math.sqrt(sum(sums[engine][1] for engine in chosen) / count)
        candidate_rmse = math.sqrt(sum(sums[engine][2] for engine in chosen) / count)
        improvements.append((parent_rmse - candidate_rmse) / parent_rmse)
    return {"gate_engines": len(groups), "lower_5pct_gain": float(np.quantile(improvements, .05)),
            "gain_probability": float(np.mean(np.asarray(improvements) > 0))}


def dataset_digest(rows: list[dict]) -> str:
    """记录用途固定后的样本身份摘要，不在结果文件复制原始数据。"""
    return hashlib.sha256("\n".join(sorted(row["id"] for row in rows)).encode()).hexdigest()


def run_fold(fold: int, output_root: Path, *, epochs: int,
             batch_size: int, learning_rate: float) -> dict:
    """固定整机封存折，先完成全部训练与 gate，再一次性读取封存标签评分。"""
    training, gate, hidden, rounds = prepare_public_stream(fold)
    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    labels = row_labels(training)
    train_features = torch.from_numpy(parent_features(training, parent))
    gate_features = torch.from_numpy(parent_features(gate, parent))
    probabilities, bin_counts = sampled_rul_probabilities(labels)
    sensors = selected_sensors(training)
    pairs = trajectory_pairs(training)
    parent_gate = predict_rows("C", parent_path, gate)
    parent_network = ParentMLP(parent)
    torch_parent = predict_network(parent_network, gate_features, parent)
    parent_delta = max(abs(left["outputs"]["value"] - right["outputs"]["value"])
                       for left, right in zip(parent_gate, torch_parent))
    if parent_delta > .001:
        raise ValueError(f"PyTorch 父模型与原检查点预测不一致：{parent_delta}")
    trained = {}  # 每组训练后的网络，仅留在内存直到 gate 决策完成。
    results = {}
    for arm in ARMS:
        if arm == "vote-nine" and sensors["vote"] == sensors["spearman"]:
            trained[arm] = trained["spearman-nine"]
            results[arm] = deepcopy(results["spearman-nine"])
            results[arm]["same_training_as"] = "spearman-nine"
            print(f"C fold {fold:02d} vote-nine: 与 spearman-nine 选择相同传感器，复用结果",
                  flush=True)
            continue
        chosen = (sensors["spearman"] if arm == "spearman-nine" else
                  sensors["vote"] if arm == "vote-nine" else None)
        network, report = fit_candidate(
            parent, masked_features(train_features, chosen), labels, arm,
            pairs, probabilities, epochs=epochs, batch_size=batch_size,
            learning_rate=learning_rate)
        candidate_gate = predict_network(network, masked_features(gate_features, chosen), parent)
        ordinary_gate = local_gate("C", gate, parent_gate, candidate_gate, [], report, None)
        fd_gate = group_guard("C", gate, parent_gate, candidate_gate)
        bootstrap = engine_bootstrap(gate, parent_gate, candidate_gate, 20261128 + fold)
        normal_accept = bool(ordinary_gate["accepted"] and fd_gate["accepted"])
        trained[arm] = (network, chosen)
        results[arm] = {"training": report, "feature_indices": chosen,
                        "gate": {"parent_rmse": ordinary_gate["parent"],
                                 "candidate_rmse": ordinary_gate["candidate"],
                                 "relative_gain": ordinary_gate["gain"],
                                 "fd_macro_gain": fd_gate.get("group_macro_gain"),
                                 "fd_worst_gain": fd_gate.get("worst_group_gain"),
                                 "standard_accept": normal_accept,
                                 "bootstrap": bootstrap,
                                 "risk_accept": normal_accept and bootstrap["lower_5pct_gain"] > 0},
                        "gate_details": score_rows(gate, candidate_gate)}
        arm_root = output_root / f"fold-{fold:02d}" / arm
        arm_root.mkdir(parents=True)
        np.savez_compressed(arm_root / "experimental_weights.npz",
                            **{name: value.detach().numpy()
                               for name, value in network.state_dict().items()})
        print(f"C fold {fold:02d} {arm}: gate {ordinary_gate['parent']:.2f} -> "
              f"{ordinary_gate['candidate']:.2f}", flush=True)
    parent_hidden = predict_rows("C", parent_path, hidden)
    hidden_features = torch.from_numpy(parent_features(hidden, parent))
    baseline = score_rows(hidden, parent_hidden)
    for arm, (network, chosen) in trained.items():
        candidate_hidden = predict_network(network, masked_features(hidden_features, chosen), parent)
        candidate_score = score_rows(hidden, candidate_hidden)
        results[arm]["hidden_candidate"] = candidate_score
        results[arm]["hidden_selected_standard_rmse"] = (
            candidate_score["rmse"] if results[arm]["gate"]["standard_accept"] else baseline["rmse"])
        results[arm]["hidden_selected_risk_rmse"] = (
            candidate_score["rmse"] if results[arm]["gate"]["risk_accept"] else baseline["rmse"])
    summary = {"fold": fold, "rounds": rounds, "task": "C", "sdk_reference": "1.0.5",
               "experiment_only": True, "parent_checkpoint_sha256": "sha256:" +
               hashlib.sha256(parent_path.read_bytes()).hexdigest(),
               "parent_torch_max_prediction_delta": parent_delta,
               "data": {"training_rows": len(training), "gate_rows": len(gate),
                        "hidden_rows": len(hidden),
                        "training_ids_sha256": dataset_digest(training),
                        "gate_ids_sha256": dataset_digest(gate),
                        "hidden_ids_sha256": dataset_digest(hidden),
                        "training_rul_bins": bin_counts, "trajectory_pairs": len(pairs)},
               "sensors": sensors, "parent_gate": score_rows(gate, parent_gate),
               "parent_hidden": baseline, "arms": results}
    path = output_root / f"fold-{fold:02d}.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def run_gate_grid_fold(fold: int, output_root: Path, *, batch_size: int) -> dict:
    """固定九组常见续训预算，只比较当前 gate 与逐发动机稳定性门控。"""
    training, gate, hidden, _ = prepare_public_stream(fold)
    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    labels = row_labels(training)
    train_features = torch.from_numpy(parent_features(training, parent))
    gate_features = torch.from_numpy(parent_features(gate, parent))
    parent_gate = predict_rows("C", parent_path, gate)
    candidates = {}  # 参数网格在读取封存评分之前全部完成训练和 gate 判断。
    for epochs, learning_rate in GATE_GRID:
        name = f"e{epochs}-lr{learning_rate:g}"
        network, report = fit_candidate(parent, train_features, labels, "ordinary",
                                        np.empty((0, 2), dtype=int), np.empty(0),
                                        epochs=epochs, batch_size=batch_size,
                                        learning_rate=learning_rate)
        candidate_gate = predict_network(network, gate_features, parent)
        decision = local_gate("C", gate, parent_gate, candidate_gate, [], report, None)
        fd_decision = group_guard("C", gate, parent_gate, candidate_gate)
        bootstrap = engine_bootstrap(gate, parent_gate, candidate_gate, 20261128 + fold)
        standard_accept = bool(decision["accepted"] and fd_decision["accepted"])
        candidates[name] = {"network": network, "report": report,
                            "gate_parent_rmse": decision["parent"],
                            "gate_candidate_rmse": decision["candidate"],
                            "fd_macro_gain": fd_decision.get("group_macro_gain"),
                            "fd_worst_gain": fd_decision.get("worst_group_gain"),
                            "standard_accept": standard_accept,
                            "risk_accept": standard_accept and bootstrap["lower_5pct_gain"] > 0,
                            "bootstrap": bootstrap}
        print(f"C gate fold {fold:02d} {name}: {decision['parent']:.2f} -> "
              f"{decision['candidate']:.2f}, standard={standard_accept}", flush=True)
    parent_hidden = predict_rows("C", parent_path, hidden)
    hidden_features = torch.from_numpy(parent_features(hidden, parent))
    parent_hidden_rmse = score_rows(hidden, parent_hidden)["rmse"]
    results = {}  # 封存分数只用于分析两种预定规则，不再改变参数网格。
    for name, candidate in candidates.items():
        estimated = predict_network(candidate["network"], hidden_features, parent)
        hidden_rmse = score_rows(hidden, estimated)["rmse"]
        results[name] = {key: value for key, value in candidate.items() if key != "network"}
        results[name]["hidden_candidate_rmse"] = hidden_rmse
        results[name]["hidden_selected_standard_rmse"] = (
            hidden_rmse if candidate["standard_accept"] else parent_hidden_rmse)
        results[name]["hidden_selected_risk_rmse"] = (
            hidden_rmse if candidate["risk_accept"] else parent_hidden_rmse)
    return {"fold": fold, "parent_hidden_rmse": parent_hidden_rmse,
            "training_rows": len(training), "gate_rows": len(gate),
            "hidden_rows": len(hidden), "candidates": results}


def main() -> None:
    """按预定折号依次运行，完整结果写入模拟器专用目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=[0, 4, 10])
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=.001)
    parser.add_argument("--gate-grid", action="store_true",
                        help="运行九组固定参数候选，单独比较两种门控判断")
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    if (any(fold not in range(11) for fold in options.folds) or
            len(set(options.folds)) != len(options.folds) or options.epochs < 1 or
            options.batch_size < 1 or options.learning_rate <= 0):
        parser.error("折号需在 0..10 且不重复，训练参数必须为正数")
    options.output_root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    if options.gate_grid:
        grid_folds = [run_gate_grid_fold(fold, options.output_root,
                                        batch_size=options.batch_size)
                      for fold in options.folds]
        grid_summary = {"experiment": "c-gate-grid", "folds": options.folds,
                        "grid": [{"epochs": epochs, "learning_rate": rate}
                                 for epochs, rate in GATE_GRID],
                        "batch_size": options.batch_size,
                        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                        "total_seconds": time.perf_counter() - started,
                        "results": grid_folds}
        (options.output_root / "summary.json").write_text(
            json.dumps(grid_summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return
    folds = [run_fold(fold, options.output_root, epochs=options.epochs,
                      batch_size=options.batch_size,
                      learning_rate=options.learning_rate) for fold in options.folds]
    summary = {"experiment": "c-lightweight-methods", "folds": options.folds,
               "epochs": options.epochs, "batch_size": options.batch_size,
               "learning_rate": options.learning_rate,
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "total_seconds": time.perf_counter() - started,
               "results": [{"fold": result["fold"],
                            "parent_hidden_rmse": result["parent_hidden"]["rmse"],
                            "arms": {name: {"candidate_hidden_rmse": arm["hidden_candidate"]["rmse"],
                                            "standard_selected_rmse": arm["hidden_selected_standard_rmse"],
                                            "risk_selected_rmse": arm["hidden_selected_risk_rmse"],
                                            "gate": arm["gate"]}
                                     for name, arm in result["arms"].items()}}
                           for result in folds]}
    (options.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
