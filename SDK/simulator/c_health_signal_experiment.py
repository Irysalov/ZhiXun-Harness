"""C 任务隔离实验：寻找高寿命低估的可观测信号并检验有界纠偏。

同一封存折中，公开设备按整机再分训练与 gate。预测只读输入、当前
父模型输出和已见历史；设备 ID 只参与本地分组、划分及事后统计。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

SDK_ROOT = Path(__file__).resolve().parents[1]  # SDK 工程根目录。
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_kalman_experiment import engine_key  # noqa: E402
from simulator.experiments import load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.c_prediction_smoothing import CausalPredictionSmoother  # noqa: E402
from zhixun_sdk.industrial import load_model, original_modules  # noqa: E402


HIGH_RUL = 150.0  # 剩余寿命至少 150 循环视为高寿命阶段，仅训练和评分用。
LOW_RUL = 60.0  # 训练设备的末期健康参考低于 60 循环。
HISTORY_LENGTHS = (10, 30)  # 只取当前及此前 10/30 行的统计。
MAX_CORRECTION = 40.0  # 单行预测最多修正 40 循环。
DEVICE_RESTART_JUMP = 65.0  # 公开可见折 0 标定的匿名新设备向上跳变门槛。
MIN_GATE_GAIN = 0.5  # gate RMSE 至少改善半个循环才考虑采纳。
MAX_DEVICE_DROP = 8.0  # 任一 gate 设备 RMSE 不得恶化超过八循环。


def split_visible(rows: list[dict], seed: int = 42) -> tuple[list[dict], list[dict]]:
    """在每个 FD 子集内按整台发动机稳定分出约 70% 训练和 30% gate。"""
    devices = defaultdict(list)  # FD 子集到公开发动机键。
    for row in rows:
        key = engine_key(row["id"])
        if key not in devices[key[0]]:
            devices[key[0]].append(key)
    train_devices = set()  # 只供本地拟合的设备键。
    for subset, keys in devices.items():
        ranked = sorted(keys, key=lambda key: hashlib.sha256(
            f"{seed}:{subset}:{key[1]}".encode()).digest())
        train_devices.update(ranked[:max(1, round(len(ranked) * 0.7))])
    train = [row for row in rows if engine_key(row["id"]) in train_devices]
    gate = [row for row in rows if engine_key(row["id"]) not in train_devices]
    if not train or not gate:
        raise ValueError("整机训练或 gate 为空")
    return train, gate


def feature_columns(parent) -> tuple[list[int], list[int]]:
    """从父检查点的结构化路径识别传感器列与工况设置列。"""
    sensors, settings = [], []
    for index, path in enumerate(parent.meta["paths"]):
        root = json.loads(path)[0][1]
        if root == "sensors":
            sensors.append(index)
        elif root == "settings":
            settings.append(index)
    if len(sensors) != 21 or len(settings) != 3:
        raise ValueError("C 的 21 路传感器和三项工况设置未能匹配")
    return sensors, settings


def prepare(rows: list[dict], parent) -> dict:
    """生成当前行、匿名因果历史和原提交版平滑预测；不读取标签。"""
    _, data_module = original_modules("C")
    raw_features = np.asarray([data_module.flatten(row["inputs"])[1] for row in rows], dtype=float)
    normalized = np.clip((raw_features - parent.mean) / parent.scale, -10, 10)
    raw_prediction = np.asarray(parent.predict(raw_features), dtype=float)
    smoother = CausalPredictionSmoother(parent.scale)
    parent_prediction = np.asarray([
        smoother.predict(feature, prediction)
        for feature, prediction in zip(raw_features, raw_prediction)], dtype=float)
    # 父 MLP 的隐层输出与当前预测组成单行基准信号。
    hidden_layer = np.tanh(normalized @ parent.params["w1"] + parent.params["b1"])
    single = np.column_stack((hidden_layer, raw_prediction / 100.0))

    positions = np.arange(len(rows))  # 当前数据流内的行位置。
    segment_start = np.zeros(len(rows), dtype=int)  # 匿名连续段的起始位置。
    for index in range(1, len(rows)):
        new_device = raw_prediction[index] - raw_prediction[index - 1] > DEVICE_RESTART_JUMP
        segment_start[index] = index if new_device else segment_start[index - 1]
    cumulative = np.vstack((np.zeros((1, normalized.shape[1])),
                            np.cumsum(normalized, axis=0)))
    cumulative_square = np.vstack((np.zeros((1, normalized.shape[1])),
                                   np.cumsum(normalized ** 2, axis=0)))
    history_columns = [np.minimum(positions - segment_start + 1, 1000)[:, None] / 100.0]
    for length in HISTORY_LENGTHS:
        start = np.maximum(segment_start, positions - length + 1)
        count = (positions - start + 1)[:, None]
        mean = (cumulative[positions + 1] - cumulative[start]) / count
        variance = (cumulative_square[positions + 1] - cumulative_square[start]) / count - mean ** 2
        history_columns.extend((mean, normalized - normalized[start],
                                np.sqrt(np.maximum(variance, 0))))
        history_columns.append(((raw_prediction - raw_prediction[start]) / 100.0)[:, None])
    historical = np.column_stack((single, *history_columns))
    sensors, settings = feature_columns(parent)
    return {"single": single, "history": historical,
            "sensor": normalized[:, sensors], "setting": normalized[:, settings],
            "prediction": parent_prediction, "raw_prediction": raw_prediction,
            "segment_start": segment_start,
            "anonymous_segments": int(np.sum(segment_start == positions))}


def device_weights(rows: list[dict]) -> np.ndarray:
    """让每台训练发动机对探针和残差回归的总权重相同。"""
    counts = defaultdict(int)
    for row in rows:
        counts[engine_key(row["id"])] += 1
    return np.asarray([len(rows) / (len(counts) * counts[engine_key(row["id"])])
                       for row in rows], dtype=float)


class HealthIndicator:
    """用训练设备构造按工况匹配的健康到失效传感器投影。"""

    def fit(self, prepared: dict, labels: np.ndarray) -> "HealthIndicator":
        """只从训练设备拟合六个工况簇及健康/末期传感器中心。"""
        self.cluster = KMeans(n_clusters=6, random_state=42, n_init=5).fit(prepared["setting"])
        assigned = self.cluster.labels_
        sensor = prepared["sensor"]
        self.references = []  # 每个簇的末期中心和指向健康中心的单位方向。
        for cluster_id in range(6):
            healthy = (assigned == cluster_id) & (labels >= HIGH_RUL)
            failed = (assigned == cluster_id) & (labels < LOW_RUL)
            if healthy.sum() < 20 or failed.sum() < 20:
                healthy = labels >= HIGH_RUL
                failed = labels < LOW_RUL
            healthy_mean = sensor[healthy].mean(axis=0)
            failed_mean = sensor[failed].mean(axis=0)
            direction = healthy_mean - failed_mean
            # 每个工况只保留八路健康与末期差异最大的传感器。
            selected = np.argsort(np.abs(direction))[-8:]
            mask = np.zeros_like(direction)
            mask[selected] = direction[selected]
            self.references.append((failed_mean, mask))
        return self

    def transform(self, prepared: dict) -> np.ndarray:
        """按当前行工况选择训练时的参考方向，输出不使用真实寿命的健康值。"""
        assigned = self.cluster.predict(prepared["setting"])
        health = np.zeros(len(assigned), dtype=float)
        for cluster_id, (failed_mean, direction) in enumerate(self.references):
            selected = assigned == cluster_id
            if selected.any():
                denominator = max(float(direction @ direction), 1e-8)
                health[selected] = ((prepared["sensor"][selected] - failed_mean) @ direction /
                                    denominator)
        return np.clip(health, -1.0, 2.0)[:, None]


def fit_probe(features: np.ndarray, labels: np.ndarray, weights: np.ndarray):
    """拟合标准化的轻量高寿命分类器，标签只来自公开训练设备。"""
    scaler = StandardScaler().fit(features)
    classifier = LogisticRegression(C=0.1, max_iter=300).fit(
        scaler.transform(features), labels, sample_weight=weights)
    return scaler, classifier


def probe_probability(probe, features: np.ndarray) -> np.ndarray:
    """返回当前行处于高寿命阶段的概率，不读取该行真实标签。"""
    scaler, classifier = probe
    return classifier.predict_proba(scaler.transform(features))[:, 1]


def score_probe(rows: list[dict], probabilities: np.ndarray) -> float:
    """仅评分时读取标签，计算整行高寿命识别 AUC。"""
    positive = np.asarray([row["answer"] >= HIGH_RUL for row in rows])
    return float(roc_auc_score(positive, probabilities))


def score_regression(rows: list[dict], predictions: np.ndarray) -> dict:
    """报告整体、早期高寿命与末期低寿命误差。"""
    truth = np.asarray([row["answer"] for row in rows], dtype=float)
    error = predictions - truth
    groups = {"all": np.ones(len(rows), dtype=bool),
              "high": truth >= HIGH_RUL, "low": truth < LOW_RUL}
    return {name: {"rows": int(mask.sum()),
                   "rmse": float(np.sqrt(np.mean(error[mask] ** 2))),
                   "bias": float(np.mean(error[mask]))}
            for name, mask in groups.items() if mask.any()}


def correct(prepared: dict, residual: np.ndarray, high_probability: np.ndarray,
            *, mode: str) -> np.ndarray:
    """测试两种受限修正；高寿命组只在模型自身证据充分时上调。"""
    if mode == "ridge":
        delta = np.clip(residual, -MAX_CORRECTION, MAX_CORRECTION)
    elif mode == "high-confidence":
        confidence = np.clip((high_probability - 0.6) / 0.3, 0, 1)
        delta = confidence * np.clip(residual, 0, MAX_CORRECTION)
    else:
        raise ValueError("未知修正模式")
    return np.maximum(0, prepared["prediction"] + delta)


def gate_decision(rows: list[dict], parent: np.ndarray,
                  candidate: np.ndarray, min_gain: float) -> dict:
    """在整机 gate 上比较总体 RMSE 和任一设备退化，再决定是否采纳。"""
    parent_error = parent - np.asarray([row["answer"] for row in rows], dtype=float)
    candidate_error = candidate - np.asarray([row["answer"] for row in rows], dtype=float)
    parent_rmse = float(np.sqrt(np.mean(parent_error ** 2)))
    candidate_rmse = float(np.sqrt(np.mean(candidate_error ** 2)))
    devices = defaultdict(list)
    for index, row in enumerate(rows):
        devices[engine_key(row["id"])].append(index)
    worst_drop = max(float(np.sqrt(np.mean(candidate_error[indices] ** 2)) -
                           np.sqrt(np.mean(parent_error[indices] ** 2)))
                     for indices in devices.values())
    return {"parent_rmse": parent_rmse, "candidate_rmse": candidate_rmse,
            "worst_device_drop": worst_drop,
            "accepted": parent_rmse - candidate_rmse >= min_gain and
                        worst_drop <= MAX_DEVICE_DROP}


def evaluate(fold: int, score_seed: int, min_gate_gain: float) -> dict:
    """完整执行训练、整机 gate 与封存评分，三者样本互不重叠。"""
    _, _, visible, hidden = load_public("C", fold, score_seed, "task-grouped")
    training, gate = split_visible(visible)
    role_devices = [set(engine_key(row["id"]) for row in rows)
                    for rows in (training, gate, hidden)]
    if any(role_devices[left] & role_devices[right]
           for left in range(3) for right in range(left + 1, 3)):
        raise ValueError("训练、gate 与封存设备发生重叠")
    checkpoint = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(checkpoint))
    prepared = {"train": prepare(training, parent),
                "gate": prepare(gate, parent),
                "hidden": prepare(hidden, parent)}
    boundary_audit = {}  # 设备 ID 仅在历史特征生成后检查误接和误断。
    for role, rows in (("train", training), ("gate", gate), ("hidden", hidden)):
        detected = prepared[role]["segment_start"] == np.arange(len(rows))
        actual = np.asarray([False] + [engine_key(rows[index]["id"]) !=
                                      engine_key(rows[index - 1]["id"])
                                      for index in range(1, len(rows))])
        boundary_audit[role] = {"missed_device_boundaries": int(np.sum(actual & ~detected)),
                                "false_resets_inside_device": int(np.sum(detected[1:] & ~actual[1:])),
                                "actual_boundaries": int(actual.sum())}
    train_labels = np.asarray([row["answer"] for row in training], dtype=float)
    weights = device_weights(training)
    health = HealthIndicator().fit(prepared["train"], train_labels)
    feature_sets = {}
    for role in ("train", "gate", "hidden"):
        current = prepared[role]
        feature_sets[role] = {
            "single": current["single"], "history": current["history"],
            "history_health": np.column_stack((current["history"],
                                                health.transform(current)))}
    probes = {}
    for name in ("single", "history", "history_health"):
        probes[name] = fit_probe(feature_sets["train"][name],
                                 train_labels >= HIGH_RUL, weights)
    probe_scores = {}
    for role, rows in (("gate", gate), ("hidden", hidden)):
        probe_scores[role] = {name: score_probe(
            rows, probe_probability(probe, feature_sets[role][name]))
            for name, probe in probes.items()}
        probe_scores[role]["parent_prediction"] = score_probe(
            rows, prepared[role]["raw_prediction"])

    # 残差模型只拟合训练设备；两个纠偏模式共用同一回归器和分类器。
    residual_scaler = StandardScaler().fit(feature_sets["train"]["history_health"])
    residual_model = Ridge(alpha=100.0).fit(
        residual_scaler.transform(feature_sets["train"]["history_health"]),
        train_labels - prepared["train"]["prediction"], sample_weight=weights)
    candidates = {}
    for role in ("gate", "hidden"):
        current = prepared[role]
        residual = residual_model.predict(
            residual_scaler.transform(feature_sets[role]["history_health"]))
        high_probability = probe_probability(probes["history_health"],
                                             feature_sets[role]["history_health"])
        candidates[role] = {mode: correct(current, residual, high_probability, mode=mode)
                            for mode in ("ridge", "high-confidence")}
    decisions = {mode: gate_decision(gate, prepared["gate"]["prediction"],
                                    candidates["gate"][mode], min_gate_gain)
                 for mode in candidates["gate"]}
    eligible = [mode for mode, decision in decisions.items() if decision["accepted"]]
    selected_mode = min(eligible, key=lambda mode: decisions[mode]["candidate_rmse"]) if eligible else "parent"
    hidden_scores = {"parent": score_regression(hidden, prepared["hidden"]["prediction"])}
    for mode, prediction in candidates["hidden"].items():
        hidden_scores[mode] = score_regression(hidden, prediction)
    return {"fold": fold, "score_seed": score_seed,
            "devices": {role: len(devices) for role, devices in
                        zip(("train", "gate", "hidden"), role_devices)},
            "rows": {"train": len(training), "gate": len(gate), "hidden": len(hidden)},
            "anonymous_segments": {role: prepared[role]["anonymous_segments"]
                                   for role in prepared},
            "boundary_audit": boundary_audit,
            "probe_auc": probe_scores, "gate": decisions, "selected_mode": selected_mode,
            "hidden": hidden_scores,
            "selected_hidden": hidden_scores[selected_mode]}


def main() -> None:
    """运行预定整机封存折，并把完整结果保存在提交目录外。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 4, 6))
    parser.add_argument("--score-seed", type=int, default=20261123,
                        help="模拟平台整机封存划分的随机种子")
    parser.add_argument("--min-gate-gain", type=float, default=MIN_GATE_GAIN,
                        help="gate 最小 RMSE 改善量，单位为循环")
    parser.add_argument("--output", type=Path,
                        default=SDK_ROOT.parents[1] / "_experiments" / "c-health-signals" / "results.json")
    args = parser.parse_args()
    if args.min_gate_gain < 0:
        parser.error("gate 最小改善量不能为负")
    results = {"design": "C health signals from visible devices; whole-engine gate and seal",
               "high_rul": HIGH_RUL, "history_lengths": HISTORY_LENGTHS,
               "max_correction": MAX_CORRECTION,
               "device_restart_jump": DEVICE_RESTART_JUMP,
               "score_seed": args.score_seed, "min_gate_gain": args.min_gate_gain,
               "folds": []}
    for fold in args.folds:
        result = evaluate(fold, args.score_seed, args.min_gate_gain)
        results["folds"].append(result)
        print(f"折 {fold:02d}：高寿命 AUC 单行 {result['probe_auc']['hidden']['single']:.3f}，"
              f"历史 {result['probe_auc']['hidden']['history']:.3f}，"
              f"健康指标 {result['probe_auc']['hidden']['history_health']:.3f}；"
              f"gate 选择 {result['selected_mode']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"结果：{args.output}", flush=True)


if __name__ == "__main__":
    main()
