"""C 任务的可选 L 型树模型：工况归一化、因果统计特征与梯度提升。"""

from __future__ import annotations

import argparse
from io import BytesIO
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor


FORMAT = "zhixun.c-l-tree.v1"
LAGS = (1, 5, 10, 20, 40, 59)
FEATURE_COUNT = 534


def _observation(inputs: dict) -> np.ndarray:
    """读取一行 C 传感器；三项工况加二十一项传感器必须是有限数。"""
    settings = inputs.get("settings")
    sensors = inputs.get("sensors")
    if (not isinstance(settings, list) or len(settings) != 3 or
            not isinstance(sensors, list) or len(sensors) != 21):
        raise ValueError("C 输入必须包含三项 settings 和二十一项 sensors")
    values = settings + sensors
    if any(type(value) not in (int, float) for value in values):
        raise ValueError("C 传感器输入必须是数值")
    array = np.asarray(values, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError("C 传感器输入必须是有限数")
    return array


def _observed_window(inputs: dict) -> np.ndarray:
    """仅使用输入明确提供的过去窗口；未提供时按当前单行训练与预测。"""
    current = _observation(inputs)
    if "window" not in inputs:
        return current[None, :]
    frames = inputs["window"]
    if not isinstance(frames, list) or not 1 <= len(frames) <= 60:
        raise ValueError("C window 必须是以当前行为终点的 1..60 个已观察时点")
    window = np.asarray([_observation(frame) for frame in frames], dtype=np.float64)
    if not np.array_equal(window[-1], current):
        raise ValueError("C window 的最后一行必须等于当前输入")
    return window


def _fit_normalizer(observations: np.ndarray) -> dict[str, np.ndarray]:
    """只用本次获准训练池拟合工况聚类和各工况下的传感器尺度。"""
    mean = observations.mean(axis=0)
    scale = np.maximum(observations.std(axis=0), 1e-6)
    settings = (observations[:, :3] - mean[:3]) / scale[:3]
    cluster_count = min(6, len(np.unique(settings, axis=0)))
    clusters = KMeans(n_clusters=cluster_count, n_init=10, random_state=42).fit(settings)
    sensor_means = []  # 每个工况组的 21 维传感器均值。
    sensor_scales = []  # 每个工况组的标准差，避免小组出现零方差。
    for group in range(cluster_count):
        selected = observations[clusters.labels_ == group, 3:]
        sensor_means.append(selected.mean(axis=0))
        sensor_scales.append(np.maximum(selected.std(axis=0), np.maximum(scale[3:] * .01, 1e-6)))
    return {"mean": mean.astype(np.float32), "scale": scale.astype(np.float32),
            "centers": clusters.cluster_centers_.astype(np.float32),
            "sensor_means": np.asarray(sensor_means, dtype=np.float32),
            "sensor_scales": np.asarray(sensor_scales, dtype=np.float32)}


def _normalize(window: np.ndarray, normalizer: dict[str, np.ndarray]) -> np.ndarray:
    """按当前工况匹配训练池内的尺度，不读取 gate 或封存数据拟合统计量。"""
    values = np.asarray(window, dtype=np.float32)
    normalized = (values - normalizer["mean"]) / normalizer["scale"]
    distance = ((normalized[:, None, :3] - normalizer["centers"][None, :, :]) ** 2).sum(axis=2)
    groups = distance.argmin(axis=1)
    normalized[:, 3:] = ((values[:, 3:] - normalizer["sensor_means"][groups]) /
                         normalizer["sensor_scales"][groups])
    return np.clip(normalized, -10, 10)


def _features(window: np.ndarray, normalizer: dict[str, np.ndarray]) -> np.ndarray:
    """得到当前 24 维、三档因果统计量和六档过去差分，共 534 维。"""
    values = _normalize(window, normalizer)
    feature = np.zeros(FEATURE_COUNT, dtype=np.float32)
    feature[:24] = values[-1]
    for index, length in enumerate((10, 30, 60)):
        segment = values[-length:].astype(np.float64)
        average = segment.mean(axis=0)
        spread = segment.std(axis=0)
        if len(segment) > 1:
            time_index = np.arange(len(segment), dtype=np.float64)
            centered = time_index - time_index.mean()
            slope = (centered[:, None] * (segment - average)).sum(axis=0) / (centered ** 2).sum()
        else:
            slope = np.zeros(24, dtype=np.float64)
        offset = 24 + 72 * index
        feature[offset:offset + 72] = np.concatenate((average, spread, slope))
    for index, lag in enumerate(LAGS):
        if len(values) <= lag:
            continue
        past = values[-lag - 1]
        offset = 240 + 49 * index
        feature[offset:offset + 24] = past
        feature[offset + 24:offset + 48] = values[-1] - past
        feature[offset + 48] = 1
    return feature


def is_tree_checkpoint(path: Path) -> bool:
    """只检查检查点格式标识，供原 MLP 与树模型共用的预测入口分派。"""
    with np.load(path, allow_pickle=False) as content:
        return json.loads(str(content["metadata"])).get("format") == FORMAT


class CTreeModel:
    """保存同一个工况归一化器与 HGB 回归器，并逐行输出剩余循环数。"""

    def __init__(self, metadata: dict, normalizer: dict[str, np.ndarray], estimator):
        """绑定来自同一合法训练池的模型和统计量。"""
        if metadata.get("format") != FORMAT or estimator.n_features_in_ != FEATURE_COUNT:
            raise ValueError("C 树检查点格式或特征宽度不匹配")
        self.meta = metadata
        self.normalizer = normalizer
        self.estimator = estimator

    def predict_rows(self, rows: list[dict]) -> np.ndarray:
        """逐行构造与实际 SDK 输入一致的特征，返回非负 RUL 预测。"""
        if not rows:
            return np.empty(0, dtype=np.float64)
        matrix = np.asarray([_features(_observed_window(row["inputs"]), self.normalizer)
                             for row in rows], dtype=np.float32)
        return np.maximum(0, self.estimator.predict(matrix))

    def save(self, path: Path) -> None:
        """把模型和归一化参数写入 SDK 要求的单个 checkpoint.npz。"""
        buffer = BytesIO()
        joblib.dump(self.estimator, buffer, compress=3)
        np.savez_compressed(path, metadata=json.dumps(self.meta, ensure_ascii=False),
                            estimator=np.frombuffer(buffer.getvalue(), dtype=np.uint8),
                            **self.normalizer)

    @classmethod
    def load(cls, path: Path) -> CTreeModel:
        """从本项目产生的树检查点还原模型，并校验格式。"""
        with np.load(path, allow_pickle=False) as content:
            metadata = json.loads(str(content["metadata"]))
            normalizer = {key: content[key] for key in
                          ("mean", "scale", "centers", "sensor_means", "sensor_scales")}
            estimator = joblib.load(BytesIO(content["estimator"].tobytes()))
        return cls(metadata, normalizer, estimator)


def train_tree(train_path: Path, parent_path: Path, output: Path,
               epochs: int, learning_rate: float, stage_id: str) -> dict:
    """从平台父产物进入本轮，随机拟合 L 树并保存可核验的训练报告。"""
    from .industrial import load_model

    rows = [json.loads(line) for line in train_path.read_text(encoding="utf-8").splitlines() if line]
    if not rows or len({row["id"] for row in rows}) != len(rows):
        raise ValueError("C 树训练池不能为空或含重复 ID")
    if not 1 <= epochs <= 10000 or not 0 < learning_rate <= 1:
        raise ValueError("C 树训练参数超出训练器范围")
    parent = load_model("C", str(parent_path))
    observations = np.asarray([_observation(row["inputs"]) for row in rows], dtype=np.float64)
    labels = np.asarray([row["answer"] for row in rows], dtype=np.float64)
    if not np.isfinite(labels).all() or (labels < 0).any():
        raise ValueError("C 树训练标签必须是非负有限循环数")
    normalizer = _fit_normalizer(observations)
    matrix = np.asarray([_features(_observed_window(row["inputs"]), normalizer) for row in rows],
                        dtype=np.float32)
    estimator = HistGradientBoostingRegressor(
        loss="squared_error", learning_rate=learning_rate, max_leaf_nodes=31,
        min_samples_leaf=50, l2_regularization=1.0, max_bins=255,
        random_state=42, early_stopping=False, max_iter=epochs)
    estimator.fit(matrix, labels)
    metadata = {"format": FORMAT, "profile": "C", "task": "regression",
                "model_type": "c-l-tree", "paths": parent.meta["paths"],
                "steps": parent.meta["steps"] + estimator.n_iter_,
                "epochs": parent.meta["epochs"] + estimator.n_iter_,
                "parent_weights_reused": False, "feature_count": FEATURE_COUNT,
                "training_input_mode": "match_prediction"}
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "checkpoint.npz"
    CTreeModel(metadata, normalizer, estimator).save(checkpoint)
    report = {"profile": "C", "task": "regression", "model_type": "c-l-tree",
              "stage_id": stage_id, "train_rows": len(rows), "initial_steps": parent.meta["steps"],
              "initial_epochs": parent.meta["epochs"], "final_steps": metadata["steps"],
              "final_epochs": metadata["epochs"], "completed_epochs": estimator.n_iter_,
              "requested_epochs": epochs, "learning_rate": learning_rate,
              "parent_weights_reused": False, "normalization_fitted_rows": len(rows),
              "training_input_mode": "match_prediction", "batch_size_used": False}
    (output / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                           encoding="utf-8")
    return report


def main() -> None:
    """供 Target 在独立子进程里训练，仍遵守本轮工作目录和时间限制。"""
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--stage-id", required=True)
    args = parser.parse_args()
    train_tree(args.train, args.parent, args.output, args.epochs,
               args.learning_rate, args.stage_id)


if __name__ == "__main__":
    main()
