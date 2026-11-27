"""B 任务的因果长历史修正与已授权训练轨迹匹配。"""

from collections import defaultdict
import json
import math
import re

import numpy as np


HISTORY_LENGTH = 64  # 单次预测最多保留 64 条已经到达的匿名快照。
MATCH_LENGTH = 24  # 相似匹配最多比较最近 24 条，不等待未来快照。
MIN_HISTORY = 8  # 历史不足时只使用原工业模型预测。
MAX_REFERENCE_ROWS = 2048  # 检查点中参考轨迹的上限，控制体积与 CPU 开销。
BEARING_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")
HEALTH_FIELDS = {"rms", "band1_energy_0_2k"}


def _bearing_segments(ids):
    """从训练池 ID 还原每根轴承的连续快照段，返回段名与行下标。"""
    grouped = defaultdict(list)  # 轴承名到本次获准训练行的快照号和行下标。
    for index, identity in enumerate(ids):
        match = BEARING_ID.fullmatch(identity)
        if match:
            grouped[match.group(1)].append((int(match.group(2)), index))
    segments = []  # 每一段内快照号严格连续，段与段之间不借用历史。
    for bearing, snapshots in sorted(grouped.items()):
        current = []
        previous = None
        for snapshot, index in sorted(snapshots):
            if current and snapshot != previous + 1:
                segments.append((bearing, current))
                current = []
            current.append(index)
            previous = snapshot
        if current:
            segments.append((bearing, current))
    return segments


def _project_prediction(predictions):
    """把过去各次 RUL 预测按已过去的快照数折算到当前时刻。"""
    aligned = [prediction - elapsed for elapsed, prediction in enumerate(reversed(predictions))]
    return float(np.median(aligned))


def _health_indices(paths):
    """选择两个振动方向的 RMS 与低频能量，不把 ID 或寿命拼入特征。"""
    chosen = []
    for index, path in enumerate(paths):
        parts = json.loads(path)
        if (len(parts) >= 3 and parts[-2][1] in ("horizontal", "vertical") and
                parts[-1][1] in HEALTH_FIELDS):
            chosen.append(index)
    if len(chosen) != 4:
        raise ValueError("B similarity requires two-channel RMS and low-frequency energy")
    return chosen


def _health_values(features, indices, center, scale):
    """将当前及参考快照投到相同的四维健康特征尺度。"""
    logged = np.log1p(np.maximum(features[..., indices], 0.0))
    return np.clip((logged - center) / scale, -6.0, 6.0)


def _similar_rul(history, support, base_prediction):
    """用已到达的历史片段匹配其他轴承的训练轨迹，返回 RUL 与可信权重。"""
    longest_reference = max((len(segment["values"]) for segment in support["segments"]), default=0)
    length = min(len(history), MATCH_LENGTH, longest_reference)
    if length < MIN_HISTORY:
        return None, 0.0
    indices = support["feature_indices"]  # 四个预先选定的传感器特征下标。
    center = np.asarray(support["feature_center"], dtype=np.float64)
    scale = np.asarray(support["feature_scale"], dtype=np.float64)
    query = _health_values(np.asarray(history[-length:]), indices, center, scale)
    nearest = {}  # 每根参考轴承只保留最相似的一处，避免长轴承占满候选。
    for segment in support["segments"]:
        reference = np.asarray(segment["values"], dtype=np.float64)
        if len(reference) < length:
            continue
        windows = np.lib.stride_tricks.sliding_window_view(reference, length, axis=0).transpose(0, 2, 1)
        distances = np.mean((windows - query) ** 2, axis=(1, 2))
        position = int(np.argmin(distances))
        candidate = (float(distances[position]), float(segment["rul"][position + length - 1]))
        bearing = segment["bearing"]
        if bearing not in nearest or candidate[0] < nearest[bearing][0]:
            nearest[bearing] = candidate
    matches = sorted(nearest.values())[:2]
    if not matches:
        return None, 0.0
    distances = np.asarray([item[0] for item in matches])
    remaining = np.asarray([item[1] for item in matches])
    similarity_weights = np.exp(-np.minimum(distances, 30.0))
    matched_rul = float(np.average(remaining, weights=similarity_weights))
    agreement = (math.exp(-abs(remaining[0] - remaining[1]) / max(100.0, base_prediction))
                 if len(matches) == 2 else 0.5)
    blend = 0.4 * math.exp(-min(distances[0], 30.0) / 2.0) * agreement
    return matched_rul, blend


class HistoryPredictor:
    """逐行保存匿名传感器历史，先算原模型，再做可选因果修正。"""

    def __init__(self, model, window_class):
        """以检查点中的模式和阈值初始化；window_class 为 B 的 OnlineWindows。"""
        self.model = model
        self.support = model.meta.get("history_support", {})  # 候选训练池生成的派生状态。
        self.mode = self.support.get("mode", "none")
        self.stream = window_class(HISTORY_LENGTH, model.scale,
                                   model.meta.get("continuity_threshold", 0.0))
        self.raw_predictions = []  # 本连续段已经返回过的原模型 RUL 预测。
        self.eligible = 0  # 到达至少八个连续快照的次数，供本地诊断使用。
        self.adjusted = 0  # 实际使用非零历史修正的次数。

    def predict(self, features):
        """接收当前一行 34 维特征，立即返回本行非负 RUL 分钟数。"""
        reset_before = self.stream.reset
        window = self.stream.push(features)
        if self.stream.reset != reset_before:
            self.raw_predictions.clear()
        temporal_length = self.model.meta.get("temporal_window_length")
        temporal = window[-temporal_length:][None, :, :] if temporal_length else None
        base = float(self.model.predict(features[None, :], temporal)[0])
        self.raw_predictions.append(base)
        self.raw_predictions = self.raw_predictions[-HISTORY_LENGTH:]
        if len(self.stream.history) < MIN_HISTORY:
            return base
        self.eligible += 1
        if self.mode == "long-history":
            alpha = float(self.support["alpha"])  # 仅用获准训练行校准的修正强度。
            corrected = base + alpha * (_project_prediction(self.raw_predictions) - base)
            self.adjusted += int(alpha > 0)
            return max(0.0, corrected)
        if self.mode == "trajectory-similarity":
            matched, blend = _similar_rul(self.stream.history, self.support, base)
            if matched is not None and blend > 0:
                self.adjusted += 1
                return max(0.0, (1 - blend) * base + blend * matched)
        return base


def fit_history_support(model, ids, features, targets, mode, window_class):
    """只从当前获准训练池生成模式状态，写入将随候选继承的检查点。"""
    if mode not in ("none", "long-history", "trajectory-similarity"):
        raise ValueError("unknown B history mode")
    model.meta.pop("history_support", None)
    if mode == "none":
        return {"mode": "none"}
    segments = _bearing_segments(ids)  # 每段只含本次训练池的同轴承连续行。
    if mode == "long-history":
        corrections = []  # 已有历史时，时间一致性估计减去本行原预测。
        residuals = []  # 同一行的真实 RUL 减去本行原预测。
        for _, indices in segments:
            predictor = HistoryPredictor(model, window_class)
            for index in indices:
                original = predictor.predict(features[index])
                if len(predictor.raw_predictions) >= MIN_HISTORY:
                    corrections.append(_project_prediction(predictor.raw_predictions) - original)
                    residuals.append(float(targets[index] - original))
        numerator = float(np.dot(corrections, residuals)) if corrections else 0.0
        denominator = float(np.dot(corrections, corrections)) + 20.0 * len(corrections)
        alpha = float(np.clip(numerator / denominator, 0.0, 0.5)) if len(corrections) >= 12 else 0.0
        model.meta["history_support"] = {"mode": mode, "length": HISTORY_LENGTH,
                                         "alpha": alpha}
        return {"mode": mode, "history_length": HISTORY_LENGTH,
                "calibration_rows": len(corrections), "alpha": alpha}
    feature_indices = _health_indices(model.meta["paths"])
    logged = np.log1p(np.maximum(features[:, feature_indices], 0.0))
    center = np.median(logged, axis=0)  # 归一化统计只看训练池。
    scale = np.maximum(np.quantile(logged, 0.75, axis=0) -
                       np.quantile(logged, 0.25, axis=0), 0.05)
    embedded = _health_values(features, feature_indices, center, scale)
    references = []  # 压缩后的已标注训练段，按长度优先放进有限大小检查点。
    used_rows = 0
    for bearing, indices in sorted(segments, key=lambda item: (-len(item[1]), item[0])):
        if len(indices) < MIN_HISTORY or used_rows + len(indices) > MAX_REFERENCE_ROWS:
            continue
        references.append({"bearing": bearing,
                           "values": np.round(embedded[indices], 5).tolist(),
                           "rul": np.asarray(targets[indices], dtype=np.float64).tolist()})
        used_rows += len(indices)
    model.meta["history_support"] = {
        "mode": mode, "length": HISTORY_LENGTH,
        "feature_indices": feature_indices,
        "feature_center": center.tolist(), "feature_scale": scale.tolist(),
        "segments": references}
    return {"mode": mode, "history_length": HISTORY_LENGTH,
            "reference_segments": len(references), "reference_rows": used_rows,
            "reference_bearings": len({item["bearing"] for item in references})}
