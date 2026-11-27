"""Read only explicitly supplied public training/validation data."""
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
import re

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}


def sha256(raw):
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def json_value(raw):
    def reject(_):
        raise ValueError("nonfinite JSON number")
    return json.loads(raw, object_pairs_hook=unique_object, parse_constant=reject)


def flatten(inputs):
    paths, values = [], []
    def visit(value, path, depth):
        if depth > 16:
            raise ValueError("input nesting exceeds limit")
        if isinstance(value, dict):
            for key in sorted(value):
                if not isinstance(key, str) or re.sub(r"[^a-z0-9]", "", key.lower()) in FORBIDDEN_INPUTS:
                    raise ValueError("target-derived input field is not allowed")
                visit(value[key], path + [("key", key)], depth + 1)
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + [("index", index)], depth + 1)
        elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
            paths.append(json.dumps(path, ensure_ascii=False, separators=(",", ":")))
            values.append(float(value))
        else:
            raise ValueError("model inputs must contain finite numeric features only")
    visit(inputs, [], 0)
    if not values or len(values) > 4096:
        raise ValueError("expected 1..4096 numeric features")
    return paths, values


def read_dataset(path, task, classes=None, expected_paths=None):
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > MAX_BYTES:
        raise ValueError("dataset must be a regular JSONL file no larger than 128 MiB")
    raw = path.read_bytes()
    ids, features, targets = [], [], []
    seen = set()
    paths = expected_paths
    for number, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        row = json_value(line)
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= set(row):
            raise ValueError(f"line {number}: id, inputs and answer are required")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"line {number}: sample IDs must be nonempty and unique")
        current_paths, values = flatten(row["inputs"])
        if paths is None:
            paths = current_paths
        if current_paths != paths:
            raise ValueError(f"line {number}: feature schema changed")
        answer = row["answer"]
        if task == "classification":
            if not isinstance(answer, str) or not classes or answer not in classes:
                raise ValueError(f"line {number}: label is outside the configured class list")
            target = classes.index(answer)
        elif task == "regression":
            if isinstance(answer, bool) or not isinstance(answer, (float, int)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: RUL must be a finite nonnegative number")
            target = float(answer)
        else:
            raise ValueError("unsupported task")
        ids.append(identity); seen.add(identity); features.append(values); targets.append(target)
    if not ids:
        raise ValueError("dataset is empty")
    return {"ids": ids, "x": np.asarray(features, dtype=np.float64),
            "y": np.asarray(targets, dtype=np.int64 if task == "classification" else np.float64),
            "paths": paths, "sha256": sha256(raw)}


_BEARING_SNAPSHOT = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")


def bearing_equal_weights(ids):
    """按训练池中的轴承样本数计算行权重，使每根轴承的总权重相同。

    输入仅为获准训练行的 ID；返回均值为 1 的行权重和各轴承行数。
    任一轴承编号无法识别时，整池退回逐样本等权，避免误把单行当作一根轴承。
    """
    bearings = []  # 与训练行同序的轴承名称，只用于损失权重，不进入模型输入。
    for identity in ids:
        match = _BEARING_SNAPSHOT.fullmatch(identity)
        if match is None:
            return np.ones(len(ids), dtype=np.float64), {}
        bearings.append(match.group(1))
    counts = Counter(bearings)  # 每根轴承在本次训练池中的样本数。
    weights = np.asarray([len(ids) / (len(counts) * counts[bearing])
                          for bearing in bearings], dtype=np.float64)
    return weights, dict(sorted(counts.items()))


def bearing_windows(ids, features, window_length):
    """按公开行的轴承和快照序号构造因果窗口，返回每行对应的历史特征。

    输入行只用于其自身及较早快照的预测；编号缺失时从该行重新开始，
    窗口左端用最早的可用特征补齐。ID 只用于排序，不作为模型数值输入。
    """
    windows = np.empty((len(ids), window_length, features.shape[1]), dtype=np.float64)
    positions = {}
    for index, identity in enumerate(ids):
        match = _BEARING_SNAPSHOT.fullmatch(identity)
        if match:
            positions[(match.group(1), int(match.group(2)))] = index
    for index, identity in enumerate(ids):
        match = _BEARING_SNAPSHOT.fullmatch(identity)
        history = [features[index]]
        if match:
            bearing, snapshot = match.group(1), int(match.group(2))
            for offset in range(1, window_length):
                previous = positions.get((bearing, snapshot - offset))
                if previous is None:
                    break
                history.append(features[previous])
        ordered = history[::-1]
        windows[index] = np.asarray([ordered[0]] * (window_length - len(ordered)) + ordered)
    return windows


def _transition_distance(previous, current, scale):
    """计算相邻两次快照的稳健特征距离；尺度只取父检查点训练统计量。"""
    return float(np.median(np.abs((current - previous) / scale)))


def continuity_threshold(ids, features, scale):
    """用已公开训练行标定无编号流的续接门槛，不读取 gate 或隐藏行。

    正例是同轴承相邻快照；负例是不同轴承快照。门槛受负例的低分位
    约束，优先降低跨轴承误接；样本不足时停用时间分支。
    """
    by_bearing = {}
    for index, identity in enumerate(ids):
        match = _BEARING_SNAPSHOT.fullmatch(identity)
        if match:
            by_bearing.setdefault(match.group(1), {})[int(match.group(2))] = index
    positives = []
    for snapshots in by_bearing.values():
        for number, index in snapshots.items():
            previous = snapshots.get(number - 1)
            if previous is not None:
                positives.append(_transition_distance(features[previous], features[index], scale))
    bearings = sorted(by_bearing)
    negatives = []
    for left_index, left in enumerate(bearings):
        left_rows = list(by_bearing[left].values())
        for right in bearings[left_index + 1:]:
            right_rows = list(by_bearing[right].values())
            for index in left_rows[::max(1, len(left_rows) // 32)]:
                for other in right_rows[::max(1, len(right_rows) // 32)]:
                    negatives.append(_transition_distance(features[index], features[other], scale))
    if len(positives) < 5 or len(negatives) < 5:
        return 0.0, {"positive_pairs": len(positives), "negative_pairs": len(negatives)}
    threshold = float(min(np.quantile(positives, .90), np.quantile(negatives, .05)))
    return threshold, {"positive_pairs": len(positives), "negative_pairs": len(negatives),
                       "positive_coverage": float(np.mean(np.asarray(positives) <= threshold)),
                       "negative_false_join": float(np.mean(np.asarray(negatives) <= threshold))}


class OnlineWindows:
    """逐行维护一段匿名历史；当前行到达后立即生成窗口并可立即回复。"""

    def __init__(self, window_length, scale, threshold):
        self.window_length = window_length  # 每次预测允许使用的最大连续快照数。
        self.scale = scale  # 父模型训练统计量，避免用隐藏行拟合归一化。
        self.threshold = threshold  # 从公开训练行标定的同轴承续接上限。
        self.history = []  # 仅保存在当前预测进程内的已到达特征。
        self.continued = 0  # 实际使用了历史信息的预测次数。
        self.reset = 0  # 特征不连续时重新开始的次数。

    def push(self, features):
        """接收当前 34 维特征，返回仅由当前及过去特征组成的窗口。"""
        if self.history and (self.threshold <= 0 or
                             _transition_distance(self.history[-1], features, self.scale) > self.threshold):
            self.history.clear()
            self.reset += 1
        if self.history:
            self.continued += 1
        self.history.append(np.asarray(features, dtype=np.float64))
        self.history = self.history[-self.window_length:]
        return np.asarray([self.history[0]] * (self.window_length - len(self.history)) +
                          self.history, dtype=np.float64)


def detected_bearing_windows(ids, features, window_length, scale, threshold):
    """训练时按真实轴承隔离，再按预测端的跳变规则生成因果窗口。"""
    windows = np.empty((len(ids), window_length, features.shape[1]), dtype=np.float64)
    grouped = {}
    for index, identity in enumerate(ids):
        match = _BEARING_SNAPSHOT.fullmatch(identity)
        key = match.group(1) if match else identity
        snapshot = int(match.group(2)) if match else 0
        grouped.setdefault(key, []).append((snapshot, index))
    for samples in grouped.values():
        stream = OnlineWindows(window_length, scale, threshold)
        previous_snapshot = None
        for snapshot, index in sorted(samples):
            if previous_snapshot is not None and snapshot != previous_snapshot + 1:
                stream = OnlineWindows(window_length, scale, threshold)
            windows[index] = stream.push(features[index])
            previous_snapshot = snapshot
    return windows
