"""读取平台允许的数据，并为 C 时间模型构造因果输入。"""
import hashlib
import json
import math
import os
from pathlib import Path
import re

import numpy as np

MAX_BYTES = 128 * 1024 * 1024
FORBIDDEN_INPUTS = {"truerul", "normalizedrul", "remainingusefullife", "rul", "totalsnapshots"}
ENGINE_CYCLE_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")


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


def _transition_distance(previous, current, scale):
    """以父模型特征尺度衡量相邻两行的跳变，供无编号预测流断开使用。"""
    return float(np.median(np.abs((current - previous) / scale)))


def continuity_threshold(ids, features, scale):
    """仅用合法训练行的同机连续循环和异机样本标定匿名接续门槛。"""
    policy = os.environ.get("ZHIXUN_C_CONTINUITY_POLICY", "strict")  # 仅用于 C 时间窗口的可选实验。
    if policy not in ("strict", "negative-10"):
        raise ValueError("C 匿名接续策略只支持 strict 或 negative-10")
    by_engine = {}  # (数据子集、发动机编号) 到已公开循环号和训练行位置。
    for index, identity in enumerate(ids):
        match = ENGINE_CYCLE_ID.fullmatch(identity)
        if match:
            by_engine.setdefault((match.group(1), match.group(2)), {})[int(match.group(3))] = index
    positive = []  # 同一发动机相邻循环的特征跳变。
    for cycles in by_engine.values():
        for number, index in cycles.items():
            previous = cycles.get(number - 1)
            if previous is not None:
                positive.append(_transition_distance(features[previous], features[index], scale))
    engines = sorted(by_engine)
    negative = []  # 不同发动机的有限数量配对，避免大训练池中二次方枚举。
    if len(engines) >= 2:
        generator = np.random.default_rng(42)
        for _ in range(2048):
            left, right = generator.choice(len(engines), size=2, replace=False)
            left_index = int(generator.choice(list(by_engine[engines[left]].values())))
            right_index = int(generator.choice(list(by_engine[engines[right]].values())))
            negative.append(_transition_distance(features[left_index], features[right_index], scale))
    negative_quantile = .10 if policy == "negative-10" else .05
    if len(positive) < 5 or len(negative) < 5:
        return 0.0, {"positive_pairs": len(positive), "negative_pairs": len(negative),
                     "policy": policy, "negative_quantile": negative_quantile}
    threshold = float(min(np.quantile(positive, .90),
                          np.quantile(negative, negative_quantile)))
    return threshold, {"positive_pairs": len(positive), "negative_pairs": len(negative),
                       "policy": policy, "negative_quantile": negative_quantile,
                       "positive_coverage": float(np.mean(np.asarray(positive) <= threshold)),
                       "negative_false_join": float(np.mean(np.asarray(negative) <= threshold))}


class OnlineWindows:
    """在逐行预测期间保存最多几个已见循环；特征跳变过大时清空历史。"""

    def __init__(self, window_length, scale, threshold):
        self.window_length = window_length  # 只保留当前循环及最近的过去循环。
        self.scale = scale  # 父模型的特征标准差，不使用 gate 或隐藏集拟合。
        self.threshold = threshold  # 从本次合法训练池标定的接续门槛。
        self.history = []  # 匿名预测流已经观察到的特征。
        self.continued = 0  # 实际使用了历史的行数。
        self.reset = 0  # 发生断开并清空历史的次数。

    def push(self, features):
        """加入当前行并返回因果窗口；不足长度时重复首个已见行。"""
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


def detected_engine_windows(ids, features, window_length, scale, threshold):
    """按合法训练行中的发动机和连续循环生成窗口，不跨设备或缺口取样。"""
    windows = np.empty((len(ids), window_length, features.shape[1]), dtype=np.float64)
    grouped = {}  # 发动机身份到 (循环号、训练行位置)；未知 ID 单独成组。
    for index, identity in enumerate(ids):
        match = ENGINE_CYCLE_ID.fullmatch(identity)
        key = (match.group(1), match.group(2)) if match else (identity,)
        cycle = int(match.group(3)) if match else 0
        grouped.setdefault(key, []).append((cycle, index))
    for samples in grouped.values():
        stream = OnlineWindows(window_length, scale, threshold)
        previous_cycle = None
        for cycle, index in sorted(samples):
            if previous_cycle is not None and cycle != previous_cycle + 1:
                stream = OnlineWindows(window_length, scale, threshold)
            windows[index] = stream.push(features[index])
            previous_cycle = cycle
    return windows


PREPROCESSING_MODES = ("none", "smooth", "select", "smooth-select")
SMOOTHING_LENGTH = 18
CNN_WINDOW_LENGTH = 10


def _average_ranks(values):
    """给相同传感器读数相同的平均名次，供 Spearman 相关系数使用。"""
    _, inverse, counts = np.unique(values, return_inverse=True, return_counts=True)
    first = np.cumsum(counts) - counts
    return first[inverse] + (counts[inverse] - 1) / 2


def _selected_sensors(ids, features, paths):
    """用训练池同机循环筛传感器；编号不可识别时保留全部输入。"""
    sensor_columns = [index for index, path in enumerate(paths)
                      if json.loads(path)[0] == ["key", "sensors"]]
    grouped = {}  # 每台发动机的 (循环号、行号)，不跨设备计算时间相关性。
    for row_index, identity in enumerate(ids):
        match = ENGINE_CYCLE_ID.fullmatch(identity)
        if match:
            grouped.setdefault((match.group(1), match.group(2)), []).append(
                (int(match.group(3)), row_index))
    correlations = {column: [] for column in sensor_columns}  # 各传感器在各台训练发动机上的绝对相关系数。
    usable_engines = 0  # 至少八个已见循环才参与排序，避免短片段的偶然相关。
    for samples in grouped.values():
        if len(samples) < 8:
            continue
        samples.sort()
        cycles = np.asarray([cycle for cycle, _ in samples], dtype=np.float64)
        rows = [index for _, index in samples]
        cycle_ranks = _average_ranks(cycles)
        centered_cycles = cycle_ranks - cycle_ranks.mean()
        cycle_norm = np.linalg.norm(centered_cycles)
        for column in sensor_columns:
            ranks = _average_ranks(features[rows, column])
            centered = ranks - ranks.mean()
            denominator = cycle_norm * np.linalg.norm(centered)
            correlations[column].append(abs(float(centered_cycles @ centered / denominator))
                                        if denominator else 0.0)
        usable_engines += 1
    if len(sensor_columns) < 9:
        raise ValueError("传感器筛选需要至少九个传感器")
    if not usable_engines:
        return list(range(len(paths))), {"status": "skipped_no_engine_ids",
                                         "usable_engines": 0,
                                         "selection_rule": "无法识别完整训练轨迹，保留全部输入特征"}
    scores = {column: float(np.median(values)) for column, values in correlations.items()}
    chosen_sensors = sorted(sensor_columns, key=lambda column: (-scores[column], column))[:9]
    other_columns = [index for index in range(len(paths)) if index not in sensor_columns]
    selected = sorted(other_columns + chosen_sensors)  # 工况设置始终保留，输入维度仍与父检查点一致。
    return selected, {"usable_engines": usable_engines,
                      "sensor_scores": {str(column): scores[column] for column in sensor_columns},
                      "selection_rule": "训练发动机内 |Spearman(传感器, 循环)| 的中位数，取前九个"}


def transform_raw_window(raw_window, preprocessing):
    """把当前及过去的原始行变为十点输入；平滑和筛选都不读取未来行。"""
    smoothing_length = preprocessing["smoothing_length"]  # 1 表示保留原值，18 表示向前十八点均值。
    expected_length = CNN_WINDOW_LENGTH + smoothing_length - 1
    if raw_window.shape[-2] != expected_length:
        raise ValueError("C 预处理历史长度与检查点不符")
    if smoothing_length == 1:
        transformed = raw_window.copy()
    else:
        transformed = np.stack([
            raw_window[..., stop - smoothing_length:stop, :].mean(axis=-2)
            for stop in range(smoothing_length, expected_length + 1)
        ], axis=-2)
    excluded = np.ones(raw_window.shape[-1], dtype=bool)
    excluded[preprocessing["selected_feature_indices"]] = False
    transformed[..., excluded] = 0.0
    return transformed


def build_preprocessing(mode, ids, raw_windows, paths, raw_scale, train_sha256):
    """只从本轮合法训练池拟合预处理，并保存可供预测复用的配置。"""
    if mode not in PREPROCESSING_MODES[1:]:
        raise ValueError("C 预处理模式不受支持")
    smoothing_length = SMOOTHING_LENGTH if "smooth" in mode else 1
    initial = {"smoothing_length": smoothing_length,
               "selected_feature_indices": list(range(len(paths)))}
    screened = transform_raw_window(raw_windows, initial)[:, -1, :]
    selected, diagnostics = (_selected_sensors(ids, screened, paths)
                             if "select" in mode else (list(range(len(paths))), {}))
    return {"mode": mode, "smoothing_length": smoothing_length,
            "selected_feature_indices": selected, "raw_scale": raw_scale.tolist(),
            "selection_train_sha256": train_sha256 if "select" in mode else None,
            "selection_diagnostics": diagnostics}


def model_input_stream(model):
    """建立与检查点预处理配置一致的逐行原始特征缓存。"""
    preprocessing = model.meta.get("input_preprocessing")
    length = model.meta["temporal_window_length"]
    if preprocessing:
        length += preprocessing["smoothing_length"] - 1
    scale = np.asarray(preprocessing["raw_scale"]) if preprocessing else model.scale
    return OnlineWindows(length, scale, model.meta["continuity_threshold"])


def prepare_model_input(model, raw_window):
    """从同一原始历史生成当前特征及窗口，供训练评估和在线预测共用。"""
    preprocessing = model.meta.get("input_preprocessing")
    window = transform_raw_window(raw_window, preprocessing) if preprocessing else raw_window
    return window[-1], window
