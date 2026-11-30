"""Small NumPy MLP + Adam. Checkpoints preserve every state needed to resume."""
import hashlib
import io
import json
import math
import os
from pathlib import Path
import zipfile

_THREADS = int(os.environ.get("BASELINE_CPU_THREADS", "1"))
if not 1 <= _THREADS <= 8:
    raise ValueError("BASELINE_CPU_THREADS must be between 1 and 8")
for _name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = str(_THREADS)
import numpy as np

from zhixun_sdk.cnn_adaptation import (CNN_CONVERTED_FORMAT, CNN_FORMATS,
                                        CNN_PAPER_FORMAT, CNN_RESIDUAL_FORMAT,
                                        CNN_SINGLE_FORMAT, DEFAULT_SINGLE_ARCHITECTURE,
                                        SINGLE_ARCHITECTURES,
                                        adapt_paper_input, enable_cnn,
                                        normalized_windows, paper_fit, paper_predict,
                                        parameter_shapes, residual_forward,
                                        residual_gradients, single_fit, single_predict)

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
TEMPORAL_FORMAT = "contest.cpu-mlp-c-temporal.v1"
DEGRADATION_FORMAT = "contest.cpu-mlp-c-temporal-degradation.v1"
DEGRADATION_FEATURES = ("positive_excess", "negative_excess", "window_spread")
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
    def enable_cnn(self, mode, window_length,
                   single_architecture=DEFAULT_SINGLE_ARCHITECTURE):
        """从 C 父检查点构建 CNN；单层模式显式随机初始化并继承后续检查点。"""
        return enable_cnn(self, mode, window_length, single_architecture)

    def enable_temporal_window(self, window_length):
        """从 C 父检查点增加零权重时间分支，迁移时保持原预测不变。"""
        if self.meta["task"] != "regression" or self.meta.get("profile") != "C":
            raise ValueError("C temporal window requires a C regression parent")
        if type(window_length) is not int or not 2 <= window_length <= 10:
            raise ValueError("temporal window length must be in 2..10")
        if self.meta["format"] in (TEMPORAL_FORMAT, DEGRADATION_FORMAT):
            if self.meta["temporal_window_length"] != window_length:
                raise ValueError("continuation must preserve the temporal window length")
            return False
        if self.meta["format"] != FORMAT:
            raise ValueError("unknown parent checkpoint format")
        shape = (len(self.meta["paths"]) * (window_length - 1), 1)  # 每个历史循环与当前循环的差值权重。
        self.params["temporal_w"] = np.zeros(shape, dtype=np.float64)
        self.first["temporal_w"] = np.zeros(shape, dtype=np.float64)
        self.second["temporal_w"] = np.zeros(shape, dtype=np.float64)
        self.meta.update(format=TEMPORAL_FORMAT, temporal_window_length=window_length,
                         continuity_threshold=0.0,
                         parameter_count=self.meta["parameter_count"] + shape[0])
        self.validate()
        return True

    def enable_degradation_features(self):
        """给时间模型添加因果变化统计，新增权重不会改变迁移时预测。"""
        if self.meta["format"] == DEGRADATION_FORMAT:
            return False
        if self.meta["format"] != TEMPORAL_FORMAT:
            raise ValueError("C degradation features require a temporal parent")
        shape = (len(self.meta["paths"]) * len(DEGRADATION_FEATURES), 1)  # 正向、反向变化及窗口波动。
        self.params["degradation_w"] = np.zeros(shape, dtype=np.float64)
        self.first["degradation_w"] = np.zeros(shape, dtype=np.float64)
        self.second["degradation_w"] = np.zeros(shape, dtype=np.float64)
        self.meta.update(format=DEGRADATION_FORMAT,
                         degradation_features=list(DEGRADATION_FEATURES),
                         parameter_count=self.meta["parameter_count"] + shape[0])
        self.validate()
        return True

    def __init__(self, task, paths, classes, x, y, *, hidden=32, seed=42, learning_rate=.003, batch_size=128):
        if task not in ("classification", "regression") or not 1 <= hidden <= 128:
            raise ValueError("invalid model configuration")
        if x.ndim != 2 or x.shape[1] != len(paths):
            raise ValueError("feature schema mismatch")
        output = len(classes) if task == "classification" else 1
        if task == "classification" and (len(classes) < 2 or len(set(classes)) != len(classes)):
            raise ValueError("classification needs distinct classes")
        count = x.shape[1] * hidden + hidden + hidden * output + output
        if count >= 100000:
            raise ValueError("reference baseline must have fewer than 100,000 parameters")
        rng = np.random.default_rng(seed)
        self.params = {"w1": rng.normal(0, math.sqrt(1 / x.shape[1]), (x.shape[1], hidden)),
                       "b1": np.zeros(hidden), "w2": rng.normal(0, math.sqrt(1 / hidden), (hidden, output)),
                       "b2": np.zeros(output)}
        self.first = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.second = {key: np.zeros_like(value) for key, value in self.params.items()}
        self.mean = x.mean(axis=0)
        self.scale = x.std(axis=0)
        self.scale[self.scale < 1e-12] = 1
        self.meta = {"format": FORMAT, "device": "cpu", "task": task, "paths": paths,
                     "classes": list(classes), "hidden": hidden, "seed": seed, "epochs": 0, "steps": 0,
                     "learning_rate": learning_rate, "batch_size": batch_size, "parameter_count": count,
                     "target_mean": float(y.mean()) if task == "regression" else 0.0,
                     "target_scale": max(float(y.std()), 1.0) if task == "regression" else 1.0}
        self.validate()

    def validate(self):
        m = self.meta
        if m.get("format") not in (FORMAT, TEMPORAL_FORMAT, DEGRADATION_FORMAT, *CNN_FORMATS) or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
            raise ValueError("unsupported checkpoint")
        for name in ("seed", "epochs", "steps", "hidden", "batch_size", "parameter_count"):
            if type(m.get(name)) is not int or m[name] < 0:
                raise ValueError("invalid checkpoint integer")
        if not 1 <= m["hidden"] <= 128 or not 1 <= m["batch_size"] <= 65536 or not 0 < m["parameter_count"] < 100000:
            raise ValueError("invalid checkpoint architecture")
        if not 0 <= m["seed"] < 2**32:
            raise ValueError("seed must fit an unsigned 32-bit integer")
        if not isinstance(m.get("paths"), list) or not 1 <= len(m["paths"]) <= 4096 or any(not isinstance(p, str) for p in m["paths"]) or len(set(m["paths"])) != len(m["paths"]):
            raise ValueError("invalid checkpoint feature schema")
        classes = m.get("classes")
        if not isinstance(classes, list) or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes):
            raise ValueError("invalid checkpoint classes")
        if (m["task"] == "classification" and len(classes) < 2) or (m["task"] == "regression" and classes):
            raise ValueError("invalid checkpoint classes")
        for name in ("learning_rate", "target_mean", "target_scale"):
            if isinstance(m.get(name), bool) or not isinstance(m.get(name), (float, int)) or not math.isfinite(m[name]):
                raise ValueError("invalid checkpoint numeric state")
        if not 0 < m["learning_rate"] <= 1 or m["target_scale"] <= 0:
            raise ValueError("invalid optimizer/scaler state")
        reset_step = m.get("optimizer_reset_step", 0)
        if type(reset_step) is not int or not 0 <= reset_step <= m["steps"]:
            raise ValueError("invalid optimizer restart step")
        if m.get("optimizer", "Adam") not in ("Adam", "AdamW"):
            raise ValueError("invalid optimizer")
        if m.get("regularization", "none") not in ("none", "l2", "kl"):
            raise ValueError("invalid regularization")
        for name in ("weight_decay", "regularization_strength"):
            value = m.get(name, 0.0)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid optimizer or regularization coefficient")
        input_size, hidden = len(m["paths"]), m["hidden"]
        preprocessing = m.get("input_preprocessing")  # 训练池确定的平滑与传感器掩码，随检查点继承。
        if m.get("fpt_label_mode", "none") not in ("none", "plateau"):
            raise ValueError("C 检查点 FPT 标签模式无效")
        if preprocessing is not None:
            selected = preprocessing.get("selected_feature_indices")
            raw_scale = preprocessing.get("raw_scale")
            mode = preprocessing.get("mode")
            if (mode not in ("smooth", "select", "smooth-select") or
                    preprocessing.get("smoothing_length") != (18 if "smooth" in mode else 1) or
                    not isinstance(selected, list) or not selected or
                    any(type(index) is not int or index < 0 or index >= input_size for index in selected) or
                    selected != sorted(set(selected)) or
                    not isinstance(raw_scale, list) or len(raw_scale) != input_size or
                    any(type(value) not in (int, float) or not math.isfinite(value) or value <= 0
                        for value in raw_scale) or
                    ("select" in mode and not isinstance(preprocessing.get("selection_train_sha256"), str))):
                raise ValueError("C 检查点预处理配置无效")
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        parameter_names = PARAMETERS  # 原 MLP 使用四组张量；single 模式会改为实际 CNN 张量。
        if m["format"] in (TEMPORAL_FORMAT, DEGRADATION_FORMAT):
            length = m.get("temporal_window_length")
            threshold = m.get("continuity_threshold")
            if (m.get("profile") != "C" or m["task"] != "regression" or
                    type(length) is not int or not 2 <= length <= 10 or
                    type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0):
                raise ValueError("invalid C temporal checkpoint metadata")
            shapes["temporal_w"] = (input_size * (length - 1), 1)
            parameter_names += ("temporal_w",)
        if m["format"] == DEGRADATION_FORMAT:
            if m.get("degradation_features") != list(DEGRADATION_FEATURES):
                raise ValueError("invalid C degradation feature definition")
            shapes["degradation_w"] = (input_size * len(DEGRADATION_FEATURES), 1)
            parameter_names += ("degradation_w",)
        if m["format"] in CNN_FORMATS:
            mode = m.get("cnn_mode")
            length = m.get("temporal_window_length")
            threshold = m.get("continuity_threshold")
            if (m.get("profile") != "C" or m["task"] != "regression" or
                    mode not in ("residual", "converted", "paper", "single") or
                    m["format"] != {"residual": CNN_RESIDUAL_FORMAT,
                                    "converted": CNN_CONVERTED_FORMAT,
                                    "paper": CNN_PAPER_FORMAT,
                                    "single": CNN_SINGLE_FORMAT}[mode] or
                    type(length) is not int or not 3 <= length <= 10 or
                    (mode == "single" and length != 10) or
                    type(threshold) not in (int, float) or not math.isfinite(threshold) or threshold < 0):
                raise ValueError("invalid C CNN checkpoint metadata")
            if mode == "single":
                architecture = m.get("single_architecture", DEFAULT_SINGLE_ARCHITECTURE)
                if architecture not in SINGLE_ARCHITECTURES or m.get("cnn_initialization") != "fresh":
                    raise ValueError("invalid C single CNN architecture")
                shapes = parameter_shapes(mode, length, input_size, hidden, "C", architecture)
                parameter_names = tuple(shapes)
            else:
                shapes.update(parameter_shapes(mode, length, input_size, hidden, "C"))
                parameter_names += tuple(name for name in shapes if name not in parameter_names)
        for group in (self.params, self.first, self.second):
            if set(group) != set(parameter_names):
                raise ValueError("checkpoint tensors missing")
            for name, shape in shapes.items():
                if group[name].shape != shape or group[name].dtype != np.dtype("float64") or not np.all(np.isfinite(group[name])):
                    raise ValueError("checkpoint tensor shape or values invalid")
        if sum(value.size for value in self.params.values()) != m["parameter_count"]:
            raise ValueError("checkpoint parameter count mismatch")
        if self.mean.dtype != np.dtype("float64") or self.scale.dtype != np.dtype("float64") or self.mean.shape != (input_size,) or self.scale.shape != (input_size,) or not np.all(np.isfinite(self.mean)) or not np.all(np.isfinite(self.scale)) or np.any(self.scale <= 0):
            raise ValueError("checkpoint normalization invalid")
        if any(np.any(value < 0) for value in self.second.values()):
            raise ValueError("invalid Adam second moment")

    def normalized(self, x):
        if x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not np.all(np.isfinite(x)):
            raise ValueError("invalid feature matrix")
        return np.clip((x - self.mean) / self.scale, -10, 10)

    def adapt_normalization(self, x, y, blend):
        """只用本次训练池更新输入及回归目标统计量，并换算父模型参数。

        blend=0 沿用父检查点；blend=1 完全采用训练池统计量。中间值按
        两组分布的均值与方差混合。换算前后未触及裁剪边界的原始预测相同；
        裁剪区可能变化，须由后续 gate 检验。优化器矩状态随坐标变换重启。
        """
        if (isinstance(blend, bool) or not isinstance(blend, (float, int)) or
                not math.isfinite(blend) or not 0 <= blend <= 1):
            raise ValueError("normalization blend must be between 0 and 1")
        if (x.ndim != 2 or x.shape[1] != len(self.meta["paths"]) or not len(x) or
                y.shape != (len(x),) or not np.all(np.isfinite(x)) or not np.all(np.isfinite(y))):
            raise ValueError("normalization requires a finite training pool")
        before_clip = float(np.mean(np.abs((x - self.mean) / self.scale) > 10))
        if blend == 0:
            return {"blend": 0.0, "optimizer_restarted": False,
                    "training_clip_before": before_clip, "training_clip_after": before_clip}

        old_mean, old_scale = self.mean.copy(), self.scale.copy()
        pool_mean, pool_variance = x.mean(axis=0), x.var(axis=0)
        new_mean = (1 - blend) * old_mean + blend * pool_mean
        new_variance = ((1 - blend) * (old_scale ** 2 + (old_mean - new_mean) ** 2) +
                        blend * (pool_variance + (pool_mean - new_mean) ** 2))
        new_scale = np.sqrt(new_variance)
        new_scale[new_scale < 1e-12] = 1.0

        old_first_weight = (self.params["w1"].copy()
                            if self.meta["format"] != CNN_SINGLE_FORMAT else None)
        old_lag_weight = self.params.get("cnn_lag_w")
        old_conv_weight = self.params.get("cnn_w")
        feature_ratio = new_scale / old_scale
        feature_shift = (new_mean - old_mean) / old_scale
        if old_first_weight is not None:
            self.params["w1"] = old_first_weight * feature_ratio[:, None]
            self.params["b1"] += feature_shift @ old_first_weight
        else:
            single_weight = self.params["single_conv_w"].copy()
            self.params["single_conv_w"] = single_weight * feature_ratio[None, :, None]
            self.params["single_conv_b"] += np.einsum("d,kdf->f", feature_shift, single_weight)
        if self.meta["format"] == CNN_PAPER_FORMAT:
            adapt_paper_input(self, old_mean, old_scale, new_mean, new_scale)
        if old_lag_weight is not None:
            self.params["cnn_lag_w"] = old_lag_weight * feature_ratio[None, :, None]
            self.params["b1"] += np.einsum("d,tdh->h", feature_shift, old_lag_weight)
        if old_conv_weight is not None:
            self.params["cnn_w"] = old_conv_weight * feature_ratio[None, :, None]
            self.params["cnn_b"] += np.einsum("d,kdf->f", feature_shift, old_conv_weight)
        if self.meta["format"] in (TEMPORAL_FORMAT, DEGRADATION_FORMAT):
            lag_scale = np.tile(new_scale / old_scale, self.meta["temporal_window_length"] - 1)
            self.params["temporal_w"] *= lag_scale[:, None]
        if self.meta["format"] == DEGRADATION_FORMAT:
            feature_scale = np.tile(new_scale / old_scale, len(DEGRADATION_FEATURES))
            self.params["degradation_w"] *= feature_scale[:, None]
        self.mean, self.scale = new_mean, new_scale
        if self.meta["task"] == "regression":
            old_target_mean = self.meta["target_mean"]
            old_target_scale = self.meta["target_scale"]
            pool_target_mean, pool_target_variance = float(y.mean()), float(y.var())
            new_target_mean = (1 - blend) * old_target_mean + blend * pool_target_mean
            new_target_variance = (
                (1 - blend) * (old_target_scale ** 2 + (old_target_mean - new_target_mean) ** 2) +
                blend * (pool_target_variance + (pool_target_mean - new_target_mean) ** 2))
            new_target_scale = max(math.sqrt(new_target_variance), 1.0)
            ratio = old_target_scale / new_target_scale
            if self.meta["format"] == CNN_SINGLE_FORMAT:
                self.params["single_output_w"] *= ratio
            else:
                self.params["w2"] *= ratio
            if self.meta["format"] == CNN_PAPER_FORMAT:
                self.params["paper_output_w"] *= ratio
            if self.meta["format"] == CNN_RESIDUAL_FORMAT:
                self.params["cnn_head_w"] *= ratio
                self.params["cnn_head_b"] *= ratio
            if self.meta["format"] in (TEMPORAL_FORMAT, DEGRADATION_FORMAT):
                self.params["temporal_w"] *= ratio
            if self.meta["format"] == DEGRADATION_FORMAT:
                self.params["degradation_w"] *= ratio
            output_bias = ("single_output_b" if self.meta["format"] == CNN_SINGLE_FORMAT else "b2")
            self.params[output_bias] = (self.params[output_bias] * old_target_scale +
                                        old_target_mean - new_target_mean) / new_target_scale
            self.meta["target_mean"], self.meta["target_scale"] = new_target_mean, new_target_scale

        self.first = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.second = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.meta["optimizer_reset_step"] = self.meta["steps"]
        self.validate()
        return {"blend": float(blend), "optimizer_restarted": True,
                "training_clip_before": before_clip,
                "training_clip_after": float(np.mean(np.abs((x - self.mean) / self.scale) > 10))}

    def temporal_features(self, x, windows):
        """把过去循环相对当前循环的变化变成父模型尺度下的输入。"""
        if self.meta["format"] not in (TEMPORAL_FORMAT, DEGRADATION_FORMAT):
            return None
        length = self.meta["temporal_window_length"]  # 仅允许当前及此前的循环，不使用未来值。
        if windows is None:
            windows = np.repeat(x[:, None, :], length, axis=1)
        if windows.shape != (len(x), length, x.shape[1]) or not np.all(np.isfinite(windows)):
            raise ValueError("temporal windows have an invalid shape or value")
        if not np.array_equal(windows[:, -1, :], x):
            raise ValueError("the final window step must be the current sample")
        differences = (windows[:, :-1, :] - x[:, None, :]) / self.scale
        return np.clip(differences, -10, 10).reshape(len(x), -1)

    def degradation_features(self, x, windows):
        """提取过去窗口的正向变化、反向变化和波动，不读取寿命标签。"""
        if self.meta["format"] != DEGRADATION_FORMAT:
            return None
        if windows is None:
            windows = np.repeat(x[:, None, :], self.meta["temporal_window_length"], axis=1)
        relative_to_start = (windows - windows[:, :1, :]) / self.scale
        positive_excess = np.maximum(relative_to_start, 0).mean(axis=1)
        negative_excess = np.maximum(-relative_to_start, 0).mean(axis=1)
        window_spread = np.std((windows - x[:, None, :]) / self.scale, axis=1)
        return np.clip(np.concatenate((positive_excess, negative_excess, window_spread), axis=1), 0, 10)

    def forward(self, x, temporal=None, degradation=None, cnn_windows=None):
        """运行原 MLP，或把父第一层作为 CNN 当前时间片。"""
        preactivation = x @ self.params["w1"] + self.params["b1"]
        if self.meta["format"] == CNN_CONVERTED_FORMAT:
            preactivation += np.einsum("btd,tdh->bh", cnn_windows[:, :-1, :],
                                       self.params["cnn_lag_w"])
        hidden = np.tanh(preactivation)
        result = hidden @ self.params["w2"] + self.params["b2"]
        if temporal is not None:
            result += temporal @ self.params["temporal_w"]
        if degradation is not None:
            result += degradation @ self.params["degradation_w"]
        return hidden, result

    def fit(self, x, y, epochs, *, parent_model=None, windows=None,
            adaptation_mode="standard", sample_weights=None,
            trajectory_pairs=None, reference_params=None):
        """从当前权重续训；C 对照可固定末层、设备权重、父约束及同机轨迹损失。"""
        if self.meta["format"] == CNN_SINGLE_FORMAT:
            return single_fit(self, x, y, epochs, windows, None)
        if self.meta["format"] == CNN_PAPER_FORMAT:
            return paper_fit(self, x, y, epochs, windows, None)
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        c_modes = ("standard", "head-parent", "full-device-parent",
                   "full-device-parent-trend", "full-device-parent-highlife")
        if adaptation_mode not in c_modes or (adaptation_mode != "standard" and
                (self.meta.get("profile") != "C" or self.meta["format"] != "contest.cpu-mlp.v1")):
            raise ValueError("C 训练方法只支持原始 MLP 的指定对照组")
        if adaptation_mode != "standard":
            if reference_params is None or any(name not in reference_params for name in self.params):
                raise ValueError("C 父权重约束缺少本轮父参数")
            if sample_weights is not None and (sample_weights.shape != (len(x),) or
                    not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0)):
                raise ValueError("C 设备权重数量或取值不合法")
            if adaptation_mode.endswith("trend") and (trajectory_pairs is None or
                    trajectory_pairs.ndim != 2 or trajectory_pairs.shape[1] != 2 or
                    np.any(trajectory_pairs < 0) or np.any(trajectory_pairs >= len(x))):
                raise ValueError("C 轨迹损失缺少同机合法样本对")
        regularization = self.meta.get("regularization", "none")  # 本次续训采用的正则化类型。
        strength = self.meta.get("regularization_strength", 0.0)  # 正则化损失的权重。
        optimizer = self.meta.get("optimizer", "Adam")  # 旧检查点缺少字段时仍按原 Adam 加载。
        weight_decay = self.meta.get("weight_decay", 0.0)  # AdamW 对权重施加的解耦衰减。
        if regularization == "kl" and (self.meta["task"] != "classification" or parent_model is None):
            raise ValueError("KL regularization requires a classification parent model")
        teacher = parent_model.predict(x) if regularization == "kl" else None
        if self.meta["format"] in (TEMPORAL_FORMAT, DEGRADATION_FORMAT, *CNN_FORMATS) and windows is None:
            raise ValueError("C temporal training requires aligned causal windows")
        temporal = self.temporal_features(x, windows)
        degradation = self.degradation_features(x, windows)
        cnn_windows = normalized_windows(self, x, windows) if self.meta["format"] in CNN_FORMATS else None
        x = self.normalized(x)
        if y.shape != (len(x),) or not len(x):
            raise ValueError("target shape mismatch")
        if self.meta["task"] == "regression":
            target = (y - self.meta["target_mean"]) / self.meta["target_scale"]
        else:
            if np.any(y < 0) or np.any(y >= len(self.meta["classes"])):
                raise ValueError("unknown class")
            target = y
        epoch_losses = []
        for _ in range(epochs):
            # Epoch-indexed shuffling makes split/resumed execution reproduce a continuous run.
            rng = np.random.default_rng(np.random.SeedSequence([self.meta["seed"], self.meta["epochs"]]))
            order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                history_batch = temporal[indices] if temporal is not None else None
                degradation_batch = degradation[indices] if degradation is not None else None
                cnn_batch = cnn_windows[indices] if cnn_windows is not None else None
                hidden, logits = self.forward(batch, history_batch, degradation_batch, cnn_batch)
                if self.meta["format"] == CNN_RESIDUAL_FORMAT:
                    correction, cnn_cache = residual_forward(cnn_batch, self.params)
                    logits += correction
                if self.meta["task"] == "classification":
                    logits -= logits.max(axis=1, keepdims=True)
                    probabilities = np.exp(logits)
                    probabilities /= probabilities.sum(axis=1, keepdims=True)
                    loss_sum -= float(np.log(np.maximum(probabilities[np.arange(len(indices)), expected], 1e-300)).sum())
                    current_probabilities = probabilities.copy()  # KL 用更新前概率，不用减去 one-hot 后的梯度。
                    delta = probabilities
                    delta[np.arange(len(indices)), expected] -= 1
                    delta /= len(indices)
                    if teacher is not None:
                        target_probabilities = teacher[indices]
                        loss_sum += strength * float(np.sum(
                            target_probabilities * (np.log(np.maximum(target_probabilities, 1e-300)) -
                                                    np.log(np.maximum(current_probabilities, 1e-300)))))
                        delta += strength * (current_probabilities - target_probabilities) / len(indices)
                else:
                    error = logits[:, 0] - expected
                    row_weights = (sample_weights[indices] if sample_weights is not None else
                                   np.ones(len(indices)))  # 每台训练发动机的总权重可保持相同。
                    if adaptation_mode.endswith("highlife"):
                        row_weights = row_weights * (1 + ((y[indices] >= 150) & (error < 0)))
                    loss_sum += float(np.sum(row_weights * error ** 2))
                    delta = (2 * row_weights * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                if history_batch is not None:
                    gradients["temporal_w"] = history_batch.T @ delta
                if degradation_batch is not None:
                    gradients["degradation_w"] = degradation_batch.T @ delta
                if adaptation_mode != "head-parent":
                    hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                    gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                if adaptation_mode.endswith("trend"):
                    # 每对样本按其较早行归属一个 mini-batch，另一端可在别的 batch。
                    active_pairs = trajectory_pairs[np.isin(trajectory_pairs[:, 0], indices)]
                    if len(active_pairs):
                        pair_rows = np.concatenate((active_pairs[:, 0], active_pairs[:, 1]))
                        pair_input = x[pair_rows]
                        pair_hidden, pair_output = self.forward(pair_input)
                        pair_count = len(active_pairs)
                        gap_error = ((pair_output[:pair_count, 0] - pair_output[pair_count:, 0]) -
                                     (target[active_pairs[:, 0]] - target[active_pairs[:, 1]]))
                        loss_sum += len(indices) * .05 * float(np.mean(gap_error ** 2))
                        gap_gradient = 2 * .05 * gap_error / pair_count
                        pair_delta = np.concatenate((gap_gradient, -gap_gradient))[:, None]
                        gradients["w2"] += pair_hidden.T @ pair_delta
                        gradients["b2"] += pair_delta.sum(axis=0)
                        pair_hidden_delta = (pair_delta @ self.params["w2"].T) * (1 - pair_hidden ** 2)
                        gradients["w1"] += pair_input.T @ pair_hidden_delta
                        gradients["b1"] += pair_hidden_delta.sum(axis=0)
                if self.meta["format"] == CNN_CONVERTED_FORMAT:
                    gradients["cnn_lag_w"] = np.einsum("btd,bh->tdh", cnn_batch[:, :-1, :],
                                                       hidden_delta)
                elif self.meta["format"] == CNN_RESIDUAL_FORMAT:
                    gradients.update(residual_gradients(cnn_cache, delta, self.params))
                if regularization == "l2":
                    for name in ("w1", "w2"):
                        if name in gradients:
                            loss_sum += len(indices) * strength * .5 * float(np.sum(self.params[name] ** 2))
                            gradients[name] += strength * self.params[name]
                if adaptation_mode != "standard":
                    for name in gradients:
                        difference = self.params[name] - reference_params[name]
                        loss_sum += len(indices) * .1 * float(np.mean(difference ** 2))
                        gradients[name] += .2 * difference / difference.size
                norm = math.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
                if not math.isfinite(norm):
                    raise ValueError("nonfinite gradient")
                self.meta["steps"] += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                    self.first[name] = .9 * self.first[name] + .1 * gradient
                    self.second[name] = .999 * self.second[name] + .001 * gradient ** 2
                    optimizer_steps = self.meta["steps"] - self.meta.get("optimizer_reset_step", 0)
                    first = self.first[name] / (1 - .9 ** optimizer_steps)
                    second = self.second[name] / (1 - .999 ** optimizer_steps)
                    if optimizer == "AdamW" and name in ("w1", "w2", "temporal_w", "degradation_w",
                                                         "cnn_w", "cnn_head_w", "cnn_lag_w"):
                        self.params[name] *= 1 - self.meta["learning_rate"] * weight_decay
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x, windows=None):
        """逐行输出剩余循环数；无可靠窗口时新增分支为零。"""
        if self.meta["format"] == CNN_SINGLE_FORMAT:
            return single_predict(self, x, windows)
        if self.meta["format"] == CNN_PAPER_FORMAT:
            return paper_predict(self, x, windows)
        temporal = self.temporal_features(x, windows)
        degradation = self.degradation_features(x, windows)
        cnn_windows = normalized_windows(self, x, windows) if self.meta["format"] in CNN_FORMATS else None
        _, logits = self.forward(self.normalized(x), temporal, degradation, cnn_windows)
        if self.meta["format"] == CNN_RESIDUAL_FORMAT:
            correction, _ = residual_forward(cnn_windows, self.params)
            logits += correction
        if self.meta["task"] == "classification":
            logits -= logits.max(axis=1, keepdims=True)
            result = np.exp(logits)
            return result / result.sum(axis=1, keepdims=True)
        return np.maximum(0, logits[:, 0] * self.meta["target_scale"] + self.meta["target_mean"])

    def save(self, path):
        self.validate()
        arrays = {**self.params, **{"adam_first_" + k: v for k, v in self.first.items()},
                  **{"adam_second_" + k: v for k, v in self.second.items()}, "mean": self.mean, "scale": self.scale,
                  "metadata": np.array(json.dumps(self.meta, sort_keys=True, separators=(",", ":"), allow_nan=False))}
        # Fixed ZIP metadata avoids changing the identity solely because of wall-clock time.
        with Path(path).open("xb") as stream, zipfile.ZipFile(stream, "w", compression=zipfile.ZIP_STORED) as archive:
            for name in sorted(arrays):
                buffer = io.BytesIO()
                np.lib.format.write_array(buffer, arrays[name], allow_pickle=False)
                info = zipfile.ZipInfo(name + ".npy", date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o600 << 16
                archive.writestr(info, buffer.getvalue())

    @classmethod
    def load(cls, path):
        path = Path(path)
        if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CHECKPOINT_BYTES:
            raise ValueError("checkpoint must be a regular file no larger than 16 MiB")
        with zipfile.ZipFile(path) as archive:
            if "metadata.npy" not in archive.namelist():
                raise ValueError("checkpoint metadata is missing")
            with archive.open("metadata.npy") as stream:
                metadata = np.lib.format.read_array(stream, allow_pickle=False)
        if metadata.ndim != 0 or metadata.dtype.kind != "U":
            raise ValueError("invalid checkpoint metadata")
        checkpoint_format = json.loads(str(metadata)).get("format")
        if checkpoint_format not in (FORMAT, TEMPORAL_FORMAT, DEGRADATION_FORMAT, *CNN_FORMATS):
            raise ValueError("unsupported checkpoint format")
        parameter_names = (PARAMETERS + ("temporal_w", "degradation_w")
                           if checkpoint_format == DEGRADATION_FORMAT else
                           PARAMETERS + ("temporal_w",) if checkpoint_format == TEMPORAL_FORMAT
                           else PARAMETERS)
        if checkpoint_format in CNN_FORMATS:
            checkpoint_metadata = json.loads(str(metadata))
            cnn_names = tuple(parameter_shapes(checkpoint_metadata["cnn_mode"],
                checkpoint_metadata["temporal_window_length"],
                len(checkpoint_metadata["paths"]), checkpoint_metadata["hidden"], "C",
                checkpoint_metadata.get("single_architecture", DEFAULT_SINGLE_ARCHITECTURE)))
            parameter_names = (cnn_names if checkpoint_format == CNN_SINGLE_FORMAT else
                               parameter_names + cnn_names)
        expected = {*parameter_names, *("adam_first_" + k for k in parameter_names),
                    *("adam_second_" + k for k in parameter_names), "mean", "scale", "metadata"}
        with zipfile.ZipFile(path) as archive:
            names = [entry.filename for entry in archive.infolist()]
            if len(names) != len(expected) or set(names) != {name + ".npy" for name in expected} or sum(e.file_size for e in archive.infolist()) > MAX_CHECKPOINT_BYTES:
                raise ValueError("invalid checkpoint archive")
        with np.load(path, allow_pickle=False) as arrays:
            model = cls.__new__(cls)
            metadata = arrays["metadata"]
            if metadata.ndim != 0 or metadata.dtype.kind != "U":
                raise ValueError("invalid checkpoint metadata")
            model.meta = json.loads(str(metadata))
            model.params = {k: arrays[k].copy() for k in parameter_names}
            model.first = {k: arrays["adam_first_" + k].copy() for k in parameter_names}
            model.second = {k: arrays["adam_second_" + k].copy() for k in parameter_names}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
