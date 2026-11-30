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

PARAMETERS = ("w1", "b1", "w2", "b2")
FORMAT = "contest.cpu-mlp.v1"
MAX_CHECKPOINT_BYTES = 16 * 1024 * 1024


class Model:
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
        if m.get("format") != FORMAT or m.get("device") != "cpu" or m.get("task") not in ("classification", "regression"):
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
        if type(m.get("class_balanced_sampling", False)) is not bool:
            raise ValueError("invalid class-balanced sampling flag")
        for name in ("weight_decay", "regularization_strength"):
            value = m.get(name, 0.0)
            if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid optimizer or regularization coefficient")
        input_size, hidden = len(m["paths"]), m["hidden"]
        output = len(classes) if m["task"] == "classification" else 1
        shapes = {"w1": (input_size, hidden), "b1": (hidden,), "w2": (hidden, output), "b2": (output,)}
        for group in (self.params, self.first, self.second):
            if set(group) != set(PARAMETERS):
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

        old_first_weight = self.params["w1"].copy()
        self.params["w1"] = old_first_weight * (new_scale / old_scale)[:, None]
        self.params["b1"] += ((new_mean - old_mean) / old_scale) @ old_first_weight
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
            self.params["w2"] *= ratio
            self.params["b2"] = (self.params["b2"] * old_target_scale +
                                 old_target_mean - new_target_mean) / new_target_scale
            self.meta["target_mean"], self.meta["target_scale"] = new_target_mean, new_target_scale

        self.first = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.second = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.meta["optimizer_reset_step"] = self.meta["steps"]
        self.validate()
        return {"blend": float(blend), "optimizer_restarted": True,
                "training_clip_before": before_clip,
                "training_clip_after": float(np.mean(np.abs((x - self.mean) / self.scale) > 10))}

    def forward(self, x):
        hidden = np.tanh(x @ self.params["w1"] + self.params["b1"])
        return hidden, hidden @ self.params["w2"] + self.params["b2"]

    def fit(self, x, y, epochs, *, parent_model=None):
        """从当前权重续训；可选 L2/KL 约束，AdamW 使用与 Adam 兼容的一阶、二阶状态。"""
        if type(epochs) is not int or not 1 <= epochs <= 10000:
            raise ValueError("epochs must be between 1 and 10000")
        regularization = self.meta.get("regularization", "none")  # 本次续训采用的正则化类型。
        strength = self.meta.get("regularization_strength", 0.0)  # 正则化损失的权重。
        optimizer = self.meta.get("optimizer", "Adam")  # 旧检查点缺少字段时仍按原 Adam 加载。
        weight_decay = self.meta.get("weight_decay", 0.0)  # AdamW 对权重施加的解耦衰减。
        balanced_sampling = self.meta.get("class_balanced_sampling", False)  # 仅 A 实验：每轮等量抽取可见类别。
        if regularization == "kl" and (self.meta["task"] != "classification" or parent_model is None):
            raise ValueError("KL regularization requires a classification parent model")
        if balanced_sampling and self.meta["task"] != "classification":
            raise ValueError("class-balanced sampling requires classification")
        teacher = parent_model.predict(x) if regularization == "kl" else None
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
            if balanced_sampling:
                # 保持训练文件 ID 唯一，只在内存中按类别重抽样；每个 epoch 总步数不变。
                class_positions = [np.flatnonzero(target == label)
                                   for label in range(len(self.meta["classes"]))]
                present_positions = [positions for positions in class_positions if len(positions)]
                per_class, remainder = divmod(len(x), len(present_positions))
                drawn = np.concatenate([
                    rng.choice(positions, per_class + (index < remainder),
                               replace=per_class + (index < remainder) > len(positions))
                    for index, positions in enumerate(present_positions)])
                order = rng.permutation(drawn)
            else:
                order = rng.permutation(len(x))
            loss_sum = 0.0
            for start in range(0, len(order), self.meta["batch_size"]):
                indices = order[start:start + self.meta["batch_size"]]
                batch, expected = x[indices], target[indices]
                hidden, logits = self.forward(batch)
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
                    loss_sum += float(np.sum(error ** 2))
                    delta = (2 * error / len(indices))[:, None]
                gradients = {"w2": hidden.T @ delta, "b2": delta.sum(axis=0)}
                hidden_delta = (delta @ self.params["w2"].T) * (1 - hidden ** 2)
                gradients.update(w1=batch.T @ hidden_delta, b1=hidden_delta.sum(axis=0))
                if regularization == "l2":
                    for name in ("w1", "w2"):
                        loss_sum += len(indices) * strength * .5 * float(np.sum(self.params[name] ** 2))
                        gradients[name] += strength * self.params[name]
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
                    if optimizer == "AdamW" and name in ("w1", "w2"):
                        self.params[name] *= 1 - self.meta["learning_rate"] * weight_decay
                    self.params[name] -= self.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not all(np.all(np.isfinite(p)) for p in self.params.values()):
                    raise ValueError("nonfinite model state")
            self.meta["epochs"] += 1
            epoch_losses.append(loss_sum / len(x))
        self.validate()
        return epoch_losses

    def predict(self, x):
        _, logits = self.forward(self.normalized(x))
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
        expected = {*PARAMETERS, *("adam_first_" + k for k in PARAMETERS), *("adam_second_" + k for k in PARAMETERS), "mean", "scale", "metadata"}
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
            model.params = {k: arrays[k].copy() for k in PARAMETERS}
            model.first = {k: arrays["adam_first_" + k].copy() for k in PARAMETERS}
            model.second = {k: arrays["adam_second_" + k].copy() for k in PARAMETERS}
            model.mean, model.scale = arrays["mean"].copy(), arrays["scale"].copy()
        model.validate()
        return model


def checkpoint_digest(path):
    return "sha256:" + hashlib.sha256(Path(path).read_bytes()).hexdigest()
