"""B 任务论文首层规格适配实验：单层时间卷积与五项独立消融。"""

from __future__ import annotations

import math
import re

import numpy as np


FORMAT = "contest.cpu-b-paper-first.v1"
VARIANTS = ("baseline", "log", "smooth", "afcm", "dual", "mva")
HISTORY_LENGTH = 27  # 十点卷积输入之前再保留 17 点，供 18 点因果均值使用。
CNN_LENGTH = 10  # 每次预测只让卷积看到最近十个时点。
KERNEL = 2  # 论文 B 网络第一层的卷积核宽度。
FILTERS = 32  # 论文 B 网络第一层的输出通道数。
DENSE = 50  # 论文 B 网络的全连接层宽度。
_BEARING_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")


def parameter_shapes(feature_count: int, variant: str) -> dict[str, tuple[int, ...]]:
    """返回本实验实际使用的权重形状，供检查点加载与校验。"""
    if variant not in VARIANTS:
        raise ValueError("未知 B 论文首层消融项")
    representation = (CNN_LENGTH - KERNEL + 1) * FILTERS + (4 if variant == "afcm" else 0)
    shapes = {"first_conv_w": (KERNEL, feature_count, FILTERS),
              "first_conv_b": (FILTERS,),
              "first_dense_w": (representation, DENSE),
              "first_dense_b": (DENSE,),
              "first_rul_w": (DENSE, 1), "first_rul_b": (1,)}
    if variant == "dual":
        shapes.update(first_health_w=(DENSE, 3), first_health_b=(3,))
    return shapes


def initialize(model, variant: str, history_length: int) -> bool:
    """从已读取的父检查点建立随机权重 CNN；后续轮次继承采纳的 CNN。"""
    if variant not in VARIANTS or history_length != HISTORY_LENGTH:
        raise ValueError("论文首层实验须选定一项消融，并使用 27 点历史")
    if model.meta["format"] == FORMAT:
        if (model.meta.get("paper_first_variant") != variant or
                model.meta.get("temporal_window_length") != history_length):
            raise ValueError("已采纳 CNN 的结构与预处理方案必须保持一致")
        return False
    if model.meta["format"] != "contest.cpu-mlp.v1" or model.meta.get("profile") != "B":
        raise ValueError("论文首层实验需要官方 B 任务父检查点")
    shapes = parameter_shapes(len(model.meta["paths"]), variant)
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], 20261126, 32]))
    params = {}  # 仅保存参加预测的 CNN 张量，不附带闲置父 MLP 权重。
    for name, shape in shapes.items():
        if name.endswith("_w"):
            params[name] = rng.normal(0, math.sqrt(2 / np.prod(shape[:-1])), shape)
        else:
            params[name] = np.zeros(shape, dtype=np.float64)
    model.params = params
    model.first = {name: np.zeros_like(value) for name, value in params.items()}
    model.second = {name: np.zeros_like(value) for name, value in params.items()}
    model.meta.update(format=FORMAT, cnn_mode="paper-first", cnn_initialization="fresh",
                      paper_first_variant=variant, temporal_window_length=history_length,
                      continuity_threshold=0.0,
                      parameter_count=sum(value.size for value in params.values()),
                      optimizer_reset_step=model.meta["steps"])
    model.validate()
    return True


def input_windows(model, current: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """检查当前行与 27 点因果历史，再应用指定的输入变换。"""
    if windows is None:
        windows = np.repeat(current[:, None, :], HISTORY_LENGTH, axis=1)
    if (windows.shape != (len(current), HISTORY_LENGTH, len(model.meta["paths"])) or
            not np.all(np.isfinite(windows)) or
            not np.array_equal(windows[:, -1, :], current)):
        raise ValueError("B CNN 窗口必须只含当前及过去行，末行须等于当前输入")
    variant = model.meta["paper_first_variant"]
    if variant == "log":
        return np.sign(windows[:, -CNN_LENGTH:, :]) * np.log1p(np.abs(windows[:, -CNN_LENGTH:, :]))
    if variant == "smooth":
        # 只取每个目标时点之前最多 18 个值；左端缺失由最早已见值补齐。
        return np.stack([windows[:, stop - 18:stop, :].mean(axis=1)
                         for stop in range(HISTORY_LENGTH - CNN_LENGTH + 1, HISTORY_LENGTH + 1)], axis=1)
    return windows[:, -CNN_LENGTH:, :]


def scaler_rows(model, current: np.ndarray, windows: np.ndarray) -> np.ndarray:
    """取每行预处理后的最新特征，仅用于本轮合法训练池的均值方差。"""
    return input_windows(model, current, windows)[:, -1, :]


def standardized_windows(model, current: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """按检查点统计量标准化卷积输入，不从验证或封存行拟合统计量。"""
    return np.clip((input_windows(model, current, windows) - model.mean) / model.scale, -8, 8)


def _membership(values: np.ndarray, centers: np.ndarray, fuzziness: float) -> np.ndarray:
    """计算 FCM 隶属度，每行合计为 1。"""
    squared = np.maximum(((values[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2), 1e-12)
    inverse = squared ** (-1 / (fuzziness - 1))
    return inverse / inverse.sum(axis=1, keepdims=True)


def _fcm(values: np.ndarray, count: int, fuzziness: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """在合法训练样本上迭代 FCM 中心与隶属度。"""
    rng = np.random.default_rng(seed)
    centers = values[rng.choice(len(values), count, replace=False)].copy()
    for _ in range(40):
        membership = _membership(values, centers, fuzziness)
        powered = membership ** fuzziness
        updated = (powered.T @ values) / np.maximum(powered.sum(axis=0)[:, None], 1e-12)
        if np.max(np.abs(updated - centers)) < 1e-5:
            centers = updated
            break
        centers = updated
    return centers, _membership(values, centers, fuzziness)


def fit_afcm(model, current: np.ndarray, windows: np.ndarray, targets: np.ndarray) -> dict:
    """比较聚类数与模糊系数，只用本轮训练池更新 AFCM 状态。"""
    if model.meta["paper_first_variant"] != "afcm":
        return {}
    values = standardized_windows(model, current, windows)[:, -1, :]
    sampled = values[np.linspace(0, len(values) - 1, min(500, len(values)), dtype=int)]
    if len(sampled) < 4:
        raise ValueError("AFCM 至少需要四个合法训练样本")
    candidates = []  # PC 越大越好，熵与 Xie-Beni 指数越小越好。
    for count in (2, 3, 4):
        for fuzziness in (1.5, 2.0, 2.5):
            centers, membership = _fcm(sampled, count, fuzziness,
                                       model.meta["seed"] + count * 101 + int(fuzziness * 100))
            distances = ((sampled[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            center_distance = ((centers[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
            np.fill_diagonal(center_distance, np.inf)
            pc = float((membership ** 2).sum() / len(sampled))
            entropy = float(-(membership * np.log(np.maximum(membership, 1e-12))).sum() / len(sampled))
            xb = float(((membership ** fuzziness) * distances).sum() /
                       max(len(sampled) * center_distance.min(), 1e-12))
            candidates.append((count, fuzziness, pc, entropy, xb))
    measures = np.asarray([entry[2:] for entry in candidates])
    ranks = sum(np.argsort(np.argsort(measures[:, index] * direction))
                for index, direction in ((0, -1), (1, 1), (2, 1)))
    count, fuzziness = candidates[int(np.argmin(ranks))][:2]
    centers, membership = _fcm(values, count, fuzziness, model.meta["seed"] + 999)
    # 按合法训练标签对应的平均 RUL 排序，避免各轮的簇编号任意交换。
    average_rul = (membership.T @ targets) / np.maximum(membership.sum(axis=0), 1e-12)
    centers = centers[np.argsort(average_rul)[::-1]]
    model.meta["afcm"] = {"centers": centers.tolist(), "fuzziness": fuzziness,
                          "clusters": count, "training_rows": len(values)}
    return {"clusters": count, "fuzziness": fuzziness, "training_rows": len(values)}


def _afcm_features(model, values: np.ndarray) -> np.ndarray:
    """把四维固定长度的簇隶属度附在卷积输出后；不足四簇补零。"""
    state = model.meta.get("afcm")
    if not state:
        return np.zeros((len(values), 4), dtype=np.float64)
    centers = np.asarray(state["centers"], dtype=np.float64)
    membership = _membership(values, centers, state["fuzziness"])
    return np.pad(membership, ((0, 0), (0, 4 - len(centers))))


def _forward(model, windows: np.ndarray) -> tuple[np.ndarray, np.ndarray | None, tuple]:
    """计算单层卷积、展平、50 单元回归头及可选健康状态头。"""
    params = model.params
    patches = np.stack([windows[:, start:start + KERNEL, :]
                        for start in range(CNN_LENGTH - KERNEL + 1)], axis=1)
    preconv = np.einsum("btkf,kfc->btc", patches, params["first_conv_w"]) + params["first_conv_b"]
    activated = np.maximum(preconv, 0)
    representation = activated.reshape(len(windows), -1)
    if model.meta["paper_first_variant"] == "afcm":
        representation = np.concatenate((representation, _afcm_features(model, windows[:, -1, :])), axis=1)
    predense = representation @ params["first_dense_w"] + params["first_dense_b"]
    hidden = np.maximum(predense, 0)
    rul = hidden @ params["first_rul_w"] + params["first_rul_b"]
    health = (hidden @ params["first_health_w"] + params["first_health_b"]
              if model.meta["paper_first_variant"] == "dual" else None)
    return rul, health, (patches, preconv, representation, predense, hidden)


def predict(model, current: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """逐行输出非负分钟数；隐藏样本的标签从不进入特征变换。"""
    standardized = standardized_windows(model, current, windows)
    output, _, _ = _forward(model, standardized)
    return np.maximum(0, output[:, 0] * model.meta["target_scale"] + model.meta["target_mean"])


def augment_windows(windows: np.ndarray, targets: np.ndarray, ids: list[str],
                    seed: int) -> tuple[np.ndarray, np.ndarray, int]:
    """仅在同轴承相邻训练行之间生成均值方差样本，不跨设备或触碰 gate。"""
    by_snapshot = {}
    for index, identity in enumerate(ids):
        match = _BEARING_ID.fullmatch(identity)
        if match:
            by_snapshot[(match.group(1), int(match.group(2)))] = index
    pairs = []  # 只使用当前训练池中相邻且同轴承的两行。
    for (bearing, snapshot), index in by_snapshot.items():
        previous = by_snapshot.get((bearing, snapshot - 1))
        if previous is not None:
            pairs.append((previous, index))
    if not pairs:
        return windows, targets, 0
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(pairs), min(len(pairs), len(windows)), replace=False)
    generated = []
    generated_targets = []
    for pair_index in chosen:
        left, right = pairs[pair_index]
        pair = windows[[left, right]]
        # 方差只作小幅扰动，避免把原论文在原始传感器上的算式生搬到标准化特征。
        generated.append(np.clip(pair.mean(axis=0) + 0.1 * pair.var(axis=0), -8, 8))
        generated_targets.append((targets[left] + targets[right]) / 2)
    return (np.concatenate((windows, np.asarray(generated))),
            np.concatenate((targets, np.asarray(generated_targets))), len(generated))


def fit(model, current: np.ndarray, targets: np.ndarray, epochs: int,
        windows: np.ndarray, sample_weights: np.ndarray | None,
        sample_ids: list[str] | None) -> list[float]:
    """用真实 RUL MSE 训练；双头额外使用训练标签构造的三档健康状态。"""
    if windows is None or targets.shape != (len(current),) or len(targets) == 0:
        raise ValueError("B CNN 训练须提供对齐的因果窗口与真实 RUL")
    standardized = standardized_windows(model, current, windows)
    scaled_targets = (targets - model.meta["target_mean"]) / model.meta["target_scale"]
    if model.meta["paper_first_variant"] == "mva":
        if sample_ids is None or len(sample_ids) != len(current):
            raise ValueError("均值方差增强需要训练行 ID 以保证同轴承隔离")
        standardized, scaled_targets, generated = augment_windows(
            standardized, scaled_targets, sample_ids, model.meta["seed"] + model.meta["epochs"])
        model.meta["last_augmentation_count"] = generated
    if sample_weights is not None:
        if len(sample_weights) != len(current) or np.any(sample_weights <= 0):
            raise ValueError("训练权重必须与真实训练行对应")
        if len(standardized) > len(current):
            sample_weights = np.concatenate((sample_weights, np.ones(len(standardized) - len(current))))
    if model.meta["paper_first_variant"] == "dual":
        # 三档目标只由本轮训练标签的分位点确定；门控与封存标签不参与。
        boundaries = np.quantile(targets, (1 / 3, 2 / 3))
        health_targets = np.searchsorted(boundaries, targets)
    else:
        health_targets = None
    losses = []
    optimizer = model.meta.get("optimizer", "AdamW")
    decay = model.meta.get("weight_decay", 0.0)
    regularization = model.meta.get("regularization", "none")
    strength = model.meta.get("regularization_strength", 0.0)
    for _ in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        order = rng.permutation(len(standardized))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start:start + model.meta["batch_size"]]
            output, health, cache = _forward(model, standardized[indices])
            patches, preconv, representation, predense, hidden = cache
            error = output[:, 0] - scaled_targets[indices]
            weights = sample_weights[indices] if sample_weights is not None else 1.0
            loss_sum += float(np.sum(weights * error ** 2))
            delta = (2 * weights * error / len(indices))[:, None]
            gradients = {"first_rul_w": hidden.T @ delta,
                         "first_rul_b": delta.sum(axis=0)}
            hidden_delta = delta @ model.params["first_rul_w"].T
            if health is not None:
                logits = health - health.max(axis=1, keepdims=True)
                probability = np.exp(logits)
                probability /= probability.sum(axis=1, keepdims=True)
                labels = health_targets[indices]
                loss_sum += float(0.2 * np.sum(-np.log(np.maximum(
                    probability[np.arange(len(indices)), labels], 1e-12))))
                health_delta = probability
                health_delta[np.arange(len(indices)), labels] -= 1
                health_delta *= 0.2 / len(indices)
                gradients["first_health_w"] = hidden.T @ health_delta
                gradients["first_health_b"] = health_delta.sum(axis=0)
                hidden_delta += health_delta @ model.params["first_health_w"].T
            dense_delta = hidden_delta * (predense > 0)
            gradients["first_dense_w"] = representation.T @ dense_delta
            gradients["first_dense_b"] = dense_delta.sum(axis=0)
            represented_delta = dense_delta @ model.params["first_dense_w"].T
            conv_delta = represented_delta[:, :9 * FILTERS].reshape(preconv.shape) * (preconv > 0)
            gradients["first_conv_w"] = np.einsum("btkf,btc->kfc", patches, conv_delta)
            gradients["first_conv_b"] = conv_delta.sum(axis=(0, 1))
            if regularization == "l2":
                for name in ("first_conv_w", "first_dense_w", "first_rul_w"):
                    gradients[name] += strength * model.params[name]
                    loss_sum += float(len(indices) * strength * 0.5 *
                                      np.sum(model.params[name] ** 2))
            norm = math.sqrt(sum(float(np.sum(value ** 2)) for value in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("B CNN 梯度非有限值")
            model.meta["steps"] += 1
            step = model.meta["steps"] - model.meta.get("optimizer_reset_step", 0)
            for name, gradient in gradients.items():
                gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = 0.9 * model.first[name] + 0.1 * gradient
                model.second[name] = 0.999 * model.second[name] + 0.001 * gradient ** 2
                first = model.first[name] / (1 - 0.9 ** step)
                second = model.second[name] / (1 - 0.999 ** step)
                if optimizer == "AdamW" and name.endswith("_w"):
                    model.params[name] *= 1 - model.meta["learning_rate"] * decay
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not np.all(np.isfinite(model.params[name])):
                    raise ValueError("B CNN 权重非有限值")
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(standardized))
    model.validate()
    return losses


def adapt_scaler(model, old_mean: np.ndarray, old_scale: np.ndarray,
                 new_mean: np.ndarray, new_scale: np.ndarray) -> None:
    """调整卷积首层，使新旧标准化坐标在裁剪范围内预测连续。"""
    previous = model.params["first_conv_w"].copy()
    ratio = new_scale / old_scale
    shift = (new_mean - old_mean) / old_scale
    model.params["first_conv_w"] = previous * ratio[None, :, None]
    model.params["first_conv_b"] += np.einsum("d,kdf->f", shift, previous)
