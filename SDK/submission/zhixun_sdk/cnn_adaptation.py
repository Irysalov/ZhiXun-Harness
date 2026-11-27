"""B/C 共用的轻量时间 CNN 计算；输入只含当前及已见历史特征。"""

from __future__ import annotations

import numpy as np
import math


CNN_RESIDUAL_FORMAT = "contest.cpu-mlp-cnn-residual.v1"
CNN_CONVERTED_FORMAT = "contest.cpu-mlp-cnn-converted.v1"
CNN_PAPER_FORMAT = "contest.cpu-mlp-cnn-paper-window.v1"
CNN_SINGLE_FORMAT = "contest.cpu-cnn-single-window.v1"
CNN_FORMATS = (CNN_RESIDUAL_FORMAT, CNN_CONVERTED_FORMAT, CNN_PAPER_FORMAT,
               CNN_SINGLE_FORMAT)
CNN_FILTERS = 8
CNN_KERNEL = 3
DEFAULT_SINGLE_ARCHITECTURE = "3x8-mean-12"
SINGLE_ARCHITECTURES = {
    "3x8-mean-12": (3, 8, "mean", 12),
    "3x16-mean-12": (3, 16, "mean", 12),
    "3x8-flat-12": (3, 8, "flat", 12),
    "3x8-mean-50": (3, 8, "mean", 50),
    "3x32-mean-12": (3, 32, "mean", 12),
    "2x8-mean-12": (2, 8, "mean", 12),
}


def enable_cnn(model, mode: str, window_length: int,
               single_architecture: str = DEFAULT_SINGLE_ARCHITECTURE) -> bool:
    """把父 MLP 转为指定 CNN；single 随机初始化，其余模式首次保持父预测。"""
    if mode not in ("residual", "converted", "paper", "single") or not 3 <= window_length <= 10:
        raise ValueError("CNN 模式须为 residual/converted/paper/single，窗口长度须在 3..10")
    if mode in ("paper", "single") and window_length != 10:
        raise ValueError("单层与三层 CNN 实验固定使用 10 点因果窗口")
    if single_architecture not in SINGLE_ARCHITECTURES or (
            mode != "single" and single_architecture != DEFAULT_SINGLE_ARCHITECTURE):
        raise ValueError("单层 CNN 结构只可在 single 模式中选择")
    target_format = {"residual": CNN_RESIDUAL_FORMAT,
                     "converted": CNN_CONVERTED_FORMAT,
                     "paper": CNN_PAPER_FORMAT,
                     "single": CNN_SINGLE_FORMAT}[mode]
    if model.meta["format"] == target_format:
        if (model.meta.get("temporal_window_length") != window_length or
                (mode == "single" and model.meta.get(
                    "single_architecture", DEFAULT_SINGLE_ARCHITECTURE) != single_architecture)):
            raise ValueError("续训必须保持 CNN 窗口长度和单层网络结构")
        return False
    if model.meta["format"] != "contest.cpu-mlp.v1":
        raise ValueError("当前父结构不能无损迁移为所选 CNN")

    feature_count = len(model.meta["paths"])  # 每个时间点的原始输入维度，保持父特征协议。
    hidden_width = model.meta["hidden"]  # 直接转换时继承父 MLP 的隐藏层宽度。
    if mode == "single":
        # 此模式的产物仅保存实际参与预测的 CNN 权重，不夹带未使用的父 MLP 张量。
        kernel, filters, pooling, dense = SINGLE_ARCHITECTURES[single_architecture]
        dense_input = filters if pooling == "mean" else (window_length - kernel + 1) * filters
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], 20261126, 8]))
        model.params = {
            "single_conv_w": rng.normal(0, .12, (kernel, feature_count, filters)),
            "single_conv_b": np.zeros(filters),
            "single_dense_w": rng.normal(0, .12, (dense_input, dense)),
            "single_dense_b": np.zeros(dense),
            "single_output_w": rng.normal(0, .12, (dense, 1)),
            "single_output_b": np.zeros(1),
        }
        model.first = {name: np.zeros_like(value) for name, value in model.params.items()}
        model.second = {name: np.zeros_like(value) for name, value in model.params.items()}
        model.meta.update(format=target_format, cnn_mode=mode,
                          cnn_initialization="fresh", temporal_window_length=window_length,
                          single_architecture=single_architecture,
                          continuity_threshold=0.0, parameter_count=sum(
                              value.size for value in model.params.values()),
                          optimizer_reset_step=model.meta["steps"])
        model.validate()
        return True
    if mode == "residual":
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], 20261126]))
        tensors = {
            "cnn_w": rng.normal(0, np.sqrt(1 / (CNN_KERNEL * feature_count)),
                                (CNN_KERNEL, feature_count, CNN_FILTERS)),
            "cnn_b": np.zeros(CNN_FILTERS, dtype=np.float64),
            "cnn_head_w": np.zeros((CNN_FILTERS, 1), dtype=np.float64),
            "cnn_head_b": np.zeros(1, dtype=np.float64),
        }
    elif mode == "converted":
        # 父 w1 是卷积核的当前时间片；过去时间片从零开始，初始函数完全相同。
        tensors = {"cnn_lag_w": np.zeros((window_length - 1, feature_count, hidden_width),
                                          dtype=np.float64)}
    else:
        tensors = initial_paper_parameters(model, window_length)
    for name, value in tensors.items():
        model.params[name] = value
        model.first[name] = np.zeros_like(value)
        model.second[name] = np.zeros_like(value)
    model.meta.update(format=target_format, cnn_mode=mode,
                      temporal_window_length=window_length, continuity_threshold=0.0,
                      parameter_count=model.meta["parameter_count"] +
                      sum(value.size for value in tensors.values()))
    model.validate()
    return True


def parameter_shapes(mode: str, window_length: int, feature_count: int,
                     hidden_width: int, profile: str | None = None,
                     single_architecture: str = DEFAULT_SINGLE_ARCHITECTURE) -> dict[str, tuple[int, ...]]:
    """返回新 CNN 权重的固定形状，供检查点加载器逐项核验。"""
    if mode == "residual":
        return {"cnn_w": (CNN_KERNEL, feature_count, CNN_FILTERS),
                "cnn_b": (CNN_FILTERS,), "cnn_head_w": (CNN_FILTERS, 1),
                "cnn_head_b": (1,)}
    if mode == "converted":
        return {"cnn_lag_w": (window_length - 1, feature_count, hidden_width)}
    if mode == "single":
        kernel, filters, pooling, dense = SINGLE_ARCHITECTURES[single_architecture]
        dense_input = filters if pooling == "mean" else (window_length - kernel + 1) * filters
        return {"single_conv_w": (kernel, feature_count, filters),
                "single_conv_b": (filters,),
                "single_dense_w": (dense_input, dense), "single_dense_b": (dense,),
                "single_output_w": (dense, 1), "single_output_b": (1,)}
    if mode == "paper":
        specification = paper_specification(profile, window_length, hidden_width)
        first, second, third = specification["filters"]
        positions = specification["positions"]
        dense = specification["dense"]
        kernel = specification["kernel"]
        return {
            "paper_lag_w": (kernel - 1, feature_count, hidden_width),
            "paper_extra_w": (kernel, feature_count, first - hidden_width),
            "paper_extra_b": (first - hidden_width,),
            "paper_conv2_w": (first, second), "paper_conv2_b": (second,),
            "paper_conv3_w": (second, third), "paper_conv3_b": (third,),
            "paper_dense_w": (positions * third, dense), "paper_dense_b": (dense,),
            "paper_output_w": (dense - hidden_width, 1),
        }
    raise ValueError("未知 CNN 模式")


def normalized_windows(model, current: np.ndarray,
                       windows: np.ndarray | None) -> np.ndarray:
    """按父检查点统计量归一化因果窗口；无历史时重复当前行。"""
    length = model.meta["temporal_window_length"]
    if windows is None:
        windows = np.repeat(current[:, None, :], length, axis=1)
    if (windows.shape != (len(current), length, current.shape[1]) or
            not np.all(np.isfinite(windows)) or
            not np.array_equal(windows[:, -1, :], current)):
        raise ValueError("CNN 窗口必须以当前输入结尾，且只能包含有限数值")
    return np.clip((windows - model.mean) / model.scale, -10, 10)


def residual_forward(windows: np.ndarray, params: dict) -> tuple[np.ndarray, tuple]:
    """计算三步局部卷积的修正值，同时保留反向传播需要的中间结果。"""
    patches = np.stack([windows[:, index:index + CNN_KERNEL, :]
                        for index in range(windows.shape[1] - CNN_KERNEL + 1)], axis=1)
    convolution = np.einsum("bpkd,kdf->bpf", patches, params["cnn_w"]) + params["cnn_b"]
    activated = np.tanh(convolution)
    pooled = activated.mean(axis=1)
    correction = pooled @ params["cnn_head_w"] + params["cnn_head_b"]
    return correction, (patches, activated, pooled)


def residual_gradients(cache: tuple, delta: np.ndarray, params: dict) -> dict[str, np.ndarray]:
    """从回归误差求 CNN 各层梯度，与父 MLP 梯度一同交给原优化器。"""
    patches, activated, pooled = cache
    pooled_gradient = delta @ params["cnn_head_w"].T
    activated_gradient = np.repeat(pooled_gradient[:, None, :] / activated.shape[1],
                                   activated.shape[1], axis=1)
    convolution_gradient = activated_gradient * (1 - activated ** 2)
    return {
        "cnn_head_w": pooled.T @ delta,
        "cnn_head_b": delta.sum(axis=0),
        "cnn_w": np.einsum("bpkd,bpf->kdf", patches, convolution_gradient),
        "cnn_b": convolution_gradient.sum(axis=(0, 1)),
    }


def single_windows(model, current: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """校验十点因果窗口，只按训练池统计量标准化并裁剪到 [-8, 8]。"""
    if windows is None:
        windows = np.repeat(current[:, None, :], 10, axis=1)
    if (windows.shape != (len(current), 10, len(model.meta["paths"])) or
            not np.all(np.isfinite(windows)) or
            not np.array_equal(windows[:, -1, :], current)):
        raise ValueError("单层 CNN 输入必须是以当前行为末端的十点因果窗口")
    return np.clip((windows - model.mean) / model.scale, -8, 8)


def single_forward(windows: np.ndarray, params: dict,
                   pooling: str = "mean") -> tuple[np.ndarray, tuple]:
    """按检查点的核宽和通道数卷积，再做均值或展平并输出 RUL。"""
    kernel = params["single_conv_w"].shape[0]
    patches = np.stack([windows[:, start:start + kernel, :]
                        for start in range(windows.shape[1] - kernel + 1)], axis=1)
    conv = np.einsum("btkf,kfc->btc", patches, params["single_conv_w"]) + params["single_conv_b"]
    activated = np.maximum(conv, 0)
    representation = (activated.mean(axis=1) if pooling == "mean" else
                      activated.reshape(len(windows), -1))
    dense = representation @ params["single_dense_w"] + params["single_dense_b"]
    hidden = np.maximum(dense, 0)
    output = hidden @ params["single_output_w"] + params["single_output_b"]
    return output, (patches, conv, activated, representation, dense, hidden, pooling)


def single_gradients(cache: tuple, delta: np.ndarray, params: dict) -> dict[str, np.ndarray]:
    """对单层卷积和回归头反传当前行真实 RUL 的均方误差。"""
    patches, conv, activated, representation, dense, hidden, pooling = cache
    dense_delta = (delta @ params["single_output_w"].T) * (dense > 0)
    representation_delta = dense_delta @ params["single_dense_w"].T
    activated_delta = (np.repeat(representation_delta[:, None, :] / activated.shape[1],
                                 activated.shape[1], axis=1) if pooling == "mean" else
                       representation_delta.reshape(activated.shape))
    conv_delta = activated_delta * (conv > 0)
    return {
        "single_output_w": hidden.T @ delta,
        "single_output_b": delta.sum(axis=0),
        "single_dense_w": representation.T @ dense_delta,
        "single_dense_b": dense_delta.sum(axis=0),
        "single_conv_w": np.einsum("btkf,btc->kfc", patches, conv_delta),
        "single_conv_b": conv_delta.sum(axis=(0, 1)),
    }


def single_predict(model, x: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """用单层卷积预测当前行剩余寿命；单位由 B/C 任务标签决定。"""
    architecture = model.meta.get("single_architecture", DEFAULT_SINGLE_ARCHITECTURE)
    pooling = SINGLE_ARCHITECTURES[architecture][2]
    output, _ = single_forward(single_windows(model, x, windows), model.params, pooling)
    return np.maximum(0, output[:, 0] * model.meta["target_scale"] + model.meta["target_mean"])


def single_fit(model, x: np.ndarray, y: np.ndarray, epochs: int,
               windows: np.ndarray, sample_weights: np.ndarray | None) -> list[float]:
    """用 Adam/AdamW 训练 B/C 共用的单层 CNN，并保留真实优化步数。"""
    if type(epochs) is not int or not 1 <= epochs <= 10000 or y.shape != (len(x),):
        raise ValueError("单层 CNN 训练需要合法 epoch 和逐行 RUL 标签")
    standardized = single_windows(model, x, windows)
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    if sample_weights is not None and (sample_weights.shape != (len(x),) or
            not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0)):
        raise ValueError("样本权重必须与训练行一一对应且为正")
    optimizer = model.meta.get("optimizer", "Adam")
    decay = model.meta.get("weight_decay", 0.0)
    regularization = model.meta.get("regularization", "none")
    strength = model.meta.get("regularization_strength", 0.0)
    architecture = model.meta.get("single_architecture", DEFAULT_SINGLE_ARCHITECTURE)
    pooling = SINGLE_ARCHITECTURES[architecture][2]
    losses = []
    for _ in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start:start + model.meta["batch_size"]]
            output, cache = single_forward(standardized[indices], model.params, pooling)
            error = output[:, 0] - target[indices]
            weights = sample_weights[indices] if sample_weights is not None else 1.0
            loss_sum += float(np.sum(weights * error ** 2))
            delta = (2 * weights * error / len(indices))[:, None]
            gradients = single_gradients(cache, delta, model.params)
            if regularization == "l2":
                for name in ("single_conv_w", "single_dense_w", "single_output_w"):
                    loss_sum += len(indices) * strength * .5 * float(np.sum(model.params[name] ** 2))
                    gradients[name] += strength * model.params[name]
            norm = math.sqrt(sum(float(np.sum(value ** 2)) for value in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("单层 CNN 梯度不是有限数")
            model.meta["steps"] += 1
            optimizer_steps = model.meta["steps"] - model.meta.get("optimizer_reset_step", 0)
            for name, gradient in gradients.items():
                gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = .9 * model.first[name] + .1 * gradient
                model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
                first = model.first[name] / (1 - .9 ** optimizer_steps)
                second = model.second[name] / (1 - .999 ** optimizer_steps)
                if optimizer == "AdamW" and name.endswith("_w"):
                    model.params[name] *= 1 - model.meta["learning_rate"] * decay
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not np.all(np.isfinite(model.params[name])):
                    raise ValueError("单层 CNN 权重不是有限数")
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(x))
    model.validate()
    return losses


def paper_specification(profile: str, window_length: int, hidden_width: int) -> dict:
    """给 B/C 三层卷积确定尺寸；C 必须扩宽才能嵌入父 MLP 的 32 个隐单元。"""
    if profile not in ("B", "C") or window_length != 10:
        raise ValueError("论文结构适配仅用于 B/C 的 10 点因果窗口")
    kernel = 2 if profile == "B" else 9
    filters = ((max(32, hidden_width), 64, 128) if profile == "B" else
               (max(16, hidden_width), max(32, hidden_width), 64))
    dense = max(50 if profile == "B" else 10, hidden_width)
    stride2 = 1 if profile == "B" else 2
    stride3 = stride2
    first_positions = window_length - kernel + 1
    second_positions = len(right_aligned_indices(first_positions, stride2))
    final_positions = len(right_aligned_indices(second_positions, stride3))
    return {"kernel": kernel, "filters": filters, "dense": dense,
            "stride2": stride2, "stride3": stride3,
            "positions": final_positions}


def right_aligned_indices(length: int, stride: int) -> np.ndarray:
    """步幅采样保留最新位置，让 C 的两次 stride=2 不丢掉当前行。"""
    return np.arange((length - 1) % stride, length, stride)


def initial_paper_parameters(model, window_length: int) -> dict[str, np.ndarray]:
    """构造三层卷积：父 w1/b1 和 w2/b2 是当前时间片的有效计算路径。"""
    profile = model.meta["profile"]
    hidden = model.meta["hidden"]
    specification = paper_specification(profile, window_length, hidden)
    first, second, third = specification["filters"]
    dense = specification["dense"]
    shapes = parameter_shapes("paper", window_length, len(model.meta["paths"]), hidden, profile)
    tensors = {name: np.zeros(shape, dtype=np.float64) for name, shape in shapes.items()}
    tensors["paper_conv2_w"][:hidden, :hidden] = np.eye(hidden)
    tensors["paper_conv3_w"][:hidden, :hidden] = np.eye(hidden)
    final_position = specification["positions"] - 1
    tensors["paper_dense_w"][final_position * third:final_position * third + hidden, :hidden] = np.eye(hidden)
    # 新通道打破对称，输出路径仍从零开始；父模型预测在首次迁移时完全一致。
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], 20261126, 3]))
    for name in ("paper_extra_w", "paper_conv2_w", "paper_conv3_w"):
        if name == "paper_extra_w" and first > hidden:
            tensors[name][:] = rng.normal(0, 0.02, tensors[name].shape)
        elif name in ("paper_conv2_w", "paper_conv3_w"):
            tensors[name][:, hidden:] = rng.normal(0, 0.02, tensors[name][:, hidden:].shape)
    return tensors


def initialize_paper_from_scratch(model) -> None:
    """只在首次转换时随机初始化全部三层 CNN 权重，并清空父优化器动量。"""
    if model.meta.get("cnn_mode") != "paper":
        raise ValueError("随机初始化仅适用于 B 的三层 CNN")
    rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], 20261126, 31]))
    for name, weights in model.params.items():
        if name in ("w1", "w2") or name.endswith("_w"):
            fan_in = int(np.prod(weights.shape[:-1]))  # 卷积核宽与输入通道共同决定初始方差。
            weights[:] = rng.normal(0, np.sqrt(1 / fan_in), weights.shape)
        else:
            weights.fill(0)
        model.first[name].fill(0)
        model.second[name].fill(0)
    model.meta["optimizer_reset_step"] = model.meta["steps"]
    model.meta["cnn_initialization"] = "fresh"
    model.validate()


def paper_forward(model, windows: np.ndarray) -> tuple[np.ndarray, tuple]:
    """三层时间卷积、展平、全连接回归；返回反向传播所需中间量。"""
    params = model.params
    hidden = model.meta["hidden"]
    spec = paper_specification(model.meta["profile"], windows.shape[1], hidden)
    kernel = spec["kernel"]
    patches = np.stack([windows[:, index:index + kernel, :]
                        for index in range(windows.shape[1] - kernel + 1)], axis=1)
    main_pre = (patches[:, :, -1, :] @ params["w1"] + params["b1"] +
                np.einsum("bpkd,kdh->bph", patches[:, :, :-1, :], params["paper_lag_w"]))
    extra_pre = (np.einsum("bpkd,kdf->bpf", patches, params["paper_extra_w"]) +
                 params["paper_extra_b"])
    first = np.concatenate((np.tanh(main_pre), np.tanh(extra_pre)), axis=2)
    second_input = first[:, right_aligned_indices(first.shape[1], spec["stride2"]), :]
    second_pre = second_input @ params["paper_conv2_w"] + params["paper_conv2_b"]
    second = np.concatenate((second_pre[:, :, :hidden], np.tanh(second_pre[:, :, hidden:])), axis=2)
    third_input = second[:, right_aligned_indices(second.shape[1], spec["stride3"]), :]
    third_pre = third_input @ params["paper_conv3_w"] + params["paper_conv3_b"]
    third = np.concatenate((third_pre[:, :, :hidden], np.tanh(third_pre[:, :, hidden:])), axis=2)
    flat = third.reshape(len(windows), -1)
    dense_pre = flat @ params["paper_dense_w"] + params["paper_dense_b"]
    dense = np.concatenate((dense_pre[:, :hidden], np.tanh(dense_pre[:, hidden:])), axis=1)
    output = (dense[:, :hidden] @ params["w2"] +
              dense[:, hidden:] @ params["paper_output_w"] + params["b2"])
    return output, (patches, first, second_input, second, third_input, third, flat,
                    dense, second_pre, third_pre, dense_pre)


def paper_gradients(model, cache: tuple, delta: np.ndarray) -> dict[str, np.ndarray]:
    """沿三层卷积反传回归误差，父权重与新权重一起接受优化器更新。"""
    patches, first, second_input, second, third_input, third, flat, dense, second_pre, third_pre, dense_pre = cache
    params = model.params
    hidden = model.meta["hidden"]
    spec = paper_specification(model.meta["profile"], model.meta["temporal_window_length"], hidden)
    gradients = {"w2": dense[:, :hidden].T @ delta, "b2": delta.sum(axis=0),
                 "paper_output_w": dense[:, hidden:].T @ delta}
    output_weights = np.concatenate((params["w2"], params["paper_output_w"]), axis=0)
    dense_delta = delta @ output_weights.T
    dense_delta[:, hidden:] *= 1 - np.tanh(dense_pre[:, hidden:]) ** 2
    gradients["paper_dense_w"] = flat.T @ dense_delta
    gradients["paper_dense_b"] = dense_delta.sum(axis=0)
    third_delta = (dense_delta @ params["paper_dense_w"].T).reshape(third.shape)
    third_delta[:, :, hidden:] *= 1 - np.tanh(third_pre[:, :, hidden:]) ** 2
    gradients["paper_conv3_w"] = np.einsum("bpi,bpj->ij", third_input, third_delta)
    gradients["paper_conv3_b"] = third_delta.sum(axis=(0, 1))
    second_selected = third_delta @ params["paper_conv3_w"].T
    second_delta = np.zeros_like(second)
    second_delta[:, right_aligned_indices(second.shape[1], spec["stride3"]), :] = second_selected
    second_delta[:, :, hidden:] *= 1 - np.tanh(second_pre[:, :, hidden:]) ** 2
    gradients["paper_conv2_w"] = np.einsum("bpi,bpj->ij", second_input, second_delta)
    gradients["paper_conv2_b"] = second_delta.sum(axis=(0, 1))
    first_selected = second_delta @ params["paper_conv2_w"].T
    first_delta = np.zeros_like(first)
    first_delta[:, right_aligned_indices(first.shape[1], spec["stride2"]), :] = first_selected
    first_delta *= 1 - first ** 2
    gradients["w1"] = np.einsum("bpd,bph->dh", patches[:, :, -1, :], first_delta[:, :, :hidden])
    gradients["b1"] = first_delta[:, :, :hidden].sum(axis=(0, 1))
    gradients["paper_lag_w"] = np.einsum("bpkd,bph->kdh", patches[:, :, :-1, :],
                                         first_delta[:, :, :hidden])
    gradients["paper_extra_w"] = np.einsum("bpkd,bpf->kdf", patches, first_delta[:, :, hidden:])
    gradients["paper_extra_b"] = first_delta[:, :, hidden:].sum(axis=(0, 1))
    return gradients


def paper_predict(model, current: np.ndarray, windows: np.ndarray | None) -> np.ndarray:
    """在不读取标签或未来行的情况下输出当前 RUL。"""
    standardized = normalized_windows(model, current, windows)
    output, _ = paper_forward(model, standardized)
    return np.maximum(0, output[:, 0] * model.meta["target_scale"] + model.meta["target_mean"])


def paper_fit(model, x: np.ndarray, y: np.ndarray, epochs: int,
              windows: np.ndarray, sample_weights: np.ndarray | None) -> list[float]:
    """沿用父检查点 Adam/AdamW 状态训练论文结构适配版，目标仍是真实 RUL。"""
    if type(epochs) is not int or not 1 <= epochs <= 10000 or windows is None:
        raise ValueError("论文 CNN 续训需要合法 epoch 与因果窗口")
    if y.shape != (len(x),) or not len(x) or not np.all(np.isfinite(y)):
        raise ValueError("回归标签必须与训练行一一对应")
    if sample_weights is not None and (sample_weights.shape != (len(x),) or
                                       not np.all(np.isfinite(sample_weights)) or np.any(sample_weights <= 0)):
        raise ValueError("样本权重必须为正且与训练行一一对应")
    standardized = normalized_windows(model, x, windows)
    target = (y - model.meta["target_mean"]) / model.meta["target_scale"]
    optimizer = model.meta.get("optimizer", "Adam")
    weight_decay = model.meta.get("weight_decay", 0.0)
    regularization = model.meta.get("regularization", "none")
    strength = model.meta.get("regularization_strength", 0.0)
    losses = []
    for _ in range(epochs):
        rng = np.random.default_rng(np.random.SeedSequence([model.meta["seed"], model.meta["epochs"]]))
        order = rng.permutation(len(x))
        loss_sum = 0.0
        for start in range(0, len(order), model.meta["batch_size"]):
            indices = order[start:start + model.meta["batch_size"]]
            output, cache = paper_forward(model, standardized[indices])
            error = output[:, 0] - target[indices]
            weights = sample_weights[indices] if sample_weights is not None else 1.0
            loss_sum += float(np.sum(weights * error ** 2))
            delta = (2 * weights * error / len(indices))[:, None]
            gradients = paper_gradients(model, cache, delta)
            if regularization == "l2":
                for name in ("w1", "w2"):
                    loss_sum += len(indices) * strength * .5 * float(np.sum(model.params[name] ** 2))
                    gradients[name] += strength * model.params[name]
            norm = math.sqrt(sum(float(np.sum(value * value)) for value in gradients.values()))
            if not math.isfinite(norm):
                raise ValueError("论文 CNN 梯度非有限值")
            model.meta["steps"] += 1
            for name, gradient in gradients.items():
                gradient *= min(1.0, 5.0 / max(norm, 1e-12))
                model.first[name] = .9 * model.first[name] + .1 * gradient
                model.second[name] = .999 * model.second[name] + .001 * gradient ** 2
                optimizer_steps = model.meta["steps"] - model.meta.get("optimizer_reset_step", 0)
                first = model.first[name] / (1 - .9 ** optimizer_steps)
                second = model.second[name] / (1 - .999 ** optimizer_steps)
                if optimizer == "AdamW" and (name in ("w1", "w2") or name.endswith("_w")):
                    model.params[name] *= 1 - model.meta["learning_rate"] * weight_decay
                model.params[name] -= model.meta["learning_rate"] * first / (np.sqrt(second) + 1e-8)
                if not np.all(np.isfinite(model.params[name])):
                    raise ValueError("论文 CNN 权重非有限值")
        model.meta["epochs"] += 1
        losses.append(loss_sum / len(x))
    model.validate()
    return losses


def adapt_paper_input(model, old_mean: np.ndarray, old_scale: np.ndarray,
                      new_mean: np.ndarray, new_scale: np.ndarray) -> None:
    """归一化统计改变时换算 CNN 历史卷积，使原始输入的预测保持连续。"""
    ratio = new_scale / old_scale
    shift = (new_mean - old_mean) / old_scale
    old_lag = model.params["paper_lag_w"].copy()
    old_extra = model.params["paper_extra_w"].copy()
    model.params["paper_lag_w"] = old_lag * ratio[None, :, None]
    model.params["paper_extra_w"] = old_extra * ratio[None, :, None]
    model.params["b1"] += np.einsum("d,kdh->h", shift, old_lag)
    model.params["paper_extra_b"] += np.einsum("d,kdf->f", shift, old_extra)
