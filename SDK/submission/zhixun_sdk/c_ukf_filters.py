"""队友 single-ukf-opt 的滤波公式：并行比较配置，按时间顺序消费观测。"""

import numpy as np


_IDENTITY = np.eye(3)
_TRANSFORM_MEAN = np.r_[0.0, np.full(6, 1.0 / 6.0)]
_TRANSFORM_COVARIANCE = _TRANSFORM_MEAN.copy()
_TRANSFORM_COVARIANCE[0] = 2.0


def _forward_value(y, condition, forward, derivative=False):
    """计算分段线性观测映射；EKF 还会取对应导数。"""
    knots, values, offsets, flat_tail = forward
    query = np.clip(y, knots[0], knots[-1]) if flat_tail else y
    segment = np.clip(np.searchsorted(knots, query, side="right") - 1,
                      0, len(knots) - 2)
    width = knots[segment + 1] - knots[segment]
    fraction = (query - knots[segment]) / width
    result = ((1.0 - fraction) * values[segment]
              + fraction * values[segment + 1] + offsets[condition])
    if not derivative:
        return result
    slope = (values[segment + 1] - values[segment]) / width
    if flat_tail:
        slope = np.where((y < knots[0]) | (y > knots[-1]), 0.0, slope)
    return result, slope


def _project_covariance(covariance):
    """将协方差对称化并限制最小特征值，避免滤波更新出现非正定矩阵。"""
    eigenvalues, eigenvectors = np.linalg.eigh(
        (covariance + covariance.swapaxes(-1, -2)) / 2.0)
    clipped = np.maximum(eigenvalues, 1e-8)
    covariance = ((eigenvectors * clipped[:, None, :])
                  @ eigenvectors.swapaxes(-1, -2))
    return covariance, eigenvalues


def _run_group(observations, conditions, prior_mean, prior_covariance,
               colored, white, rho, age_curve, operation_bias,
               operation_factors, forward, parameters, algorithm,
               diagnostics):
    """按顺序为同一种滤波算法并行计算多组噪声和先验配置。"""
    count = len(parameters["r_scale"])
    steps = len(observations)
    state = np.broadcast_to(np.r_[prior_mean, 0.0], (count, 3)).copy()
    covariance = np.zeros((count, 3, 3))
    covariance[:, :2, :2] = prior_covariance
    correlation_scale = parameters["prior_corr"] / 0.8
    covariance[:, 0, 1] *= correlation_scale
    covariance[:, 1, 0] *= correlation_scale
    covariance[:, 2, 2] = colored
    transition = np.array([1.0, 1.0, rho])
    process_variance = parameters["q_scale"] * (1.0 - rho ** 2) * colored
    predictions = np.empty((count, steps))

    if diagnostics:
        initial_minimum = np.linalg.eigvalsh(covariance)[:, 0]
        summary = {
            "gain_min": np.full((count, 3), np.inf),
            "gain_max": np.full((count, 3), -np.inf),
            "max_abs_innovation": np.zeros(count),
            "min_innovation_variance": np.full(count, np.inf),
            "min_covariance_eigenvalue": initial_minimum.copy(),
            "min_raw_covariance_eigenvalue": initial_minimum.copy(),
            "variance": np.empty((count, steps)),
        }

    for index, observation in enumerate(observations):
        time = index + 1
        if index:
            state *= transition
            covariance = (transition[None, :, None] * covariance
                          * transition[None, None, :])
            covariance[:, 2, 2] += process_variance
        condition = conditions[index]
        bias = (parameters["age_shrink"] * age_curve[index]
                + operation_bias[condition])
        # 与队友 MultiUKF 一致，按工况方差因子缩放白噪声。
        factor_root = np.sqrt(operation_factors[condition])
        measurement_variance = (parameters["r_scale"] * factor_root
                                * white * factor_root)

        if algorithm == "UKF":
            chol = np.linalg.cholesky(
                (covariance + covariance.swapaxes(-1, -2)) / 2.0
                + _IDENTITY[None, :, :] * 1e-9) * np.sqrt(3.0)
            displacement = chol.swapaxes(-1, -2)
            points = np.concatenate((state[:, None, :],
                                     state[:, None, :] + displacement,
                                     state[:, None, :] - displacement), axis=1)
            mapped = (_forward_value(points[:, :, 0] - time,
                                     condition, forward)
                      + points[:, :, 1] + points[:, :, 2] + bias[:, None])
            predicted_observation = mapped @ _TRANSFORM_MEAN
            delta_observation = mapped - predicted_observation[:, None]
            delta_state = points - state[:, None, :]
            innovation_variance = (
                (delta_observation[:, None, :] * _TRANSFORM_COVARIANCE)
                @ delta_observation[:, :, None])[:, 0, 0]
            innovation_variance += measurement_variance
            cross_covariance = (
                (delta_state.swapaxes(-1, -2) * _TRANSFORM_COVARIANCE)
                @ delta_observation[:, :, None])[:, :, 0]
            gain = cross_covariance / innovation_variance[:, None]
        else:
            mapped, slope = _forward_value(state[:, 0] - time,
                                           condition, forward, derivative=True)
            predicted_observation = mapped + state[:, 1] + state[:, 2] + bias
            jacobian = np.column_stack((slope, np.ones(count), np.ones(count)))
            cross_covariance = (covariance @ jacobian[:, :, None])[:, :, 0]
            innovation_variance = (
                jacobian[:, None, :] @ cross_covariance[:, :, None])[:, 0, 0]
            innovation_variance += measurement_variance
            gain = cross_covariance / innovation_variance[:, None]

        innovation = observation - predicted_observation
        state += gain * innovation[:, None]
        if algorithm == "UKF":
            covariance -= ((gain * innovation_variance[:, None])[:, :, None]
                           * gain[:, None, :])
        else:
            left = _IDENTITY[None, :, :] - gain[:, :, None] * jacobian[:, None, :]
            covariance = (left @ covariance @ left.swapaxes(-1, -2)
                          + (gain * measurement_variance[:, None])[:, :, None]
                          * gain[:, None, :])
        covariance, raw_eigenvalues = _project_covariance(covariance)
        predictions[:, index] = np.maximum(0.0, state[:, 0] - time)

        if diagnostics:
            summary["gain_min"] = np.minimum(summary["gain_min"], gain)
            summary["gain_max"] = np.maximum(summary["gain_max"], gain)
            summary["max_abs_innovation"] = np.maximum(
                summary["max_abs_innovation"], np.abs(innovation))
            summary["min_innovation_variance"] = np.minimum(
                summary["min_innovation_variance"], innovation_variance)
            minimum = raw_eigenvalues[:, 0]
            summary["min_raw_covariance_eigenvalue"] = np.minimum(
                summary["min_raw_covariance_eigenvalue"], minimum)
            summary["min_covariance_eigenvalue"] = np.minimum(
                summary["min_covariance_eigenvalue"], np.maximum(minimum, 1e-8))
            summary["variance"][:, index] = covariance[:, 0, 0]

    if diagnostics:
        if not steps:
            summary["gain_min"].fill(0.0)
            summary["gain_max"].fill(0.0)
            summary["min_innovation_variance"].fill(0.0)
        return predictions, summary
    return predictions, None


def predict_many(mlp, conditions, profile, forward, configs, diagnostics=False):
    """对一台设备的轨迹并行计算全部候选配置，输出每种配置的逐循环 RUL。

    输入为 MLP 观测、工况编号、训练误差摘要、寿命观测映射和配置列表；
    输出形状为“配置数 × 轨迹行数”。仅用于训练设备内部选参。
    """
    observations = np.asarray(mlp, dtype=float).reshape(-1)
    conditions = np.asarray(conditions, dtype=int).reshape(-1)
    if len(observations) != len(conditions):
        raise ValueError("mlp and conditions must have the same length")
    if not np.isfinite(observations).all():
        raise ValueError("mlp observations must be finite")
    if np.any((conditions < 0) | (conditions >= 6)):
        raise ValueError("conditions must lie in [0, 5]")

    knots = np.asarray(forward["knots"], dtype=float).reshape(-1)
    values = np.asarray(forward["values"], dtype=float).reshape(-1)
    offsets = np.asarray(forward["offsets"], dtype=float).reshape(-1)
    if (len(knots) < 2 or len(values) != len(knots)
            or offsets.shape != (6,) or np.any(np.diff(knots) <= 0)):
        raise ValueError("forward needs increasing knots, matching values and six offsets")
    if not all(np.isfinite(a).all() for a in (knots, values, offsets)):
        raise ValueError("forward arrays must be finite")
    prepared_forward = (knots, values, offsets, bool(forward.get("flat_tail", False)))

    prior_mean = np.asarray(profile["prior_mean"], dtype=float).reshape(2)
    prior_covariance = np.asarray(profile["prior_covariance"], dtype=float).reshape(2, 2)
    colored = float(np.asarray(profile["colored"]).reshape(()))
    white = float(np.asarray(profile["white"]).reshape(()))
    rho = float(profile["rho"])
    if not (-1.0 <= rho <= 1.0) or colored < 0 or white <= 0:
        raise ValueError("profile requires |rho|<=1, colored>=0 and white>0")
    grid = np.asarray(profile["grid"], dtype=float).reshape(-1)
    curve = np.asarray(profile["curve"], dtype=float).reshape(len(grid))
    age_curve = np.interp(np.arange(1, len(observations) + 1), grid, curve)
    operation_bias = np.asarray(profile["op_bias"], dtype=float).reshape(6)
    operation_factors = np.asarray(profile["op_variance_factors"], dtype=float).reshape(6)
    if np.any(operation_factors <= 0):
        raise ValueError("operation variance factors must be positive")

    configs = list(configs)
    algorithms = np.array([str(c.get("algorithm", "UKF")).upper() for c in configs])
    if np.any(~np.isin(algorithms, ("UKF", "EKF"))):
        raise ValueError("algorithm must be UKF or EKF")
    defaults = {"r_scale": 1.0, "prior_corr": 0.8,
                "age_shrink": 1.0, "q_scale": 1.0}
    parameters = {key: np.array([float(c.get(key, default)) for c in configs])
                  for key, default in defaults.items()}
    if any(not np.isfinite(value).all() for value in parameters.values()):
        raise ValueError("configuration parameters must be finite")
    if np.any(parameters["r_scale"] <= 0) or np.any(parameters["q_scale"] < 0):
        raise ValueError("r_scale must be positive and q_scale nonnegative")

    predictions = np.empty((len(configs), len(observations)))
    summaries = {"algorithm": algorithms.tolist()} if diagnostics else None
    for algorithm in ("UKF", "EKF"):
        selected = np.flatnonzero(algorithms == algorithm)
        if not len(selected):
            continue
        group_parameters = {key: value[selected] for key, value in parameters.items()}
        group_predictions, group_summary = _run_group(
            observations, conditions, prior_mean, prior_covariance,
            colored, white, rho, age_curve, operation_bias, operation_factors,
            prepared_forward, group_parameters, algorithm, diagnostics)
        predictions[selected] = group_predictions
        if diagnostics:
            for key, value in group_summary.items():
                if key not in summaries:
                    summaries[key] = np.empty((len(configs),) + value.shape[1:])
                summaries[key][selected] = value
    if diagnostics:
        return predictions, summaries
    return predictions
