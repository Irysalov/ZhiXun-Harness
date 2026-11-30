"""队友多初始寿命假设 UKF：维持多个寿命分量并依观测似然更新权重。"""

import numpy as np

from .c_ukf_filters import _forward_value, _project_covariance


_IDENTITY = np.eye(3)
_TRANSFORM_MEAN = np.r_[0.0, np.full(6, 1.0 / 6.0)]
_TRANSFORM_COVARIANCE = _TRANSFORM_MEAN.copy()
_TRANSFORM_COVARIANCE[0] = 2.0
_COMPONENT_DIAGNOSTICS = (
    "weights", "component_T", "component_variance", "log_weights",
    "innovation", "innovation_variance", "log_innovation_variance",
    "component_log_likelihood",
)


def _parameters(base_config):
    """核对基础 UKF 的噪声与先验参数，并补齐默认值。"""
    defaults = {"r_scale": 1.0, "prior_corr": 0.8,
                "age_shrink": 1.0, "q_scale": 1.0}
    parameters = {key: float(base_config.get(key, default))
                  for key, default in defaults.items()}
    if str(base_config.get("algorithm", "UKF")).upper() != "UKF":
        raise ValueError("mixture components require algorithm='UKF'")
    if not all(np.isfinite(value) for value in parameters.values()):
        raise ValueError("base configuration parameters must be finite")
    if parameters["r_scale"] <= 0 or parameters["q_scale"] < 0:
        raise ValueError("r_scale must be positive and q_scale nonnegative")
    return parameters


def initial_components(profile, base_config, lifetimes, K):
    """将训练设备寿命等量分组，建立 K 个保留总体一、二阶矩的先验。"""
    lifetimes = np.asarray(lifetimes, dtype=float).reshape(-1)
    if not len(lifetimes) or not np.isfinite(lifetimes).all():
        raise ValueError("source lifetimes must be finite and nonempty")
    if int(K) != K or K < 1:
        raise ValueError("K must be a positive integer")
    K = min(int(K), len(lifetimes))
    parameters = _parameters(base_config)
    prior_mean = np.asarray(profile["prior_mean"], dtype=float).reshape(2)
    prior_covariance = np.asarray(
        profile["prior_covariance"], dtype=float).reshape(2, 2).copy()
    colored = float(np.asarray(profile["colored"]).reshape(()))
    if (not np.isfinite(prior_mean).all()
            or not np.isfinite(prior_covariance).all()
            or not np.isfinite(colored) or colored < 0):
        raise ValueError("initial prior must be finite with colored>=0")
    assert np.isclose(prior_mean[0], lifetimes.mean(), rtol=1e-12, atol=1e-10), (
        "profile lifetime mean must equal the supplied source lifetime mean")
    correlation_scale = parameters["prior_corr"] / 0.8
    prior_covariance[0, 1] *= correlation_scale
    prior_covariance[1, 0] *= correlation_scale

    if K == 1:
        means = np.r_[prior_mean, 0.0][None, :]
        covariance = np.zeros((1, 3, 3))
        covariance[0, :2, :2] = prior_covariance
        covariance[0, 2, 2] = colored
        return means, covariance, np.ones(1)

    A, B, C = (prior_covariance[0, 0], prior_covariance[0, 1],
               prior_covariance[1, 1])
    if A <= 0 or not np.allclose(prior_covariance, prior_covariance.T):
        raise ValueError("lifetime/bias prior must be symmetric with A>0")
    slope = B / A
    residual = C - B * B / A
    delta = A - np.var(lifetimes)
    if residual < 0 or delta < 0:
        raise ValueError("source lifetimes and prior need nonnegative residual variances")

    ordered = np.sort(lifetimes)
    sizes = np.full(K, len(ordered) // K, dtype=int)
    sizes[:len(ordered) % K] += 1
    group = np.repeat(np.arange(K), sizes)
    lifetime_mean = np.bincount(group, weights=ordered, minlength=K) / sizes
    centered = ordered - lifetime_mean[group]
    lifetime_variance = (np.bincount(group, weights=centered * centered,
                                    minlength=K) / sizes + delta)
    means = np.zeros((K, 3))
    means[:, 0] = lifetime_mean
    means[:, 1] = prior_mean[1] + slope * (lifetime_mean - prior_mean[0])
    covariance = np.zeros((K, 3, 3))
    covariance[:, 0, 0] = lifetime_variance
    covariance[:, 0, 1] = slope * lifetime_variance
    covariance[:, 1, 0] = covariance[:, 0, 1]
    covariance[:, 1, 1] = residual + slope * slope * lifetime_variance
    covariance[:, 2, 2] = colored
    return means, covariance, sizes.astype(float) / len(ordered)


def _run_group(observations, conditions, means, prior_covariance, prior_weights,
               colored, white, rho, age_curve, operation_bias,
               operation_factors, forward, parameters, evidence_power,
               diagnostics):
    """并行更新所有候选配置及其寿命分量，按似然调整分量权重。"""
    count, K, steps = len(evidence_power), len(prior_weights), len(observations)
    state = np.broadcast_to(means, (count, K, 3)).reshape(-1, 3).copy()
    covariance = np.broadcast_to(
        prior_covariance, (count, K, 3, 3)).reshape(-1, 3, 3).copy()
    log_weights = np.broadcast_to(np.log(prior_weights), (count, K)).copy()
    transition = np.array([1.0, 1.0, rho])
    process_variance = parameters["q_scale"] * (1.0 - rho ** 2) * colored
    predictions = np.empty((count, steps))
    summary = None
    if diagnostics:
        initial_minimum = np.linalg.eigvalsh(covariance)[:, 0].reshape(count, K).min(axis=1)
        summary = {key: np.empty((count, steps, K))
                   for key in _COMPONENT_DIAGNOSTICS}
        summary.update({
            "gain_min": np.full((count, 3), np.inf),
            "gain_max": np.full((count, 3), -np.inf),
            "max_abs_innovation": np.zeros(count),
            "min_innovation_variance": np.full(count, np.inf),
            "min_covariance_eigenvalue": initial_minimum.copy(),
            "min_raw_covariance_eigenvalue": initial_minimum.copy(),
            "weight_norm_error": np.zeros(count),
            "posterior_T": np.empty((count, steps)),
            "variance": np.empty((count, steps)),
        })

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
        factor_root = np.sqrt(operation_factors[condition])
        measurement_variance = (parameters["r_scale"] * factor_root
                                * white * factor_root)
        chol = np.linalg.cholesky(
            (covariance + covariance.swapaxes(-1, -2)) / 2.0
            + _IDENTITY[None, :, :] * 1e-9) * np.sqrt(3.0)
        displacement = chol.swapaxes(-1, -2)
        points = np.concatenate((state[:, None, :],
                                 state[:, None, :] + displacement,
                                 state[:, None, :] - displacement), axis=1)
        mapped = (_forward_value(points[:, :, 0] - time, condition, forward)
                  + points[:, :, 1] + points[:, :, 2] + bias)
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
        innovation = observation - predicted_observation

        # 用更新前的预测残差和完整方差计算观测似然，再调整各寿命假设权重。
        log_variance = np.log(innovation_variance).reshape(count, K)
        log_likelihood = -0.5 * (
            np.log(2.0 * np.pi) + log_variance
            + (innovation * innovation / innovation_variance).reshape(count, K))
        log_weights += evidence_power[:, None] * log_likelihood
        maximum = np.max(log_weights, axis=1, keepdims=True)
        log_normalizer = maximum + np.log(
            np.exp(log_weights - maximum).sum(axis=1, keepdims=True))
        log_weights -= log_normalizer
        weights = np.exp(log_weights)

        state += gain * innovation[:, None]
        covariance -= ((gain * innovation_variance[:, None])[:, :, None]
                       * gain[:, None, :])
        covariance, raw_eigenvalues = _project_covariance(covariance)
        component_T = state[:, 0].reshape(count, K)
        posterior_T = np.sum(weights * component_T, axis=1)
        predictions[:, index] = np.maximum(0.0, posterior_T - time)

        if diagnostics:
            component_variance = covariance[:, 0, 0].reshape(count, K)
            for key, value in (
                ("weights", weights), ("component_T", component_T),
                ("component_variance", component_variance),
                ("log_weights", log_weights),
                ("innovation", innovation.reshape(count, K)),
                ("innovation_variance", innovation_variance.reshape(count, K)),
                ("log_innovation_variance", log_variance),
                ("component_log_likelihood", log_likelihood),
            ):
                summary[key][:, index, :] = value
            summary["posterior_T"][:, index] = posterior_T
            summary["variance"][:, index] = np.sum(
                weights * (component_variance
                           + (component_T - posterior_T[:, None]) ** 2), axis=1)
            grouped_gain = gain.reshape(count, K, 3)
            summary["gain_min"] = np.minimum(
                summary["gain_min"], grouped_gain.min(axis=1))
            summary["gain_max"] = np.maximum(
                summary["gain_max"], grouped_gain.max(axis=1))
            summary["max_abs_innovation"] = np.maximum(
                summary["max_abs_innovation"], np.abs(innovation).reshape(count, K).max(axis=1))
            summary["min_innovation_variance"] = np.minimum(
                summary["min_innovation_variance"], innovation_variance.reshape(count, K).min(axis=1))
            minimum = raw_eigenvalues[:, 0].reshape(count, K).min(axis=1)
            summary["min_raw_covariance_eigenvalue"] = np.minimum(
                summary["min_raw_covariance_eigenvalue"], minimum)
            summary["min_covariance_eigenvalue"] = np.minimum(
                summary["min_covariance_eigenvalue"], np.maximum(minimum, 1e-8))
            summary["weight_norm_error"] = np.maximum(
                summary["weight_norm_error"], np.abs(weights.sum(axis=1) - 1.0))
    if diagnostics and not steps:
        summary["gain_min"].fill(0.0)
        summary["gain_max"].fill(0.0)
        summary["min_innovation_variance"].fill(0.0)
    return predictions, summary


def predict_mixture(mlp, conditions, profile, forward, base_config, lifetimes,
                    configs, diagnostics=False):
    """对每台设备比较单分量、三分量和五分量的逐循环预测。

    输入为同机 MLP 观测、工况、训练误差、观测映射、基础 UKF 参数、训练寿命和混合配置；
    输出为“配置数 × 轨迹行数”的 RUL，供训练设备内部选参。
    """
    observations = np.asarray(mlp, dtype=float).reshape(-1)
    conditions = np.asarray(conditions, dtype=int).reshape(-1)
    if len(observations) != len(conditions):
        raise ValueError("mlp and conditions must have the same length")
    if not np.isfinite(observations).all():
        raise ValueError("mlp observations must be finite")
    if np.any((conditions < 0) | (conditions >= 6)):
        raise ValueError("conditions must lie in [0, 5]")
    parameters = _parameters(base_config)
    lifetimes = np.asarray(lifetimes, dtype=float).reshape(-1)
    if not len(lifetimes) or not np.isfinite(lifetimes).all():
        raise ValueError("source lifetimes must be finite and nonempty")

    knots = np.asarray(forward["knots"], dtype=float).reshape(-1)
    values = np.asarray(forward["values"], dtype=float).reshape(-1)
    offsets = np.asarray(forward["offsets"], dtype=float).reshape(-1)
    if (len(knots) < 2 or len(values) != len(knots)
            or offsets.shape != (6,) or np.any(np.diff(knots) <= 0)):
        raise ValueError("forward needs increasing knots, matching values and six offsets")
    if not all(np.isfinite(a).all() for a in (knots, values, offsets)):
        raise ValueError("forward arrays must be finite")
    prepared_forward = (knots, values, offsets, bool(forward.get("flat_tail", False)))
    colored = float(np.asarray(profile["colored"]).reshape(()))
    white = float(np.asarray(profile["white"]).reshape(()))
    rho = float(profile["rho"])
    if (not np.isfinite([colored, white, rho]).all()
            or not -1.0 <= rho <= 1.0 or colored < 0 or white <= 0):
        raise ValueError("profile requires |rho|<=1, colored>=0 and white>0")
    grid = np.asarray(profile["grid"], dtype=float).reshape(-1)
    curve = np.asarray(profile["curve"], dtype=float).reshape(len(grid))
    age_curve = np.interp(np.arange(1, len(observations) + 1), grid, curve)
    operation_bias = np.asarray(profile["op_bias"], dtype=float).reshape(6)
    operation_factors = np.asarray(profile["op_variance_factors"], dtype=float).reshape(6)
    if (not all(np.isfinite(a).all() for a in
                (grid, curve, operation_bias, operation_factors))
            or np.any(operation_factors <= 0)):
        raise ValueError("profile curves must be finite and operation factors positive")

    configs = list(configs)
    requested = np.array([config.get("components", 5) for config in configs])
    if np.any(~np.isin(requested, (1, 3, 5))):
        raise ValueError("components must be 1, 3 or 5")
    component_counts = np.minimum(requested.astype(int), len(lifetimes))
    evidence_power = np.array([float(config.get("evidence_power", 1.0))
                               for config in configs])
    if not np.isfinite(evidence_power).all() or np.any(evidence_power <= 0):
        raise ValueError("evidence_power must be finite and positive")
    predictions = np.empty((len(configs), len(observations)))
    summaries = None
    if diagnostics:
        max_k = int(component_counts.max()) if len(configs) else 0
        summaries = {
            key: np.zeros((len(configs), len(observations), max_k))
            for key in _COMPONENT_DIAGNOSTICS}
        summaries.update({"algorithm": ["UKF"] * len(configs),
                          "components": component_counts.copy(),
                          "requested_components": requested.astype(int),
                          "evidence_power": evidence_power.copy()})
        for key in ("gain_min", "gain_max"):
            summaries[key] = np.empty((len(configs), 3))
        for key in ("max_abs_innovation", "min_innovation_variance",
                    "min_covariance_eigenvalue", "min_raw_covariance_eigenvalue",
                    "weight_norm_error"):
            summaries[key] = np.empty(len(configs))
        for key in ("posterior_T", "variance"):
            summaries[key] = np.empty((len(configs), len(observations)))
    for K in np.unique(component_counts):
        selected = np.flatnonzero(component_counts == K)
        means, covariance, weights = initial_components(
            profile, base_config, lifetimes, int(K))
        group_predictions, group_summary = _run_group(
            observations, conditions, means, covariance, weights,
            colored, white, rho, age_curve, operation_bias, operation_factors,
            prepared_forward, parameters, evidence_power[selected], diagnostics)
        predictions[selected] = group_predictions
        if diagnostics:
            for key, value in group_summary.items():
                if key in _COMPONENT_DIAGNOSTICS:
                    summaries[key][selected, :, :K] = value
                else:
                    summaries[key][selected] = value
    if diagnostics:
        summaries["posterior_variance"] = summaries["variance"]
        summaries["max_weight_norm_error"] = summaries["weight_norm_error"]
        return predictions, summaries
    return predictions
