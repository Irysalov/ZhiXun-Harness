"""队友单源 UKF 实验的训练端算法，改为只接收 SDK 已批准的训练池。"""

from __future__ import annotations

import hashlib

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.optimize import lsq_linear

from .c_ukf_filters import predict_many
from .c_ukf_mixture import predict_mixture


AGE_GRID = np.array([1, 10, 30, 60, 90, 120, 180, 240, 300, 400], dtype=float)
CONFIGS = [dict(family=family, algorithm=algorithm, r_scale=noise, prior_corr=correlation)
           for family in ("raw", "monotone") for algorithm in ("UKF", "EKF")
           for noise in (1., .5, 2.) for correlation in (.8, 0.)]
MIXTURE_CONFIGS = [dict(components=1, evidence_power=1.)] + [
    dict(components=count, evidence_power=power)
    for count in (3, 5) for power in (1., .2)]


class ConditionContext:
    """仅用训练设备的三个工况设置拟合六个工况中心。"""

    def __init__(self, engines: list[dict]):
        """训练工况聚类；参数随后写入候选扩展供逐行预测。"""
        settings = np.concatenate([engine["x"][:, 21:] for engine in engines])
        self.setting_mean = settings.mean(axis=0)
        self.setting_scale = settings.std(axis=0)
        self.setting_scale[self.setting_scale < 1e-8] = 1.
        normalized = (settings - self.setting_mean) / self.setting_scale
        self.centers, _ = kmeans2(normalized, 6, iter=50, minit="++", seed=42)

    def conditions(self, features: np.ndarray) -> np.ndarray:
        """为一段或一行数据分配工况编号，不读取标签或设备 ID。"""
        setting = (features[:, 21:] - self.setting_mean) / self.setting_scale
        return np.argmin(((setting[:, None] - self.centers) ** 2).sum(axis=2), axis=1)


def _with_conditions(engines: list[dict], context: ConditionContext) -> list[dict]:
    """将训练设备的工况编号和预测观测值放入拟合输入。"""
    return [{**engine, "condition": context.conditions(engine["x"])} for engine in engines]


def _basis(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """复现队友 raw 观测映射的分段线性基函数。"""
    segment = np.clip(np.searchsorted(knots, values, side="right") - 1, 0, len(knots) - 2)
    fraction = (values - knots[segment]) / (knots[segment + 1] - knots[segment])
    design = np.zeros((len(values), len(knots)))
    design[np.arange(len(values)), segment] = 1 - fraction
    design[np.arange(len(values)), segment + 1] = fraction
    return design


def fit_forward(engines: list[dict], family: str) -> dict:
    """按队友方案拟合 raw 或单调观测映射，输入仅包含训练设备。"""
    y = np.concatenate([engine["y"] for engine in engines])
    observation = np.concatenate([engine["mlp"] for engine in engines])
    condition = np.concatenate([engine["condition"] for engine in engines])
    knots = np.unique(np.quantile(y, [0, .2, .4, .6, .8, .95, 1]))
    if len(knots) < 2:
        raise ValueError("训练设备的 RUL 变化不足，无法拟合 UKF 观测映射")
    if family == "raw":
        design = np.column_stack((_basis(y, knots), np.eye(6)[condition]))
        center = observation.mean()
        weight = np.linalg.solve(design.T @ design / len(y) + .01 * np.eye(design.shape[1]),
                                 design.T @ (observation - center) / len(y))
        values = center + _basis(knots, knots) @ weight[:len(knots)] + weight[len(knots)]
        offsets = weight[len(knots):] - weight[len(knots)]
        return {"knots": knots, "values": values, "offsets": offsets, "flat_tail": False}
    ramps = np.clip((y[:, None] - knots[:-1]) / np.diff(knots), 0, 1)
    design = np.column_stack((np.ones(len(y)), ramps, np.eye(6)[condition]))
    regularizer = np.eye(design.shape[1]) * np.sqrt(.01)
    regularizer[0, 0] = 0
    fit = lsq_linear(np.concatenate((design / np.sqrt(len(y)), regularizer)),
                     np.r_[observation / (100 * np.sqrt(len(y))), np.zeros(design.shape[1])],
                     bounds=(np.r_[-np.inf, np.zeros(len(knots) - 1), np.full(6, -np.inf)],
                             np.full(design.shape[1], np.inf)), tol=1e-9)
    if not fit.success:
        raise ValueError("单调观测映射未收敛")
    weight = fit.x * 100
    values = weight[0] + np.r_[0, np.cumsum(weight[1:len(knots)])] + weight[len(knots)]
    offsets = weight[len(knots):] - weight[len(knots)]
    return {"knots": knots, "values": values, "offsets": offsets, "flat_tail": True}


def forward_response(forward: dict, y: np.ndarray, condition: np.ndarray) -> np.ndarray:
    """计算给定真实 RUL 对应的 MLP 期望观测，只用于训练误差估计。"""
    query = np.clip(y, forward["knots"][0], forward["knots"][-1]) if forward["flat_tail"] else y
    knots = forward["knots"]
    segment = np.clip(np.searchsorted(knots, query, side="right") - 1, 0, len(knots) - 2)
    fraction = (query - knots[segment]) / (knots[segment + 1] - knots[segment])
    return ((1 - fraction) * forward["values"][segment] +
            fraction * forward["values"][segment + 1] + forward["offsets"][condition])


def error_profile(engines: list[dict], measurements: list[np.ndarray]) -> dict:
    """复现队友的逐机留出误差分解：年龄、工况、设备偏差和相关噪声。"""
    errors = [measurement - engine["y"] for measurement, engine in zip(measurements, engines)]
    times = np.concatenate([np.arange(1, engine["T"] + 1) for engine in engines])
    all_errors = np.concatenate(errors)
    curves = []
    for age in AGE_GRID:
        selected = np.abs(times - age) <= 10
        curves.append(all_errors[selected].mean() if selected.any() else curves[-1])
    curve = np.asarray(curves)
    age_residuals = [error - np.interp(np.arange(1, engine["T"] + 1), AGE_GRID, curve)
                     for engine, error in zip(engines, errors)]
    conditions = np.concatenate([engine["condition"] for engine in engines])
    age_error = np.concatenate(age_residuals)
    operation_bias = np.zeros(6)
    for condition in range(6):
        selected = conditions == condition
        engine_count = sum(bool((engine["condition"] == condition).any()) for engine in engines)
        if selected.any():
            operation_bias[condition] = age_error[selected].mean() * engine_count / (engine_count + 3)
    centered = [part - operation_bias[engine["condition"]]
                for part, engine in zip(age_residuals, engines)]
    engine_bias = np.array([part.mean() for part in centered])
    within = [part - part.mean() for part in centered]
    noise = np.concatenate(within)
    covariance = float(noise @ noise / len(noise))
    lag = []
    for shift in (1, 2):
        pairs = [part for part in within if len(part) > shift]
        lag.append(sum(float(part[shift:] @ part[:-shift]) for part in pairs) /
                   max(1, sum(len(part) - shift for part in pairs)))
    rho = float(np.clip(lag[1] / lag[0], 0, .995)) if lag[0] > 1e-8 else 0.
    colored = float(np.clip(lag[0] / max(rho, 1e-6), 0, .95 * (covariance + 1))) if rho > 1e-4 else 0.
    white = float(covariance + 1 - colored)
    operation_factors = np.ones(6)
    for condition in range(6):
        selected = conditions == condition
        if selected.sum() >= 20:
            operation_factors[condition] = np.clip(np.mean(noise[selected] ** 2) /
                                                    max(covariance, 1), .25, 4)
    lifetimes = np.array([engine["T"] for engine in engines], dtype=float)
    joint = np.column_stack((lifetimes, engine_bias))
    prior_covariance = np.atleast_2d(np.cov(joint, rowvar=False, ddof=1))
    prior_covariance = (.8 * prior_covariance + .2 * np.diag(np.diag(prior_covariance)) + np.eye(2))
    return {"grid": AGE_GRID, "curve": curve, "op_bias": operation_bias,
            "rho": rho, "colored": colored, "white": white,
            "op_variance_factors": operation_factors,
            "prior_mean": joint.mean(axis=0), "prior_covariance": prior_covariance}


class ReferenceFitter:
    """按发动机隔离拟合参数，再按三折内部 RMSE 选择队友的 24 种配置。"""

    def __init__(self, engines: list[dict]):
        """缓存训练设备、工况上下文和每组拟合结果，减少重复计算。"""
        self.engines = {engine["key"]: engine for engine in engines}
        self.context_cache: dict[tuple, tuple] = {}
        self.forward_cache: dict[tuple, dict] = {}
        self.fit_cache: dict[tuple, dict] = {}

    def _components(self, keys: tuple) -> tuple:
        """返回指定设备集的工况上下文与训练行。"""
        keys = tuple(sorted(keys))
        if keys not in self.context_cache:
            context = ConditionContext([self.engines[key] for key in keys])
            local = _with_conditions([self.engines[key] for key in keys], context)
            self.context_cache[keys] = (context, local)
        return self.context_cache[keys]

    def _forwards(self, keys: tuple) -> dict:
        """返回同一设备集的 raw 和 monotone 观测映射。"""
        keys = tuple(sorted(keys))
        if keys not in self.forward_cache:
            _, local = self._components(keys)
            self.forward_cache[keys] = {family: fit_forward(local, family)
                                        for family in ("raw", "monotone")}
        return self.forward_cache[keys]

    def fit(self, keys: tuple) -> dict:
        """仅用指定训练设备拟合映射；逐次排除一台设备估计预测误差。"""
        keys = tuple(sorted(keys))
        if keys not in self.fit_cache:
            context, local = self._components(keys)
            forwards = self._forwards(keys)
            errors = {family: {} for family in forwards}
            for held in keys:
                remaining = tuple(key for key in keys if key != held)
                held_context, _ = self._components(remaining)
                held_maps = self._forwards(remaining)
                engine = self.engines[held]
                condition = held_context.conditions(engine["x"])
                for family in forwards:
                    errors[family][held] = (engine["mlp"] -
                                            forward_response(held_maps[family], engine["y"], condition))
            profiles = {family: error_profile(local, [engine["y"] + errors[family][engine["key"]]
                                                      for engine in local])
                        for family in forwards}
            self.fit_cache[keys] = {"context": context, "forwards": forwards,
                                    "profiles": profiles}
        return self.fit_cache[keys]

    def _folds(self, keys: tuple) -> list[list[tuple]]:
        """按 FD 工况和固定哈希把训练设备分成三个互斥内部折。"""
        folds = [[], [], []]
        offset = 0
        for fd in sorted({key[0] for key in keys}):
            ordered = sorted((key for key in keys if key[0] == fd),
                             key=lambda key: hashlib.sha256(("UKF-inner42" + "_".join(key)).encode()).hexdigest())
            for index, key in enumerate(ordered):
                folds[(offset + index) % 3].append(key)
            offset = (offset + len(ordered)) % 3
        if not all(folds):
            raise ValueError("UKF 内部选参至少需要三个可隔离的设备折")
        return folds

    def select(self, keys: tuple) -> tuple[dict, dict]:
        """第一层三折选参：仅从 UKF 配置中选基础滤波器。"""
        squared_error = np.zeros(len(CONFIGS))
        total_rows = 0
        for held in self._folds(keys):
            held_set = set(held)
            model = self.fit(tuple(key for key in keys if key not in held_set))
            for key in held:
                engine = self.engines[key]
                condition = model["context"].conditions(engine["x"])
                for family in ("raw", "monotone"):
                    indices = [index for index, config in enumerate(CONFIGS) if config["family"] == family]
                    predicted = predict_many(engine["mlp"], condition, model["profiles"][family],
                                             model["forwards"][family], [CONFIGS[index] for index in indices])
                    squared_error[indices] += ((predicted - engine["y"]) ** 2).sum(axis=1)
                total_rows += engine["T"]
        scores = np.sqrt(squared_error / total_rows)
        ukf_indices = [index for index, config in enumerate(CONFIGS)
                       if config["algorithm"] == "UKF"]
        winner = min(ukf_indices, key=lambda index: scores[index])
        return CONFIGS[winner], {"selection_rows": total_rows, "winner_rmse": float(scores[winner]),
                                "winner_index": winner, "candidate_rmse": scores.tolist()}

    def select_mixture(self, keys: tuple, base_config: dict) -> tuple[dict, dict]:
        """第二层三折选参：单分量与 3/5 分量共同竞争，允许回退单分量。"""
        squared_error = np.zeros(len(MIXTURE_CONFIGS))
        total_rows = 0
        for held in self._folds(keys):
            held_set = set(held)
            fit_keys = tuple(key for key in keys if key not in held_set)
            fitted = self.fit(fit_keys)
            lifetimes = np.array([self.engines[key]["T"] for key in fit_keys], dtype=float)
            for key in held:
                engine = self.engines[key]
                conditions = fitted["context"].conditions(engine["x"])
                prediction = predict_mixture(
                    engine["mlp"], conditions, fitted["profiles"][base_config["family"]],
                    fitted["forwards"][base_config["family"]], base_config, lifetimes,
                    MIXTURE_CONFIGS)
                squared_error += ((prediction - engine["y"]) ** 2).sum(axis=1)
                total_rows += engine["T"]
        scores = np.sqrt(squared_error / total_rows)
        winner = int(np.argmin(scores))
        return MIXTURE_CONFIGS[winner], {"selection_rows": total_rows,
                                        "winner_rmse": float(scores[winner]),
                                        "winner_index": winner, "candidate_rmse": scores.tolist()}
