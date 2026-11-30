"""任务 C 的单源 UKF/EKF 扩展，将队友方案接入 SDK 逐轮训练与预测。"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from .c_ukf_filters import _forward_value
from .c_ukf_mixture import initial_components
from .c_ukf_reference import ReferenceFitter


ENGINE_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")
FORMAT = "zhixun.c-ukf-reference.v2"


def _complete_engines(rows: list[dict], model) -> list[dict]:
    """只从本候选实际训练池整理完整发动机，不补入 gate 或封存数据。"""
    grouped = defaultdict(list)
    for row in rows:
        match = ENGINE_ID.fullmatch(row["id"])
        if match:
            grouped[(match.group(1), match.group(2))].append((int(match.group(3)), row))
    engines = []
    for key, numbered in sorted(grouped.items()):
        numbered.sort(key=lambda pair: pair[0])
        cycles = np.array([cycle for cycle, _ in numbered], dtype=int)
        answers = np.array([row["answer"] for _, row in numbered], dtype=float)
        if (len(cycles) < 20 or not np.array_equal(cycles, np.arange(1, len(cycles) + 1)) or
                not np.allclose(answers, len(cycles) - cycles, atol=1e-5)):
            continue
        features = np.array([row["inputs"]["sensors"] + row["inputs"]["settings"]
                             for _, row in numbered], dtype=float)
        if features.shape != (len(cycles), 24) or not np.isfinite(features).all():
            continue
        # mlp 是本候选检查点在训练设备上的预测观测值，供 UKF 拟合。
        engines.append({"key": key, "x": features, "y": answers, "T": len(cycles),
                        "mlp": np.asarray(model.predict(features), dtype=float)})
    return engines


def fit_extension(rows: list[dict], model, path: Path) -> dict:
    """训练设备内三折选择 24 个队友配置，将胜出的滤波参数写入扩展。"""
    engines = _complete_engines(rows, model)
    if len(engines) < 4:
        raise ValueError("C UKF 至少需要四台完整且获准训练的发动机")
    by_fd = defaultdict(list)
    for engine in engines:
        by_fd[engine["key"][0]].append(engine)
    for group in by_fd.values():
        group.sort(key=lambda item: hashlib.sha256("_".join(item["key"]).encode()).digest())
    # 队友研究使用 28 台设备；更多设备按工况轮流选取，固定哈希保证可复现。
    selected = []
    while len(selected) < 28 and any(by_fd.values()):
        for fd in sorted(by_fd):
            if by_fd[fd] and len(selected) < 28:
                selected.append(by_fd[fd].pop(0))
    fitter = ReferenceFitter(selected)
    keys = tuple(engine["key"] for engine in selected)
    config, selection = fitter.select(keys)
    mixture_config, mixture_selection = fitter.select_mixture(keys, config)
    fitted = fitter.fit(keys)
    context = fitted["context"]
    forward = fitted["forwards"][config["family"]]
    profile = fitted["profiles"][config["family"]]
    # 同机相邻循环的训练分位数供匿名逐行预测识别换机。
    feature_steps = np.concatenate([np.median(np.abs(np.diff(engine["x"], axis=0) /
                                                      model.scale), axis=1) for engine in selected])
    observation_steps = np.concatenate([np.abs(np.diff(engine["mlp"])) for engine in selected])
    feature_limit = float(max(.5, np.quantile(feature_steps, .995) * 1.5))
    observation_limit = float(max(80., np.quantile(observation_steps, .995) * 1.5))
    metadata = {"format": FORMAT, "training_engines": len(selected),
                "training_rows": int(sum(engine["T"] for engine in selected)),
                "chosen_config": config, "mixture_config": mixture_config,
                "inner_selection": selection, "mixture_selection": mixture_selection,
                "method": "teammate-20261130-guarded-mixture-ukf"}
    archive = {"setting_mean": context.setting_mean, "setting_scale": context.setting_scale,
               "centers": context.centers, "knots": forward["knots"],
               "values": forward["values"], "offsets": forward["offsets"],
               "grid": profile["grid"], "curve": profile["curve"],
               "op_bias": profile["op_bias"], "rho": np.array(profile["rho"]),
               "colored": np.array(profile["colored"]), "white": np.array(profile["white"]),
               "op_variance_factors": profile["op_variance_factors"],
               "prior_mean": profile["prior_mean"],
               "prior_covariance": profile["prior_covariance"],
               "lifetimes": np.array([engine["T"] for engine in selected], dtype=float),
               "feature_limit": np.array(feature_limit),
               "observation_limit": np.array(observation_limit),
               "metadata": np.array(json.dumps(metadata, ensure_ascii=False))}
    np.savez_compressed(path, **archive)
    return {"training_engines": len(selected), "training_rows": metadata["training_rows"],
            "chosen_config": config, "mixture_config": mixture_config,
            "inner_rmse": mixture_selection["winner_rmse"],
            "feature_limit": feature_limit, "observation_limit": observation_limit}


class CUKFPredictor:
    """SDK 单行预测器，维护匿名发动机的多个寿命假设及其权重。"""

    def __init__(self, extension: Path, model):
        """读取随候选交付的参数；不得从平台只读目录外读取训练样本。"""
        with np.load(extension, allow_pickle=False) as saved:
            self.parameters = {key: saved[key].copy() for key in saved.files if key != "metadata"}
            metadata = json.loads(str(saved["metadata"]))
        if metadata.get("format") != FORMAT:
            raise ValueError("C UKF 扩展格式不匹配")
        self.config = metadata["chosen_config"]  # 三折内部 RMSE 胜出的配置。
        self.mixture_config = metadata["mixture_config"]  # K1/K3/K5 与证据权重的内部胜出配置。
        self.model = model
        self.previous_features = None  # 匿名预测时的上一行特征。
        self.previous_observation = None  # 匿名预测时的上一行 MLP 观测。
        self._reset()

    def _reset(self) -> None:
        """在新设备开始时恢复按训练机寿命分组的混合先验。"""
        p = self.parameters
        self.state, self.covariance, weights = initial_components(
            p, self.config, p["lifetimes"], self.mixture_config["components"])
        self.log_weights = np.log(weights)
        self.cycle = 0

    def predict(self, features: np.ndarray) -> float:
        """复现队友混合 UKF 的单步更新，返回当前循环的剩余寿命。"""
        current = np.asarray(features, dtype=float)
        observation = float(self.model.predict(current[None, :])[0])
        p = self.parameters
        if self.previous_features is not None:
            distance = float(np.median(np.abs((current - self.previous_features) / self.model.scale)))
            if (distance > p["feature_limit"] or
                    abs(observation - self.previous_observation) > p["observation_limit"]):
                self._reset()
        self.previous_features = current.copy()
        self.previous_observation = observation
        self.cycle += 1
        rho = float(p["rho"])
        if self.cycle > 1:
            transition = np.array([1., 1., rho])
            self.state *= transition
            self.covariance *= transition[None, :, None] * transition[None, None, :]
            self.covariance[:, 2, 2] += (1 - rho ** 2) * float(p["colored"])
        setting = (current[21:] - p["setting_mean"]) / p["setting_scale"]
        condition = int(np.argmin(((p["centers"] - setting) ** 2).sum(axis=1)))
        bias = float(np.interp(self.cycle, p["grid"], p["curve"]) + p["op_bias"][condition])
        variance_noise = (self.config["r_scale"] * float(p["op_variance_factors"][condition]) *
                          float(p["white"]))
        forward = (p["knots"], p["values"], p["offsets"], self.config["family"] == "monotone")
        chol = np.linalg.cholesky((self.covariance + self.covariance.swapaxes(-1, -2)) / 2 +
                                  np.eye(3)[None] * 1e-9) * np.sqrt(3.)
        directions = chol.swapaxes(-1, -2)
        points = np.concatenate((self.state[:, None, :],
                                 self.state[:, None, :] + directions,
                                 self.state[:, None, :] - directions), axis=1)
        mapped = (_forward_value(points[:, :, 0] - self.cycle, condition, forward) +
                  points[:, :, 1] + points[:, :, 2] + bias)
        mean_weights = np.r_[0., np.full(6, 1 / 6.)]
        covariance_weights = mean_weights.copy()
        covariance_weights[0] = 2.
        expected = mapped @ mean_weights
        residual = mapped - expected[:, None]
        variance = np.sum(covariance_weights * residual ** 2, axis=1) + variance_noise
        cross = np.sum((points - self.state[:, None, :]) *
                       (covariance_weights * residual)[:, :, None], axis=1)
        gain = cross / variance[:, None]
        innovation = observation - expected
        log_likelihood = -.5 * (np.log(2 * np.pi) + np.log(variance) +
                               innovation ** 2 / variance)
        self.log_weights += self.mixture_config["evidence_power"] * log_likelihood
        maximum = np.max(self.log_weights)
        weights = np.exp(self.log_weights - maximum)
        weights /= weights.sum()
        self.log_weights = np.log(weights)
        self.state += gain * innovation[:, None]
        self.covariance -= variance[:, None, None] * gain[:, :, None] * gain[:, None, :]
        eigenvalues, vectors = np.linalg.eigh(
            (self.covariance + self.covariance.swapaxes(-1, -2)) / 2)
        self.covariance = (vectors * np.maximum(eigenvalues, 1e-8)[:, None, :]) @ vectors.swapaxes(-1, -2)
        return float(max(0., weights @ self.state[:, 0] - self.cycle))
