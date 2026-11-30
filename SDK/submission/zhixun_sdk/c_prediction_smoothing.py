"""C 任务原 MLP 的匿名因果预测平滑，只读取当前与先前的输入和预测。

平台预测行没有设备编号。最近八次变化中至少六次像同机相邻循环，
且当前一次也达标时，才借用上一条输出；否则返回原预测。此模块不读取标签。
"""

from __future__ import annotations

import os
from collections import deque

import numpy as np


DISTANCE_LIMIT = 1.5  # 父检查点标准差归一化后的特征差中位数上限。
PREDICTION_JUMP_LIMIT = 40.0  # 相邻原始预测的绝对差上限，单位为循环。
HISTORY_SIZE = 8  # 最近八次相邻输入变化用于判断连续性。
REQUIRED_MATCHES = 6  # 八次中至少六次可信，并且当前这一次必须可信。
CURRENT_WEIGHT = 0.5  # 当前原始预测在平滑值中占一半。


def enabled() -> bool:
    """读取 C 平滑实验开关；关闭时完全沿用现有预测方式。"""
    mode = os.environ.get("ZHIXUN_C_CAUSAL_SMOOTHING", "on")
    if mode not in ("off", "on"):
        raise ValueError("ZHIXUN_C_CAUSAL_SMOOTHING 只能为 off 或 on")
    return mode == "on"


class CausalPredictionSmoother:
    """在一次预测流内保存最少量匿名历史，按因果顺序返回寿命预测。"""

    def __init__(self, scale: np.ndarray):
        """使用父模型随检查点继承的特征标准差衡量输入变化。"""
        self.scale = np.asarray(scale, dtype=np.float64)
        self.previous_features: np.ndarray | None = None  # 上一条输入的原始特征。
        self.previous_raw: float | None = None  # 上一条模型直接预测的循环数。
        self.previous_output: float | None = None  # 上一条实际返回给平台的循环数。
        self.recent_matches = deque(maxlen=HISTORY_SIZE)  # 最近八次转换是否可信。

    def predict(self, features: np.ndarray, raw: float) -> float:
        """处理一行；达不到连续性要求时返回原预测并重新积累证据。"""
        current = np.asarray(features, dtype=np.float64)
        value = float(raw)
        if self.previous_features is None:
            connected = False
        else:
            distance = float(np.median(np.abs((current - self.previous_features) /
                                               self.scale)))
            change = value - self.previous_raw
            connected = (distance <= DISTANCE_LIMIT and
                         abs(change) <= PREDICTION_JUMP_LIMIT)
        self.recent_matches.append(connected)
        output = value
        if (connected and len(self.recent_matches) == HISTORY_SIZE and
                sum(self.recent_matches) >= REQUIRED_MATCHES):
            output = max(0.0, CURRENT_WEIGHT * value +
                         (1.0 - CURRENT_WEIGHT) * (self.previous_output - 1.0))
        self.previous_features = current.copy()
        self.previous_raw = value
        self.previous_output = output
        return output
