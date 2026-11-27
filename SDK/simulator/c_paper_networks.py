"""C-MAPSS 论文网络的本地对照实现；只供模拟器使用。"""

from __future__ import annotations

from collections import defaultdict
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as functional


WINDOW_LENGTH = 30
CNN_SENSOR_COLUMNS = (1, 2, 3, 6, 7, 8, 10, 11, 12, 13, 14, 16, 19, 20)


class DeepTimeCNN(nn.Module):
    """复现 Li 等人五层时间卷积、展平和单值 RUL 回归头。"""

    def __init__(self):
        super().__init__()
        self.temporal = nn.ModuleList([
            nn.Conv2d(1 if index == 0 else 10, 10, (10, 1))
            for index in range(4)
        ])  # 前四层沿时间轴卷积，传感器轴核宽始终为一。
        self.final_conv = nn.Conv2d(10, 1, (3, 1), padding=(1, 0))
        self.dropout = nn.Dropout(.5)
        self.hidden = nn.Linear(WINDOW_LENGTH * len(CNN_SENSOR_COLUMNS), 100)
        self.output = nn.Linear(100, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """输入 [批, 30, 14]，输出每个窗口末端的一个标准化 RUL。"""
        values = windows.unsqueeze(1)
        for layer in self.temporal:
            values = torch.tanh(layer(functional.pad(values, (0, 0, 4, 5))))
        values = torch.tanh(self.final_conv(values))
        values = self.dropout(values.flatten(1))
        return self.output(torch.tanh(self.hidden(values))).squeeze(-1)


class TransferBLSTM(nn.Module):
    """复现两层 64 单元双向 LSTM、展平和 128 单元回归头。"""

    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(30, 64, batch_first=True, bidirectional=True)
        self.second = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.between_dropout = nn.Dropout(.2)
        self.flat_dropout = nn.Dropout(.5)
        self.hidden = nn.Linear(WINDOW_LENGTH * 128, 128)
        self.output = nn.Linear(128, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """输入 [批, 30, 30]，双向计算仅覆盖当前及此前窗口。"""
        values, _ = self.first(windows)
        values, _ = self.second(self.between_dropout(values))
        values = self.flat_dropout(values.flatten(1))
        return self.output(torch.relu(self.hidden(values))).squeeze(-1)


def new_network(architecture: str, seed: int = 42) -> nn.Module:
    """按论文规格随机建网；CNN 用 Xavier，LSTM 循环矩阵用正交初始化。"""
    torch.manual_seed(seed)
    network = DeepTimeCNN() if architecture == "cnn" else (
        TransferBLSTM() if architecture == "blstm" else None)
    if network is None:
        raise ValueError("C 论文对照仅支持 cnn 或 blstm")
    for module in network.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            nn.init.xavier_normal_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LSTM):
            for name, parameter in module.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_normal_(parameter)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(parameter)
                else:
                    nn.init.zeros_(parameter)
                    if "bias_ih" in name:
                        parameter.data[64:128].fill_(1)
    return network.cpu()


def _raw_features(rows: list[dict], architecture: str) -> np.ndarray:
    """只读取公开 inputs；CNN 取原文 14 个传感器，BLSTM 取三设置和 21 传感器。"""
    if architecture == "cnn":
        return np.asarray([[row["inputs"]["sensors"][index]
                            for index in CNN_SENSOR_COLUMNS] for row in rows], dtype=np.float32)
    return np.asarray([row["inputs"]["settings"] + row["inputs"]["sensors"]
                       for row in rows], dtype=np.float32)


def fit_preprocessing(rows: list[dict], architecture: str) -> dict:
    """仅用合法训练行拟合缩放与 BLSTM 的六个工况中心。"""
    values = _raw_features(rows, architecture).astype(np.float64)
    if architecture == "cnn":
        return {"kind": "minmax", "minimum": values.min(axis=0).tolist(),
                "maximum": values.max(axis=0).tolist()}
    mean = values.mean(axis=0)
    scale = values.std(axis=0)
    scale[scale < 1e-12] = 1
    settings = (values[:, :3] - mean[:3]) / scale[:3]
    centers = [settings[0]]  # 最远点起始，固定输入顺序下可复现。
    for _ in range(5):
        distance = np.min(np.sum((settings[:, None] - np.asarray(centers)[None]) ** 2,
                                 axis=2), axis=1)
        centers.append(settings[int(np.argmax(distance))])
    centers = np.asarray(centers)
    for _ in range(30):
        labels = np.argmin(np.sum((settings[:, None] - centers[None]) ** 2, axis=2), axis=1)
        revised = np.asarray([settings[labels == index].mean(axis=0)
                              if np.any(labels == index) else centers[index]
                              for index in range(6)])
        if np.allclose(revised, centers, atol=1e-8):
            break
        centers = revised
    return {"kind": "zscore-six-conditions", "mean": mean.tolist(),
            "scale": scale.tolist(), "centers": centers.tolist()}


def transform_features(rows: list[dict], architecture: str, preprocessing: dict) -> np.ndarray:
    """使用训练池冻结的统计量变换新行；不读取标签。"""
    values = _raw_features(rows, architecture).astype(np.float64)
    if architecture == "cnn":
        minimum = np.asarray(preprocessing["minimum"])
        maximum = np.asarray(preprocessing["maximum"])
        span = np.where(maximum - minimum < 1e-12, 1, maximum - minimum)
        return (2 * (values - minimum) / span - 1).astype(np.float32)
    mean = np.asarray(preprocessing["mean"])
    scale = np.asarray(preprocessing["scale"])
    standard = (values - mean) / scale
    centers = np.asarray(preprocessing["centers"])
    regime = np.argmin(np.sum((standard[:, None, :3] - centers[None]) ** 2, axis=2), axis=1)
    return np.concatenate((standard, np.eye(6)[regime]), axis=1).astype(np.float32)


def causal_windows(rows: list[dict], features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """按真实发动机与连续循环构造过去 30 点窗口，缺口处重新开始。"""
    if len(rows) != len(features):
        raise ValueError("行数与特征数不一致")
    windows = np.empty((len(rows), WINDOW_LENGTH, features.shape[1]), dtype=np.float32)
    complete = np.zeros(len(rows), dtype=bool)  # 真正有连续 30 点历史的训练目标。
    by_engine = defaultdict(list)
    for index, row in enumerate(rows):
        identity = row["id"]
        if "_c" not in identity:
            raise ValueError("编号假设实验需要公开的发动机及循环 ID")
        device, cycle = identity.rsplit("_c", 1)
        by_engine[device].append((int(cycle), index))
    for positions in by_engine.values():
        history = []  # 同机且循环号连续的已见特征，不跨设备借用。
        previous_cycle = None
        for cycle, index in sorted(positions):
            if previous_cycle is not None and cycle != previous_cycle + 1:
                history.clear()
            history.append(features[index])
            history = history[-WINDOW_LENGTH:]
            windows[index] = np.asarray([history[0]] * (WINDOW_LENGTH - len(history)) + history)
            complete[index] = len(history) == WINDOW_LENGTH
            previous_cycle = cycle
    return windows, complete


def save_checkpoint(path: Path, network: nn.Module, metadata: dict) -> None:
    """把权重和预处理状态写为无 pickle 的 NPZ，供本地逐行预测复现。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": np.asarray(json.dumps(metadata, ensure_ascii=False, sort_keys=True))}
    payload.update({"weight:" + name: value.detach().cpu().numpy()
                    for name, value in network.state_dict().items()})
    np.savez_compressed(path, **payload)


def load_checkpoint(path: Path) -> tuple[nn.Module, dict]:
    """只加载已知的两种网络和匹配形状的张量；不执行检查点中的代码。"""
    with np.load(path, allow_pickle=False) as source:
        metadata = json.loads(str(source["metadata"]))
        network = new_network(metadata["architecture"], metadata["seed"])
        expected = network.state_dict()
        if set(source.files) != {"metadata"} | {"weight:" + name for name in expected}:
            raise ValueError("论文网络检查点的张量列表不匹配")
        weights = {}
        for name, tensor in expected.items():
            values = source["weight:" + name]
            if values.shape != tuple(tensor.shape) or not np.all(np.isfinite(values)):
                raise ValueError(f"论文网络检查点张量非法：{name}")
            weights[name] = torch.from_numpy(values.copy())
        network.load_state_dict(weights)
    return network.cpu(), metadata


def predict_rows(network: nn.Module, metadata: dict, rows: list[dict]) -> list[dict]:
    """按发动机编号建立因果窗口，逐行输出当前循环 RUL。"""
    if not rows:
        return []
    features = transform_features(rows, metadata["architecture"], metadata["preprocessing"])
    windows, _ = causal_windows(rows, features)
    network.eval()
    outputs = []
    with torch.no_grad():
        for batch in np.array_split(windows, max(1, math.ceil(len(windows) / 512))):
            predicted = network(torch.from_numpy(batch)).numpy()
            values = predicted * metadata["target_scale"] + metadata["target_mean"]
            outputs.extend({"outputs": {"value": float(max(0, value))}} for value in values)
    return outputs
