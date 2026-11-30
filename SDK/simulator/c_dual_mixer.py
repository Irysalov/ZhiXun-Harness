"""Fu 等人 Dual-Mixer 的 CPU 探索实现；仅供模拟器，不属于提交镜像。

结构参考 https://github.com/fuen1590/PhmDeepLearningProjects 的 MLPMixer.py，
原项目采用 MIT 许可证。本文件只实现本次四组对照需要的网络与特征读取。
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from simulator.c_paper_networks import CNN_SENSOR_COLUMNS, WINDOW_LENGTH
from zhixun_sdk.industrial import original_modules


class ParentMLP(nn.Module):
    """用 PyTorch 表达官方 C 父 MLP，便于在相同网络上比较两种损失。"""

    def __init__(self, parent):
        """读取父检查点的四组真实权重；输入标准化和目标缩放仍由父模型提供。"""
        super().__init__()
        self.hidden = nn.Linear(len(parent.meta["paths"]), parent.meta["hidden"])
        self.output = nn.Linear(parent.meta["hidden"], 1)
        with torch.no_grad():
            self.hidden.weight.copy_(torch.from_numpy(parent.params["w1"].T.copy()))
            self.hidden.bias.copy_(torch.from_numpy(parent.params["b1"].copy()))
            self.output.weight.copy_(torch.from_numpy(parent.params["w2"].T.copy()))
            self.output.bias.copy_(torch.from_numpy(parent.params["b2"].copy()))

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """返回父模型 tanh 隐藏层，FSGRI 在这层约束退化关系。"""
        return torch.tanh(self.hidden(values))

    def regress(self, features: torch.Tensor) -> torch.Tensor:
        """把隐藏特征映射到标准化的剩余寿命。"""
        return self.output(features).squeeze(-1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """输入一行标准化特征，输出标准化 RUL。"""
        return self.regress(self.encode(values))


class DualMixerLayer(nn.Module):
    """分别沿时间轴和传感器特征轴做 MLP，并用门控交换两路信息。"""

    def __init__(self, window_length: int, feature_width: int):
        """固定每个轴的长度，构造两路残差 MLP、门控与 LayerNorm。"""
        super().__init__()
        self.time_mlp = nn.Sequential(nn.Linear(window_length, 2 * window_length),
                                      nn.GELU(), nn.Linear(2 * window_length, window_length))
        self.feature_mlp = nn.Sequential(nn.Linear(feature_width, 2 * feature_width),
                                         nn.GELU(), nn.Linear(2 * feature_width, feature_width))
        self.time_gate = nn.Linear(window_length, window_length)
        self.feature_gate = nn.Linear(feature_width, feature_width)
        self.time_norm = nn.LayerNorm(window_length)
        self.feature_norm = nn.LayerNorm(feature_width)
        self.time_fusion_norm = nn.LayerNorm(window_length)
        self.feature_fusion_norm = nn.LayerNorm(feature_width)

    def forward(self, time_path: torch.Tensor,
                feature_path: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """输入两份 [批, 时间, 宽度] 特征，输出交互后的两路同形特征。"""
        time_path = self.time_norm(time_path.transpose(1, 2) +
                                   self.time_mlp(time_path.transpose(1, 2)))
        feature_path = self.feature_norm(feature_path + self.feature_mlp(feature_path))
        crossed_feature = feature_path * torch.sigmoid(self.feature_gate(feature_path))
        time_path = self.time_fusion_norm(time_path + crossed_feature.transpose(1, 2))
        crossed_time = time_path * torch.sigmoid(self.time_gate(time_path))
        feature_path = self.feature_fusion_norm(feature_path + crossed_time.transpose(1, 2))
        return time_path.transpose(1, 2), feature_path


class DualMixer(nn.Module):
    """30 点、14 传感器、32 维、六层双路径 Mixer，输出窗口末端的 RUL。"""

    def __init__(self):
        """按论文主实验的窗口、隐藏宽度和层数建立轻量全 MLP 网络。"""
        super().__init__()
        self.embedding = nn.Linear(len(CNN_SENSOR_COLUMNS), 32)
        self.layers = nn.ModuleList(DualMixerLayer(WINDOW_LENGTH, 32) for _ in range(6))
        self.time_gate = nn.Linear(WINDOW_LENGTH, WINDOW_LENGTH)
        self.feature_gate = nn.Linear(32, 32)
        self.output = nn.Linear(WINDOW_LENGTH * 32, 1)

    def encode(self, windows: torch.Tensor) -> torch.Tensor:
        """同时提取时间与跨传感器关系，返回回归头前的 960 维特征。"""
        embedded = self.embedding(windows)
        time_path, feature_path = embedded, embedded
        for layer in self.layers:
            time_path, feature_path = layer(time_path, feature_path)
        time_path = time_path.transpose(1, 2)
        time_path = time_path * torch.sigmoid(self.time_gate(time_path))
        feature_path = feature_path * torch.sigmoid(self.feature_gate(feature_path))
        return (time_path.transpose(1, 2) + feature_path).flatten(1)

    def regress(self, features: torch.Tensor) -> torch.Tensor:
        """从融合特征输出标准化的剩余寿命。"""
        return self.output(features).squeeze(-1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """输入 [批, 30, 14]，逐窗口预测其最后一个时点。"""
        return self.regress(self.encode(windows))


class WarmStartedDualMixer(nn.Module):
    """完整继承父 MLP，并用零输出 Dual-Mixer 分支学习时间修正。"""

    def __init__(self, parent):
        """复制父检查点四组权重；新时间分支初始修正为零。"""
        super().__init__()
        self.parent = ParentMLP(parent)
        self.mixer = DualMixer()
        nn.init.zeros_(self.mixer.output.weight)
        nn.init.zeros_(self.mixer.output.bias)

    def encode(self, values: torch.Tensor) -> torch.Tensor:
        """读取当前行的父特征和过去 30 点传感器，拼成可训练表示。"""
        sensor_width = len(CNN_SENSOR_COLUMNS)  # 前 14 列属于论文时间分支。
        parent_vector = values[:, -1, sensor_width:]
        sensor_window = values[:, :, :sensor_width]
        return torch.cat((self.parent.encode(parent_vector),
                          self.mixer.encode(sensor_window)), dim=1)

    def regress(self, features: torch.Tensor) -> torch.Tensor:
        """输出父 MLP 预测与时间分支修正之和，保持同一目标缩放。"""
        parent_width = self.parent.hidden.out_features
        return (self.parent.regress(features[:, :parent_width]) +
                self.mixer.regress(features[:, parent_width:]))

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        """输入 [批, 30, 14+24]，输出标准化 RUL。"""
        return self.regress(self.encode(values))


def parent_features(rows: list[dict], parent) -> np.ndarray:
    """调用赛事基线的原始展开函数，沿用父检查点的特征顺序与标准化。"""
    _, source_data = original_modules("C")
    values = []  # 每行 24 项输入，顺序必须与父检查点的 paths 完全一致。
    for row in rows:
        paths, sample = source_data.flatten(row["inputs"])
        if paths != parent.meta["paths"]:
            raise ValueError("C 样本特征与父检查点不匹配")
        values.append(sample)
    return parent.normalized(np.asarray(values, dtype=np.float64)).astype(np.float32)


def raw_features(rows: list[dict]) -> np.ndarray:
    """取 21 个传感器和三项工况，仅用于标定匿名预测的特征跳变。"""
    return np.asarray([row["inputs"]["sensors"] + row["inputs"]["settings"]
                       for row in rows], dtype=np.float64)


def save_experimental_checkpoint(path: Path, network: nn.Module, details: dict) -> str:
    """把本地候选存为不含 pickle 的 NPZ，并返回内容摘要。"""
    import hashlib

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"metadata": np.asarray(json.dumps(details, ensure_ascii=False, sort_keys=True))}
    payload.update({"weight:" + name: value.detach().cpu().numpy()
                    for name, value in network.state_dict().items()})
    np.savez_compressed(path, **payload)
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
