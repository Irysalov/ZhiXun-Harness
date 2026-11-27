"""C 任务的 30 循环 LSTM 实验：合法训练池建窗、NPZ 检查点和逐行预测。"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn


FORMAT = "zhixun.c-lstm.v1"
WINDOW_LENGTH = 30


class TimeLSTM(nn.Module):
    """两层双向 LSTM 读取当前及过去 30 个循环，输出当前行的标准化 RUL。"""

    def __init__(self):
        super().__init__()
        self.first = nn.LSTM(30, 64, batch_first=True, bidirectional=True)
        self.second = nn.LSTM(128, 64, batch_first=True, bidirectional=True)
        self.between_dropout = nn.Dropout(.2)
        self.flat_dropout = nn.Dropout(.5)
        self.hidden = nn.Linear(WINDOW_LENGTH * 128, 128)
        self.output = nn.Linear(128, 1)

    def forward(self, windows: torch.Tensor) -> torch.Tensor:
        """输入形状为 [批次, 30, 30]；窗口内没有未来循环。"""
        values, _ = self.first(windows)
        values, _ = self.second(self.between_dropout(values))
        values = self.flat_dropout(values.flatten(1))
        return self.output(torch.relu(self.hidden(values))).squeeze(-1)


def _new_network(seed: int) -> TimeLSTM:
    """按论文对照的初始化方式建立网络；不伪称复用了 MLP 权重。"""
    torch.manual_seed(seed)
    network = TimeLSTM()
    for layer in network.modules():
        if isinstance(layer, nn.Linear):
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.LSTM):
            for name, parameter in layer.named_parameters():
                if "weight_ih" in name:
                    nn.init.xavier_normal_(parameter)
                elif "weight_hh" in name:
                    nn.init.orthogonal_(parameter)
                else:
                    nn.init.zeros_(parameter)
                    if "bias_ih" in name:
                        parameter.data[64:128].fill_(1)
    return network.cpu()


def _sha(path: Path) -> str:
    """给父检查点、数据和候选检查点生成 SDK 使用的摘要形式。"""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _feature_order(paths: list[str]) -> list[int]:
    """原包按键名展开为传感器后设置；LSTM 输入改为三设置后接 21 传感器。"""
    settings, sensors = [], []
    for index, path in enumerate(paths):
        first = json.loads(path)[0]
        if first == ["key", "settings"]:
            settings.append(index)
        elif first == ["key", "sensors"]:
            sensors.append(index)
        else:
            raise ValueError("C LSTM 仅接受设置与传感器输入")
    if len(settings) != 3 or len(sensors) != 21:
        raise ValueError("C LSTM 需要三项工况设置和 21 项传感器")
    return settings + sensors


def _fit_preprocessing(features: np.ndarray, order: list[int]) -> dict:
    """只从获准训练行拟合标准化和六个工况中心。"""
    ordered = features[:, order]
    mean = ordered.mean(axis=0)
    scale = ordered.std(axis=0)
    scale[scale < 1e-12] = 1
    settings = (ordered[:, :3] - mean[:3]) / scale[:3]
    centers = [settings[0]]
    for _ in range(5):
        distance = np.min(np.sum((settings[:, None] - np.asarray(centers)[None]) ** 2,
                                 axis=2), axis=1)
        centers.append(settings[int(np.argmax(distance))])
    centers = np.asarray(centers)
    for _ in range(30):
        groups = np.argmin(np.sum((settings[:, None] - centers[None]) ** 2, axis=2), axis=1)
        updated = np.asarray([settings[groups == index].mean(axis=0)
                              if np.any(groups == index) else centers[index]
                              for index in range(6)])
        if np.allclose(updated, centers, atol=1e-8):
            break
        centers = updated
    return {"order": order, "mean": mean.tolist(), "scale": scale.tolist(),
            "centers": centers.tolist()}


def _transform(raw_windows: np.ndarray, preprocessing: dict) -> np.ndarray:
    """冻结训练池统计量，对每个时间点添加其自身工况的 one-hot 编码。"""
    ordered = raw_windows[..., preprocessing["order"]]
    standard = (ordered - np.asarray(preprocessing["mean"])) / np.asarray(preprocessing["scale"])
    centers = np.asarray(preprocessing["centers"])
    groups = np.argmin(np.sum((standard[..., None, :3] - centers) ** 2, axis=-1), axis=-1)
    return np.concatenate((standard, np.eye(6)[groups]), axis=-1).astype(np.float32)


class LSTMModel:
    """封装 LSTM 权重、训练统计量及 SDK 需要的模型元信息。"""

    def __init__(self, network: TimeLSTM, meta: dict, raw_scale: np.ndarray,
                 optimizer_state: dict | None = None):
        self.network = network
        self.meta = meta
        self.mean = np.asarray(meta["raw_mean"], dtype=np.float64)  # 监测器使用的原始 24 维训练均值。
        self.scale = raw_scale
        self.optimizer_state = optimizer_state

    @classmethod
    def load(cls, path: Path) -> "LSTMModel":
        """仅加载已知权重名与形状的 NPZ，不运行检查点中的对象代码。"""
        with np.load(path, allow_pickle=False) as source:
            meta = json.loads(str(source["lstm_metadata"]))
            if (meta.get("format") != FORMAT or meta.get("profile") != "C" or
                    meta.get("temporal_window_length") != WINDOW_LENGTH):
                raise ValueError("C LSTM 检查点元信息不匹配")
            network = _new_network(meta["seed"])
            expected = network.state_dict()
            if not {"weight:" + name for name in expected} <= set(source.files):
                raise ValueError("C LSTM 检查点缺少网络权重")
            weights = {}
            for name, tensor in expected.items():
                values = source["weight:" + name]
                if values.shape != tuple(tensor.shape) or not np.all(np.isfinite(values)):
                    raise ValueError(f"C LSTM 权重形状或数值无效：{name}")
                weights[name] = torch.from_numpy(values.copy())
            network.load_state_dict(weights)
            state = None
            if "optimizer_groups" in meta:
                state = {"param_groups": meta["optimizer_groups"], "state": {}}
                for name in source.files:
                    if name.startswith("optimizer:"):
                        _, index, field = name.split(":", 2)
                        state["state"].setdefault(int(index), {})[field] = torch.from_numpy(source[name].copy())
            scale = np.asarray(meta["raw_scale"], dtype=np.float64)
            mean = np.asarray(meta["raw_mean"], dtype=np.float64)
            if (len(scale) != len(meta["paths"]) or mean.shape != scale.shape or
                    np.any(scale <= 0) or not np.all(np.isfinite(mean))):
                raise ValueError("C LSTM 原始特征统计量无效")
        return cls(network, meta, scale, state)

    def save(self, path: Path, optimizer: torch.optim.Optimizer) -> None:
        """同时保存权重和 Adam 状态，供下一轮从已上线检查点继续训练。"""
        state = optimizer.state_dict()
        self.meta["optimizer_groups"] = state["param_groups"]
        payload = {"lstm_metadata": np.asarray(json.dumps(self.meta, ensure_ascii=False, sort_keys=True))}
        payload.update({"weight:" + name: value.detach().cpu().numpy()
                        for name, value in self.network.state_dict().items()})
        payload.update({f"optimizer:{index}:{field}": value.detach().cpu().numpy()
                        for index, values in state["state"].items() for field, value in values.items()})
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, **payload)

    def predict(self, current: np.ndarray, windows: np.ndarray) -> np.ndarray:
        """兼容工业模型预测接口；窗口已包含当前行，只用窗口返回非负 RUL。"""
        if windows.ndim != 3 or windows.shape[1:] != (WINDOW_LENGTH, len(self.meta["paths"])):
            raise ValueError("C LSTM 预测窗口形状不匹配")
        transformed = _transform(windows, self.meta["preprocessing"])
        self.network.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(transformed), 256):
                batch = torch.from_numpy(transformed[start:start + 256])
                predictions.append(self.network(batch).cpu().numpy())
        raw = np.concatenate(predictions) * self.meta["target_scale"] + self.meta["target_mean"]
        if not np.all(np.isfinite(raw)):
            raise ValueError("C LSTM 预测产生非有限数值")
        return np.maximum(raw, 0)


def train_candidate(parent_path: Path, train_path: Path, gate_path: Path,
                    output: Path, plan: dict, stage_id: str) -> dict:
    """从 SDK 父检查点建立或续训 LSTM；gate 不参与拟合或选择 epoch。"""
    from .industrial import load_model, original_modules, package_root, predict_rows
    from .monitoring import metrics

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    _, data_module = original_modules("C")
    parent = load_model("C", str(parent_path))
    training = data_module.read_dataset(train_path, "regression", expected_paths=parent.meta["paths"])
    gate = data_module.read_dataset(gate_path, "regression", expected_paths=parent.meta["paths"])
    gate_rows = [json.loads(line) for line in gate_path.read_text(encoding="utf-8").splitlines() if line]
    if parent.meta["format"] == FORMAT:
        model = LSTMModel.load(parent_path)
        first_architecture = False
    elif parent.meta["format"] == "contest.cpu-mlp.v1":
        first_architecture = True
        order = _feature_order(training["paths"])
        raw_scale = training["x"].std(axis=0)
        raw_scale[raw_scale < 1e-12] = 1
        threshold, calibration = data_module.continuity_threshold(
            training["ids"], training["x"], raw_scale)
        meta = {"format": FORMAT, "profile": "C", "task": "regression",
                "paths": training["paths"], "seed": 42,
                "epochs": parent.meta["epochs"], "steps": parent.meta["steps"],
                "temporal_window_length": WINDOW_LENGTH,
                "continuity_threshold": threshold, "continuity_calibration": calibration,
                "raw_mean": training["x"].mean(axis=0).tolist(),
                "raw_scale": raw_scale.tolist(),
                "preprocessing": _fit_preprocessing(training["x"], order),
                "target_mean": float(training["y"].mean()),
                "target_scale": float(max(training["y"].std(), 1))}
        model = LSTMModel(_new_network(42), meta, raw_scale)
    else:
        raise ValueError("C LSTM 只能接续官方 MLP 或已上线的 LSTM 检查点")
    initial_steps, initial_epochs = parent.meta["steps"], parent.meta["epochs"]
    raw_windows = data_module.detected_engine_windows(
        training["ids"], training["x"], WINDOW_LENGTH, model.scale,
        model.meta["continuity_threshold"])
    inputs = torch.from_numpy(_transform(raw_windows, model.meta["preprocessing"]))
    labels = torch.from_numpy(((training["y"] - model.meta["target_mean"]) /
                               model.meta["target_scale"]).astype(np.float32))
    optimizer_type = torch.optim.AdamW if plan["optimizer"] == "AdamW" else torch.optim.Adam
    optimizer = optimizer_type(model.network.parameters(), lr=plan["learning_rate"],
                               weight_decay=plan["weight_decay"] if plan["optimizer"] == "AdamW" else 0)
    optimizer_reused = bool(model.optimizer_state and
                            model.meta.get("optimizer_name") == plan["optimizer"])
    if optimizer_reused:
        optimizer.load_state_dict(model.optimizer_state)
        for group in optimizer.param_groups:
            group["lr"] = plan["learning_rate"]
            group["weight_decay"] = plan["weight_decay"] if plan["optimizer"] == "AdamW" else 0
    losses = []
    began = time.perf_counter()
    model.network.train()
    for epoch in range(plan["epochs"]):
        order = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(42 + initial_epochs + epoch))
        total = 0.0
        for batch_indices in order.split(plan["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = model.network(inputs[batch_indices])
            loss = torch.nn.functional.mse_loss(prediction, labels[batch_indices])
            if plan["regularization"] == "l2":
                loss = loss + plan["regularization_strength"] * sum(
                    parameter.square().mean() for parameter in model.network.parameters())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.network.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(batch_indices)
            model.meta["steps"] += 1
        losses.append(total / len(inputs))
    training_seconds = time.perf_counter() - began
    model.meta.update(epochs=initial_epochs + plan["epochs"],
                      optimizer_name=plan["optimizer"], learning_rate=plan["learning_rate"],
                      batch_size=plan["batch_size"])
    checkpoint = output / "checkpoint.npz"
    model.save(checkpoint, optimizer)
    parent_rows = predict_rows("C", parent_path, gate_rows)
    candidate_rows = predict_rows("C", checkpoint, gate_rows)
    before = metrics(gate_rows, parent_rows, "C", [])
    after = metrics(gate_rows, candidate_rows, "C", [])
    config = package_root("C") / "baselines" / "configs" / "C.json"
    report = {"profile": "C", "stage_id": stage_id,
              "parent_checkpoint_sha256": _sha(parent_path),
              "checkpoint_sha256": _sha(checkpoint),
              "train_sha256": _sha(train_path), "validation_sha256": _sha(gate_path),
              "profile_sha256": _sha(config),
              "source_sha256": {"c_lstm.py": _sha(Path(__file__))},
              "initial_steps": initial_steps, "final_steps": model.meta["steps"],
              "initial_epochs": initial_epochs, "final_epochs": model.meta["epochs"],
              "learning_rate": plan["learning_rate"], "batch_size": plan["batch_size"],
              "training_seconds": training_seconds,
              "validation_before": before, "validation_after": after,
              "configuration": {"architecture": "two-layer-bidirectional-lstm",
                                "window_length": WINDOW_LENGTH, "optimizer": plan["optimizer"],
                                "weight_decay": plan["weight_decay"],
                                "regularization": plan["regularization"],
                                "regularization_strength": plan["regularization_strength"],
                                "normalization_blend": plan["normalization_blend"],
                                "parent_weights_reused": not first_architecture,
                                "optimizer_state_reused": optimizer_reused,
                                "preprocessing_source": "first_legal_training_pool"},
              "temporal_window": {"length": WINDOW_LENGTH,
                                  "continuity_threshold": model.meta["continuity_threshold"]}}
    (output / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2),
                                          encoding="utf-8")
    with (output / "history.jsonl").open("w", encoding="utf-8") as stream:
        for epoch, loss in enumerate(losses, initial_epochs + 1):
            stream.write(json.dumps({"stage_id": stage_id, "epoch": epoch, "train_loss": loss}) + "\n")
    return report


def main() -> None:
    """供 Target 以独立进程和时间限制调用 LSTM 训练。"""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("parent", "train", "gate", "output", "plan", "stage_id"):
        parser.add_argument("--" + name.replace("_", "-"), required=True)
    args = parser.parse_args()
    train_candidate(Path(args.parent), Path(args.train), Path(args.gate), Path(args.output),
                    json.loads(args.plan), args.stage_id)


if __name__ == "__main__":
    main()
