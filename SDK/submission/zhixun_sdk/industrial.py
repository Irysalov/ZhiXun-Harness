"""定位镜像内的工业模型脚本，核对 SDK 父检查点并提供预测。"""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np

from .c_prediction_smoothing import CausalPredictionSmoother, enabled as c_smoothing_enabled
from .c_ukf import CUKFPredictor


PACKAGE_NAMES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
MODEL_ROOT = Path(__file__).resolve().parents[1] / "industrial_models"
_ONLINE_PREDICTION = None  # 预测进程当前产物的模型与匿名历史；只驻留内存。


def package_root(task_id: str) -> Path:
    """按 A/B/C 定位 /app 内的训练脚本副本，不寻找模型权重或数据。"""
    if task_id not in PACKAGE_NAMES:
        raise ValueError("未知工业任务")
    root = MODEL_ROOT / PACKAGE_NAMES[task_id]
    if not (root / "baselines" / "configs" / f"{task_id}.json").is_file():
        raise FileNotFoundError(f"工业模型配置不存在：{root}")
    return root


def _load_source(name: str, path: Path):
    """独立导入三套原代码，避免同名 baselines 包互相覆盖。"""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法读取原模型源码：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@lru_cache(maxsize=6)
def original_modules(task_id: str):
    """返回原包 Model 类及原包特征展开函数，不重写工业模型计算。"""
    root = package_root(task_id) / "baselines"
    model = _load_source(f"zhixun_original_{task_id}_model", root / "model.py")
    data = _load_source(f"zhixun_original_{task_id}_data", root / "data.py")
    return model, data


@lru_cache(maxsize=1)
def bearing_history_module():
    """单独装载 B 的可选因果历史模块，不改变 A/C 的工业模型入口。"""
    path = package_root("B") / "baselines" / "history.py"
    return _load_source("zhixun_original_B_history", path)


def profile(task_id: str, task_contract: dict) -> dict:
    """核对 SDK 任务合同与原包配置，禁止把 B/C 都当作同一个回归模型。"""
    config = json.loads((package_root(task_id) / "baselines" / "configs" /
                         f"{task_id}.json").read_text(encoding="utf-8"))
    if (config.get("profile") != task_id or config.get("task") != task_contract.get("task") or
            task_contract.get("dataset_key", task_id) != task_id):
        raise ValueError("SDK 任务合同与工业模型配置不匹配")
    metric = task_contract.get("metric")
    if metric not in ("macro_f1", "rmse") or (metric == "macro_f1") != (task_id == "A"):
        raise ValueError("SDK 指标与工业任务不匹配")
    if task_id == "B" and config.get("target_unit") != "minutes":
        raise ValueError("B 必须使用分钟为单位的 RUL 配置")
    return config


def verify_parent_code(rnd, task_id: str) -> Path:
    """让 SDK 核对父产物声明的代码与检查点摘要；训练使用镜像内的改进脚本。"""
    package_root(task_id)  # 确认本任务的可执行工业脚本已打包。
    for relative in rnd.parent.descriptor.get("code_paths", []):
        rnd.parent.path(relative)  # 校验平台声明的父代码，不要求本轮修改后的源码字节相同。
    checkpoints = rnd.parent.descriptor["checkpoint_paths"]
    if "checkpoint.npz" not in checkpoints:
        raise ValueError("当前版本只支持官方 checkpoint.npz")
    for relative in checkpoints:
        rnd.parent.path(relative)  # 包括已采纳候选的 extension.npz，逐项核对平台 SHA。
    return rnd.parent.path("checkpoint.npz")


@lru_cache(maxsize=8)
def load_model(task_id: str, checkpoint: str):
    """只读加载检查点并检查 profile；缓存供 SDK 单样本预测循环复用。"""
    if task_id == "C":
        # 先读取检查点元数据；原 MLP 不必加载仅供树实验使用的 sklearn。
        with np.load(checkpoint, allow_pickle=False) as content:
            checkpoint_metadata = json.loads(str(content["metadata"]))
        if checkpoint_metadata.get("model_type") == "c-l-tree":
            from .c_tree import CTreeModel
            model = CTreeModel.load(Path(checkpoint))
        else:
            model_module, _ = original_modules(task_id)
            model = model_module.Model.load(checkpoint)
    else:
        model_module, _ = original_modules(task_id)
        model = model_module.Model.load(checkpoint)
    if model.meta.get("profile") != task_id:
        raise ValueError("预测检查点与数据集代号不符")
    return model


class FeatureCache:
    """本轮临时特征缓存；每行仍由原工业包的 flatten() 首次校验和展开。

    仅在同一轮已审核的样本中按 ID 复用数值，绝不写进跨轮状态或候选产物。
    未命中时重新调用原包，检查特征路径与父检查点一致。
    """

    def __init__(self, expected_paths: list[str]):
        """绑定父检查点的特征路径，建立空的样本 ID 到数值向量映射。"""
        self.expected_paths = expected_paths
        self._values_by_id: dict[str, list[float]] = {}

    def values(self, task_id: str, row: dict) -> list[float]:
        """返回原包展开的数值；相同 ID 在本轮再次使用时直接取缓存。"""
        sample_id = row.get("id")
        if sample_id is not None and sample_id in self._values_by_id:
            return self._values_by_id[sample_id]
        _, data_module = original_modules(task_id)
        paths, values = data_module.flatten(row["inputs"])
        if paths != self.expected_paths:
            raise ValueError("样本特征与父检查点 schema 不一致")
        if sample_id is not None:
            self._values_by_id[sample_id] = values
        return values

    def retain(self, sample_ids: set[str]) -> None:
        """角色分配后只保留监测、selection 和 gate 将使用的特征。"""
        self._values_by_id = {sample_id: values for sample_id, values in self._values_by_id.items()
                              if sample_id in sample_ids}


def predict_rows(task_id: str, checkpoint: Path, rows: list[dict],
                 feature_cache: FeatureCache | None = None) -> list[dict]:
    """按给定行顺序预测；B/C 时间候选与正式入口使用相同匿名续接规则。"""
    model = load_model(task_id, str(checkpoint))
    extension = checkpoint.parent / "extension.npz"  # C 候选随检查点交付的因果滤波参数。
    if task_id == "C" and extension.is_file():
        predictor = CUKFPredictor(extension, model)
        cache = feature_cache if feature_cache is not None else FeatureCache(model.meta["paths"])
        return [{"outputs": {"value": predictor.predict(np.asarray(
            cache.values(task_id, row), dtype=np.float64))}} for row in rows]
    if task_id == "C" and model.meta.get("model_type") == "c-l-tree":
        return [{"outputs": {"value": float(value)}} for value in model.predict_rows(rows)]
    cache = feature_cache if feature_cache is not None else FeatureCache(model.meta["paths"])
    features = [cache.values(task_id, row) for row in rows]
    if not features:
        return []
    values = np.asarray(features, dtype=np.float64)
    if task_id == "B" and model.meta.get("history_support", {}).get("mode") in (
            "long-history", "trajectory-similarity"):
        _, data_module = original_modules("B")
        predictor = bearing_history_module().HistoryPredictor(model, data_module.OnlineWindows)
        raw = np.asarray([predictor.predict(value) for value in values])
    elif task_id in ("B", "C") and model.meta.get("temporal_window_length"):
        _, data_module = original_modules(task_id)
        if task_id == "C":
            stream = data_module.model_input_stream(model)
            raw = np.asarray([
                model.predict(current[None, :], window[None, :, :])[0]
                for current, window in (data_module.prepare_model_input(model, stream.push(value))
                                        for value in values)])
        else:
            stream = data_module.OnlineWindows(model.meta["temporal_window_length"], model.scale,
                                               model.meta["continuity_threshold"])
            raw = np.asarray([model.predict(value[None, :], stream.push(value)[None, :, :])[0]
                              for value in values])
    else:
        raw = model.predict(values)
    if task_id == "C" and model.meta.get("format") == "contest.cpu-mlp.v1" and c_smoothing_enabled():
        smoother = CausalPredictionSmoother(model.scale)  # 本次批量测量独占历史，绝不跨数据集。
        raw = np.asarray([smoother.predict(value, prediction)
                          for value, prediction in zip(values, raw)])
    if task_id == "A":
        return [{"outputs": [{"label": label, "score": float(score)}
                             for label, score in zip(model.meta["classes"], result)]}
                for result in raw]
    return [{"outputs": {"value": float(value)}} for value in raw]


def predict_one(sample, model_dir: Path):
    """SDK 每读一行就调用一次；检查点只能来自本次挂载的 /model 产物。"""
    global _ONLINE_PREDICTION
    root = Path(model_dir).resolve()
    artifact = Path(os.environ.get("CONTEST_ARTIFACT_PATH", root / "checkpoint.npz")).resolve()
    if not artifact.is_relative_to(root) or not artifact.is_file():
        raise ValueError("预测检查点不在平台挂载的模型产物中")
    task_id = sample.dataset_key or os.environ.get("CONTEST_DATASET_KEY")
    if task_id not in PACKAGE_NAMES:
        raise ValueError("预测上下文没有 A/B/C 数据集身份")
    if task_id == "C":
        model = load_model(task_id, str(artifact))
        extension = artifact.parent / "extension.npz"  # 只读取平台挂载的当前候选扩展。
        if extension.is_file():
            identity = (str(artifact), sample.artifact_id)
            if _ONLINE_PREDICTION is None or _ONLINE_PREDICTION[0] != identity:
                _ONLINE_PREDICTION = (identity, CUKFPredictor(extension, model))
            _, data_module = original_modules("C")
            paths, values = data_module.flatten(sample.inputs)
            if paths != model.meta["paths"]:
                raise ValueError("C UKF 预测行与父模型特征 schema 不一致")
            return {"value": _ONLINE_PREDICTION[1].predict(np.asarray(values, dtype=np.float64))}
        if model.meta.get("model_type") == "c-l-tree":
            return {"value": float(model.predict_rows([{"inputs": sample.inputs}])[0])}
        if model.meta.get("format") == "contest.cpu-mlp.v1" and c_smoothing_enabled():
            identity = (str(artifact), sample.artifact_id)  # 产物切换时清除旧预测进程的历史。
            if _ONLINE_PREDICTION is None or _ONLINE_PREDICTION[0] != identity:
                _ONLINE_PREDICTION = (identity, CausalPredictionSmoother(model.scale))
            _, data_module = original_modules("C")
            paths, values = data_module.flatten(sample.inputs)
            if paths != model.meta["paths"]:
                raise ValueError("C 预测行与父模型特征 schema 不一致")
            features = np.asarray(values, dtype=np.float64)  # 当前行按父模型路径展开的特征。
            raw = float(model.predict(features[None, :])[0])
            return {"value": _ONLINE_PREDICTION[1].predict(features, raw)}
    if task_id in ("B", "C"):
        model = load_model(task_id, str(artifact))
        if model.meta.get("temporal_window_length") or (task_id == "B" and model.meta.get("history_support")):
            identity = (str(artifact), sample.artifact_id)
            if _ONLINE_PREDICTION is None or _ONLINE_PREDICTION[0] != identity:
                _, data_module = original_modules(task_id)
                if task_id == "B" and model.meta.get("history_support", {}).get("mode") in (
                        "long-history", "trajectory-similarity"):
                    stream = bearing_history_module().HistoryPredictor(model, data_module.OnlineWindows)
                elif task_id == "C":
                    stream = data_module.model_input_stream(model)
                else:
                    stream = data_module.OnlineWindows(model.meta["temporal_window_length"],
                                                       model.scale, model.meta["continuity_threshold"])
                _ONLINE_PREDICTION = (identity, stream)
            _, data_module = original_modules(task_id)
            paths, values = data_module.flatten(sample.inputs)
            if paths != model.meta["paths"]:
                raise ValueError(f"预测行与 {task_id} 父模型特征 schema 不一致")
            current = np.asarray(values, dtype=np.float64)
            stream = _ONLINE_PREDICTION[1]
            if task_id == "B" and model.meta.get("history_support", {}).get("mode") in (
                    "long-history", "trajectory-similarity"):
                return {"value": stream.predict(current)}
            window = stream.push(current)
            if task_id == "C":
                current, window = data_module.prepare_model_input(model, window)
            return {"value": float(model.predict(current[None, :], window[None, :, :])[0])}
    result = predict_rows(task_id, artifact, [{"inputs": sample.inputs}])[0]
    return result["outputs"]


def reset_online_prediction_state():
    """模拟平台开始一次独立测量时清空上一进程的匿名历史。"""
    global _ONLINE_PREDICTION
    _ONLINE_PREDICTION = None
