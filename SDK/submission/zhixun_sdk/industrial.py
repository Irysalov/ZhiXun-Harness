"""定位镜像内的工业模型脚本，核对 SDK 父检查点并提供预测。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
from functools import lru_cache

import numpy as np


PACKAGE_NAMES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
MODEL_ROOT = Path(__file__).resolve().parents[1] / "industrial_models"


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
    """逐个读取 SDK 声明的父代码；若平台代码不同，不冒用镜像旧代码续训。"""
    root = package_root(task_id)
    for relative in rnd.parent.descriptor.get("code_paths", []):
        parent_file = rnd.parent.path(relative)
        local_file = root / relative
        if not local_file.is_file() or hashlib.sha256(parent_file.read_bytes()).digest() != hashlib.sha256(local_file.read_bytes()).digest():
            raise ValueError(f"平台父代码与本镜像的工业代码不同：{relative}")
    checkpoints = rnd.parent.descriptor["checkpoint_paths"]
    if "checkpoint.npz" not in checkpoints:
        raise ValueError("当前版本只支持官方 checkpoint.npz")
    return rnd.parent.path("checkpoint.npz")


@lru_cache(maxsize=8)
def load_model(task_id: str, checkpoint: str):
    """只读加载检查点并检查 profile；缓存供 SDK 单样本预测循环复用。"""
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
    """批量预测可见行；复用本轮特征，只把 inputs 送入原模型。"""
    model = load_model(task_id, str(checkpoint))
    cache = feature_cache if feature_cache is not None else FeatureCache(model.meta["paths"])
    features = [cache.values(task_id, row) for row in rows]
    if not features:
        return []
    raw = model.predict(np.asarray(features, dtype=np.float64))
    if task_id == "A":
        return [{"outputs": [{"label": label, "score": float(score)}
                             for label, score in zip(model.meta["classes"], result)]}
                for result in raw]
    return [{"outputs": {"value": float(value)}} for value in raw]


def predict_one(sample, model_dir: Path):
    """SDK 每读一行就调用一次；检查点只能来自本次挂载的 /model 产物。"""
    root = Path(model_dir).resolve()
    artifact = Path(os.environ.get("CONTEST_ARTIFACT_PATH", root / "checkpoint.npz")).resolve()
    if not artifact.is_relative_to(root) or not artifact.is_file():
        raise ValueError("预测检查点不在平台挂载的模型产物中")
    task_id = sample.dataset_key or os.environ.get("CONTEST_DATASET_KEY")
    if task_id not in PACKAGE_NAMES:
        raise ValueError("预测上下文没有 A/B/C 数据集身份")
    result = predict_rows(task_id, artifact, [{"inputs": sample.inputs}])[0]
    return result["outputs"]
