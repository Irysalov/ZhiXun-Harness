"""只读装载原工业模型代码，并从 SDK 提供的父检查点真实续训。"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from functools import lru_cache

import numpy as np


PACKAGE_NAMES = {
    "A": "cpu-a-guide-20261110-v1",
    "B": "cpu-b-rul-20261110-v1",
    "C": "cpu-c-guide-20261110-v1",
}
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "industrial_baselines"
CODE_FILES = ("model.py", "data.py", "train.py", "predict.py")


def package_root(task_id: str) -> Path:
    """按 A/B/C 定位原包副本；镜像中可用环境变量指定只读安装位置。"""
    if task_id not in PACKAGE_NAMES:
        raise ValueError("未知工业任务")
    root = Path(os.environ.get("ZHIXUN_BASELINES_ROOT", DEFAULT_ROOT)) / PACKAGE_NAMES[task_id]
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


def predict_rows(task_id: str, checkpoint: Path, rows: list[dict]) -> list[dict]:
    """批量预测当前已可见行；只把 inputs 送入原模型，不传标签。"""
    model = load_model(task_id, str(checkpoint))
    _, data = original_modules(task_id)
    features = []
    for row in rows:
        paths, values = data.flatten(row["inputs"])
        if paths != model.meta["paths"]:
            raise ValueError("样本特征与父检查点 schema 不一致")
        features.append(values)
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


def train_from_parent(task_id: str, parent: Path, train_path: Path, selection_path: Path,
                      work_dir: Path, plan: dict, round_index: int) -> tuple[Path, dict]:
    """调用未修改的 baselines.train；输出目录必须是本轮新目录。"""
    root = package_root(task_id)
    output = work_dir / "candidate"
    if output.exists():
        raise FileExistsError("候选目录已存在，不覆盖旧实验")
    env = os.environ.copy()
    env.update(PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1",
               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", task_id,
               "--train", str(train_path), "--validation", str(selection_path),
               "--resume", str(parent), "--output", str(output),
               "--stage-id", f"sdk-round-{round_index:02d}", "--epochs", str(plan["epochs"]),
               "--learning-rate", str(plan["learning_rate"]),
               "--batch-size", str(plan["batch_size"])]
    timeout = int(os.environ.get("ZHIXUN_TRAIN_TIMEOUT", "600"))
    result = subprocess.run(command, cwd=root, env=env, text=True, encoding="utf-8",
                            capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"原训练器失败：{result.stderr[-1500:]}")
    report = json.loads((output / "training.json").read_text(encoding="utf-8"))
    checkpoint = output / "checkpoint.npz"
    parent_sha = "sha256:" + hashlib.sha256(parent.read_bytes()).hexdigest()
    child_sha = "sha256:" + hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    source_sha = {name: "sha256:" + hashlib.sha256((root / "baselines" / name).read_bytes()).hexdigest()
                  for name in CODE_FILES}
    profile_sha = "sha256:" + hashlib.sha256((root / "baselines" / "configs" /
                                                f"{task_id}.json").read_bytes()).hexdigest()
    parent_steps = load_model(task_id, str(parent)).meta["steps"]
    parent_epochs = load_model(task_id, str(parent)).meta["epochs"]
    if (report.get("parent_checkpoint_sha256") != parent_sha or
            report.get("checkpoint_sha256") != child_sha or
            report.get("profile") != task_id or
            report.get("source_sha256") != source_sha or
            report.get("profile_sha256") != profile_sha or
            report.get("train_sha256") != "sha256:" + hashlib.sha256(train_path.read_bytes()).hexdigest() or
            report.get("validation_sha256") != "sha256:" + hashlib.sha256(selection_path.read_bytes()).hexdigest() or
            report.get("initial_steps") != parent_steps or
            report.get("initial_epochs") != parent_epochs or
            report.get("final_steps", 0) <= parent_steps or
            report.get("final_epochs") != parent_epochs + plan["epochs"] or
            report.get("learning_rate") != plan["learning_rate"] or
            report.get("batch_size") != plan["batch_size"] or
            not math.isfinite(report.get("training_seconds", float("nan")))):
        raise ValueError("候选训练报告未证明真实续训")
    if checkpoint.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("候选检查点超过 SDK 产物限制")
    return output, report
