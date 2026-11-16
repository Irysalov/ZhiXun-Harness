"""读取 A/B/C 任务契约，并对原始模型包做只读预检。"""

from pathlib import Path
import platform
import sys

import numpy as np
import scipy

from zhixun_harness.common import digest_file, read_json


PACKAGE_FILES = ("checkpoint.npz", "baseline-info.json", "public/train.jsonl", "public/validation.jsonl",
                 "baselines/model.py", "baselines/data.py", "baselines/train.py", "baselines/predict.py")


def load_spec(task_id, baseline_root, config_root):
    """读取指定任务的 JSON 契约，并定位仓库外的原始工业模型包。

    只接受 A/B/C；返回的 ``spec`` 会增加 ``package_root`` 路径，
    供预测、训练和数据审计模块使用。
    """
    if task_id not in ("A", "B", "C"):
        raise ValueError("task must be A, B or C")
    spec = read_json(Path(config_root) / "tasks" / f"{task_id}.json")
    if spec["task_id"] != task_id:
        raise ValueError("task config identity mismatch")
    package = Path(baseline_root).resolve() / spec["package"]
    if not package.is_dir() or package.is_symlink():
        raise ValueError(f"baseline package is unavailable: {package}")
    spec["package_root"] = package
    return spec


def package_snapshot(spec):
    """逐文件计算原始包中检查点、公开数据、配置及模型代码的 SHA。

    文件缺失或为符号链接时拒绝运行；返回文件相对路径到 SHA 的映射。
    """
    root = spec["package_root"]
    names = (*PACKAGE_FILES, f"baselines/configs/{spec['task_id']}.json")
    result = {}
    for name in names:
        path = root / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"baseline file is unavailable or linked: {path}")
        result[name] = digest_file(path)
    return result


def preflight(spec, strict_linux=False):
    """核对运行环境、初始检查点和原包的任务配置。

    ``strict_linux=True`` 时要求 Linux/AMD64。返回 Python/NumPy 信息、
    原包逐文件摘要、原始 profile 和 baseline-info，供计划与血缘核验使用。
    B 额外要求当前任务配置的 RUL 单位为分钟，避免误用旧分类配置。
    """
    if np.__version__ != "1.26.4":
        raise ValueError(f"numpy 1.26.4 required, found {np.__version__}")
    if scipy.__version__ != "1.15.3":
        raise ValueError(f"scipy 1.15.3 required, found {scipy.__version__}")
    if strict_linux and (sys.platform != "linux" or platform.machine().lower() not in ("x86_64", "amd64")):
        raise ValueError("acceptance requires Linux/AMD64")
    root = spec["package_root"]
    snapshot = package_snapshot(spec)
    if snapshot["checkpoint.npz"] != spec["checkpoint_sha256"]:
        raise ValueError("initial checkpoint differs from task config")
    info = read_json(root / "baseline-info.json")
    profile = read_json(root / "baselines" / "configs" / f"{spec['task_id']}.json")
    if info["checkpoint_sha256"] != snapshot["checkpoint.npz"] or info["dataset_key"] != spec["task_id"]:
        raise ValueError("baseline-info/checkpoint mismatch")
    if profile["profile"] != spec["task_id"] or profile["task"] != spec["task"] or profile.get("classes", []) != spec["classes"]:
        raise ValueError("wrong task profile")
    if spec["task_id"] == "B" and (profile.get("target_unit") != "minutes" or info.get("target_unit") != "minutes"):
        raise ValueError("B must use the current minutes RUL profile")
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "platform": sys.platform,
            "machine": platform.machine(), "package": spec["package"], "source_sha256": snapshot,
            "profile": profile, "baseline_info": info}
