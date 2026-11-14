"""只读核验赛事基线，并暂存镜像执行所需的原文件。"""

import json
from pathlib import Path
import shutil

from zhixun_harness.common import digest_file, write_once
from zhixun_harness.tasks.specs import PACKAGE_FILES, load_spec, preflight


FORMAT = "zhixun.baseline-bundle.v1"


def stage_baselines(baseline_root, config_root, output_root):
    """逐任务核验并复制代码、初始模型及公开基线 train/validation。

    镜像不包含完整公开 A 原档案或隐藏 B 数据。源包始终只读；已暂存文件
    若 SHA 不同则拒绝覆盖，避免无意混用不同官方版本。
    """
    output_root = Path(output_root).resolve()
    files = {}
    for task_id in "ABC":
        spec = load_spec(task_id, baseline_root, config_root)
        checked = preflight(spec)
        package = spec["package_root"]
        names = (*PACKAGE_FILES, "baselines/__init__.py", "baselines/requirements.txt",
                 f"baselines/configs/{task_id}.json")
        package_files = {}
        for name in names:
            source = package / name
            target = output_root / spec["package"] / name
            if not source.is_file() or source.is_symlink():
                raise ValueError(f"baseline source is unavailable or linked: {source}")
            sha = digest_file(source)
            if name in checked["source_sha256"] and sha != checked["source_sha256"][name]:
                raise ValueError(f"baseline source changed during staging: {source}")
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if target.is_symlink() or digest_file(target) != sha:
                    raise ValueError(f"staged baseline differs; use a new bundle directory: {target}")
            else:
                shutil.copy2(source, target)
                if digest_file(target) != sha:
                    raise ValueError(f"staged baseline copy failed verification: {target}")
            package_files[name] = sha
        files[task_id] = {"package": spec["package"], "files": package_files}
    manifest = {"format": FORMAT, "scope": "official_baseline_runtime_only",
                "packages": files}
    write_once(output_root / "bundle-manifest.json", (json.dumps(manifest, ensure_ascii=False,
                                                            sort_keys=True, indent=2) + "\n").encode("utf-8"))
    return manifest
