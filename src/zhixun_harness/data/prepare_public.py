"""将公开 A 原档案转换到仓库外，并逐行对照官方基线已有样本。"""

import json
import math
import os
from pathlib import Path
import tempfile

from zhixun_harness.common import digest_file, write_once
from zhixun_harness.data.audit import group_key, read_public
from zhixun_harness.data.prepare_cmapss import cmapss_rows
from zhixun_harness.data.prepare_gas import gas_rows
from zhixun_harness.data.public_sources import inspect_public_sources
from zhixun_harness.tasks.specs import load_spec, preflight


FORMAT = "zhixun.public-conversion.v1"


def _close_enough(left, right):
    """递归比较基线与转换行的特征；浮点容差只吸收解析/计算舍入。"""
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_close_enough(left[key], right[key]) for key in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left) == len(right) and all(_close_enough(a, b) for a, b in zip(left, right))
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isclose(left, right, rel_tol=1e-7, abs_tol=1e-9)
    return left == right


def _reference_rows(spec):
    """只取原包 train/validation 的已知行，供转换结果逐 ID 对照。"""
    train, _, _, paths = read_public(spec["package_root"] / "public/train.jsonl", spec)
    validation, _, _, _ = read_public(spec["package_root"] / "public/validation.jsonl", spec, paths)
    by_id = {row["id"]: row for row in train}
    for row in validation:
        if row["id"] in by_id:
            raise ValueError("official train/validation IDs overlap")
        by_id[row["id"]] = row
    return by_id, {row["id"] for row in train}, {row["id"] for row in validation}


def prepare_public(task_id, raw_root, baseline_root, config_root, output_root, *, bearing_root=None):
    """转换一个任务的公开原档案并写不可变清单；不接触隐藏 B 包。

    返回的 ``conversion_verified`` 仅说明已知基线行可复现；其余公开行
    的具体用途由后续本地模拟方案确定，正式训练权限以平台规定为准。
    """
    spec = load_spec(task_id, baseline_root, config_root)
    checked = preflight(spec)
    sources = inspect_public_sources(raw_root)["tasks"][task_id]
    raw_root = Path(raw_root).resolve()
    if task_id == "A":
        rows = gas_rows(raw_root / "uci-gas/gas-sensor-array-drift-dataset.zip")
    elif task_id == "C":
        rows = cmapss_rows(raw_root / "nasa-cmapss/CMAPSSData.zip")
    elif bearing_root is not None:
        from zhixun_harness.data.prepare_bearing import bearing_rows
        rows = bearing_rows(bearing_root)
    else:
        raise ValueError("task B requires an explicitly extracted bearing root")
    reference, initial_ids, validation_ids = _reference_rows(spec)
    task_root = Path(output_root).resolve() / task_id
    task_root.mkdir(parents=True, exist_ok=True)
    output_path = task_root / "all.jsonl"
    count, groups, seen, matched, mismatched = 0, set(), set(), set(), []
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=task_root, prefix=".conversion-", delete=False) as stream:
        staging = Path(stream.name)
        try:
            for row in rows:
                sample_id = row["id"]
                if sample_id in seen:
                    raise ValueError(f"converted sample ID repeats: {sample_id}")
                seen.add(sample_id)
                count += 1
                groups.add(group_key(row, task_id))
                old = reference.get(sample_id)
                if old is not None:
                    if _close_enough(row["inputs"], old["inputs"]) and _close_enough(row["answer"], old["answer"]):
                        matched.add(sample_id)
                    elif len(mismatched) < 20:
                        mismatched.append(sample_id)
                stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            staging.unlink(missing_ok=True)
            raise
    if not count:
        staging.unlink(missing_ok=True)
        raise ValueError("converted public dataset is empty")
    if output_path.exists():
        if digest_file(output_path) != digest_file(staging):
            staging.unlink(missing_ok=True)
            raise ValueError("existing public conversion differs; use a new output directory")
        staging.unlink()
    else:
        os.replace(staging, output_path)
    missing_reference = sorted(set(reference) - matched - set(mismatched))
    verified = not mismatched and not missing_reference
    manifest = {"format": FORMAT, "task_id": task_id, "scope": "public_A_research",
                "conversion_version": "official_task_description_reimplementation_v1",
                "raw_archives": sources["archives"], "output_path": str(output_path),
                "output_sha256": digest_file(output_path), "output_bytes": output_path.stat().st_size,
                "rows": count, "groups": len(groups), "initial_overlap": len(initial_ids & seen),
                "validation_overlap": len(validation_ids & seen), "reference_matched": len(matched),
                "reference_missing_count": len(missing_reference),
                "reference_mismatch_examples": mismatched, "conversion_verified": verified,
                "eligible_for_training": False,
                "reason": "data roles and official permitted split must be locked before training",
                "baseline_source_sha256": checked["source_sha256"]}
    write_once(task_root / "manifest.json", (json.dumps(manifest, ensure_ascii=False,
                                                          sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return manifest
