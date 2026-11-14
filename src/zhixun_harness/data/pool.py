"""从初始训练集与本轮合法累计快照构造去重、可追溯的训练池。"""

import json

from zhixun_harness.common import digest_file, digest_json, write_once
from zhixun_harness.data.audit import _feature_paths, group_key, read_public


def build_pool(spec, snapshot_rows, reserved_rows, output_path):
    """保留原始训练样本并按 ID 加入新行，拒绝内容冲突和验证组泄漏。

    返回池路径及来源清单。平台重发的历史行不会重复追加，selection/gate
    的样本 ID 和设备组均不能进入训练池。不会改动原包的公开训练文件。
    """
    source = spec["package_root"] / "public/train.jsonl"
    initial, _, _, paths = read_public(source, spec)
    reserved_ids = {row["id"] for row in reserved_rows}
    reserved_groups = {group_key(row, spec["task_id"]) for row in reserved_rows}
    by_id = {row["id"]: row for row in initial}
    added = []
    for row in snapshot_rows:
        prior = by_id.get(row["id"])
        if prior is not None:
            if digest_json(prior) != digest_json(row):
                raise ValueError("cumulative row conflicts with initial training sample")
            continue
        by_id[row["id"]] = row
        added.append(row["id"])
    rows = list(by_id.values())
    if any(row["id"] in reserved_ids or group_key(row, spec["task_id"]) in reserved_groups
           for row in rows):
        raise ValueError("training pool overlaps reserved validation ID or group")
    # 初始训练 schema 是所有后续样本必须遵循的形状。
    if any(tuple(_feature_paths(row["inputs"])) != tuple(paths) for row in rows):
        raise ValueError("training pool feature schema differs from initial train")
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in rows).encode("utf-8")
    write_once(output_path, data)
    return {"source_sha256": digest_file(source), "pool_sha256": digest_file(output_path),
            "rows": len(rows), "initial_rows": len(initial), "new_ids": added,
            "deduplicated_rows": len(initial) + len(snapshot_rows) - len(rows)}
