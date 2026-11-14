"""从已核对的公开 A 数据构造带固定数据角色的本地累计流。"""

import json
from pathlib import Path
import re

from zhixun_harness.common import digest_file, read_json, write_once
from zhixun_harness.data.audit import group_key, read_public
from zhixun_harness.tasks.specs import load_spec, preflight


FORMAT = "zhixun.public-stream.v1"


def _encode_rows(rows):
    """将本轮已下发样本编码为基线可读取的 JSONL。"""
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in rows).encode("utf-8")


def _group_order(task_id, rows):
    """按来源的数字顺序排列完整批次/设备，不把 10 排在 2 前面。"""
    meta = rows[0]["meta"]
    if task_id == "A":
        return (meta["source_batch"],)
    if task_id == "B":
        match = re.fullmatch(r"Bearing(\d+)_(\d+)", meta["bearing"])
        if match is None:
            raise ValueError("bearing name has an unknown ordering scheme")
        return tuple(map(int, match.groups()))
    return (meta["source_subset"], meta["unit"])


def prepare_research_stream(task_id, baseline_root, config_root, conversion_root, output_root, rounds=10):
    """验证原始数据转换与基线重叠，并预锁定未来分组的数据用途。

    这只是公开 A 的本地实验流，不代表正式平台的下发顺序。每组在所有
    轮次保持同一角色；selection/gate 永不进入训练池，初始 train 和
    validation 不重复下发。清单和累计快照只创建一次，重跑须逐字节一致。
    """
    if not 1 <= rounds <= 10:
        raise ValueError("research stream requires 1..10 rounds")
    spec = load_spec(task_id, baseline_root, config_root)
    preflight(spec)
    converted = Path(conversion_root).resolve() / task_id
    source = converted / "all.jsonl"
    manifest = read_json(converted / "manifest.json")
    if (manifest.get("task_id") != task_id or not manifest.get("conversion_verified") or
            manifest.get("output_sha256") != digest_file(source)):
        raise ValueError("public conversion is unverified or changed")
    initial, initial_ids, initial_groups, paths = read_public(
        spec["package_root"] / "public/train.jsonl", spec)
    validation, validation_ids, validation_groups, _ = read_public(
        spec["package_root"] / "public/validation.jsonl", spec, paths)
    all_rows, all_ids, _, _ = read_public(source, spec, paths)
    if not initial_ids | validation_ids <= all_ids or initial_groups & validation_groups:
        raise ValueError("converted data does not contain disjoint official references")
    by_group = {}
    for row in all_rows:
        by_group.setdefault(group_key(row, task_id), []).append(row)
    for group, rows in by_group.items():
        ids = {row["id"] for row in rows}
        if (ids & initial_ids and not ids <= initial_ids) or (ids & validation_ids and not ids <= validation_ids):
            raise ValueError(f"official train/validation cuts through group: {group}")
    future_groups = sorted(set(by_group) - initial_groups - validation_groups,
                           key=lambda group: _group_order(task_id, by_group[group]))
    if len(future_groups) < 3:
        raise ValueError("at least three unseen groups are needed for train/selection/gate")
    roles = {}
    for index, group in enumerate(future_groups):
        roles[group] = "selection" if index % 5 == 3 else "gate" if index % 5 == 4 else "train"
    if "selection" not in roles.values() or "gate" not in roles.values():
        # 少量设备时，最大的留给训练，其余两组分别供独立门控和筛选。
        by_size = sorted(future_groups, key=lambda group: (-len(by_group[group]), group))
        roles = {group: "train" for group in future_groups}
        roles[by_size[-1]] = "selection"
        roles[by_size[-2]] = "gate"
    if "train" not in roles.values():
        raise ValueError("no unseen training group remains")

    output_root = Path(output_root).resolve() / task_id
    output_root.mkdir(parents=True, exist_ok=True)
    release = []
    for number in range(1, rounds + 1):
        # 保持整组释放；分组数不足时允许末轮没有新增样本。
        end = (len(future_groups) * number + rounds - 1) // rounds
        release.append(future_groups[:end])
    snapshots = []
    for number, released in enumerate(release, 1):
        visible = set(released)
        rows = [row for row in all_rows if group_key(row, task_id) in visible]
        if not rows:
            raise ValueError("first research round has no new group")
        path = output_root / f"round-{number:02d}.jsonl"
        write_once(path, _encode_rows(rows))
        snapshots.append({"round_id": f"round-{number:02d}", "path": str(path),
                          "sha256": digest_file(path), "rows": len(rows),
                          "released_groups": released})
    result = {"format": FORMAT, "task_id": task_id, "scope": "public_A_local_research_only",
              "conversion_sha256": digest_file(converted / "manifest.json"),
              "converted_rows_sha256": manifest["output_sha256"],
              "initial_rows": len(initial), "validation_rows": len(validation),
              "roles": roles, "snapshots": snapshots,
              "role_rows": {role: sum(len(by_group[group]) for group, assigned in roles.items()
                                if assigned == role) for role in ("train", "selection", "gate")}}
    write_once(output_root / "roles.json", (json.dumps(result, ensure_ascii=False, sort_keys=True,
                                                        indent=2, allow_nan=False) + "\n").encode("utf-8"))
    return result


def split_visible_roles(rows, role_manifest, task_id):
    """按预锁定清单拆分本轮可见数据，未知分组一律拒绝。"""
    if role_manifest.get("format") != FORMAT or role_manifest.get("task_id") != task_id:
        raise ValueError("research role manifest has wrong format or task")
    result = {"train": [], "selection": [], "gate": []}
    for row in rows:
        role = role_manifest["roles"].get(group_key(row, task_id))
        if role not in result:
            raise ValueError("snapshot contains group outside locked research roles")
        result[role].append(row)
    return result
