"""从已核对的公开 A 数据构造本地累计流，不修改原始工业基线。"""

import hashlib
import json
from pathlib import Path
import re

from zhixun_harness.common import digest_file, digest_json, read_json, write_once
from zhixun_harness.data.audit import group_key, read_public
from zhixun_harness.tasks.specs import load_spec, preflight


FORMAT = "zhixun.public-stream.v1"
MONITOR_FORMAT = "zhixun.monitor-stream.v1"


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


def _verified_public(task_id, baseline_root, config_root, conversion_root):
    """核对转换文件、原基线已见样本和不可拆分的来源组，供两种本地流共用。"""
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
    if (not initial_ids | validation_ids <= all_ids or initial_ids & validation_ids or
            initial_groups & validation_groups):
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
    return converted, manifest, initial, validation, all_rows, by_group, future_groups


def prepare_research_stream(task_id, baseline_root, config_root, conversion_root, output_root, rounds=10):
    """保留旧版整组角色研究流，供已完成实验原样复现。

    每组在所有轮次保持同一 train/selection/gate 角色；该入口不代表
    新确定的“所有新增数据仅用于监测”的默认实验方案。
    """
    if not 1 <= rounds <= 10:
        raise ValueError("research stream requires 1..10 rounds")
    converted, manifest, initial, validation, all_rows, by_group, future_groups = _verified_public(
        task_id, baseline_root, config_root, conversion_root)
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


def _monitor_rounds(task_id, by_group, future_groups):
    """为每个新样本指定唯一开放轮次；仅安排到达时间，不划分数据用途。"""
    release = {}
    if task_id == "A":
        if set(future_groups) != {f"batch:{number}" for number in range(3, 11)}:
            raise ValueError("A monitor stream requires original batches 3..10")
        stages = {3: (1,), 4: (2,), 5: (2,), 6: (3, 4), 7: (5, 6),
                  8: (7,), 9: (8,), 10: (9, 10)}
        for batch, rounds in stages.items():
            rows = by_group[f"batch:{batch}"]
            if len(rounds) == 2:
                # 原文件按类别聚集；稳定哈希均分，避免直接截半造成类别缺失。
                rows = sorted(rows, key=lambda row: (hashlib.sha256(row["id"].encode()).digest(),
                                                     row["id"]))
                if len(rows) < 2:
                    raise ValueError("A source batch is too small to split")
            cut = len(rows) // 2 if len(rounds) == 2 else len(rows)
            for index, row in enumerate(rows):
                release[row["id"]] = rounds[0] if index < cut else rounds[-1]
    elif task_id == "B":
        if len(future_groups) != 3:
            raise ValueError("B monitor stream requires three unseen bearings")
        for group in future_groups:
            rows = sorted(by_group[group], key=lambda row: row["meta"]["snapshot"])
            if (len(rows) < 10 or
                    [row["meta"]["snapshot"] for row in rows] != list(range(1, len(rows) + 1))):
                raise ValueError("B bearing snapshots must be complete and ordered")
            for index, row in enumerate(rows):
                release[row["id"]] = 1 + index * 10 // len(rows)
    else:
        if len(future_groups) < 10:
            raise ValueError("C monitor stream needs at least ten unseen engines")
        total_rows = [0] * 10
        subset_rows = [{} for _ in range(10)]
        subsets = sorted({by_group[group][0]["meta"]["source_subset"] for group in future_groups})
        for subset in subsets:
            groups = [group for group in future_groups
                      if by_group[group][0]["meta"]["source_subset"] == subset]
            for group in sorted(groups, key=lambda key: (-len(by_group[key]), key)):
                # 整机入同一轮；先平衡该 FD 工况，再兼顾全轮行数。
                slot = min(range(10), key=lambda index: (subset_rows[index].get(subset, 0),
                                                        total_rows[index], index))
                count = len(by_group[group])
                subset_rows[slot][subset] = subset_rows[slot].get(subset, 0) + count
                total_rows[slot] += count
                for row in by_group[group]:
                    release[row["id"]] = slot + 1
    if len(release) != sum(len(by_group[group]) for group in future_groups) or set(release.values()) != set(range(1, 11)):
        raise ValueError("monitor stream does not release every new sample across ten rounds")
    return release


def prepare_monitor_stream(task_id, baseline_root, config_root, conversion_root, output_root):
    """只用原 validation 做 selection/gate，生成十轮仅含新监测样本的累计快照。

    本地预先规划开放顺序供模拟平台使用；Harness 运行时仍须先提交当前
    决定，才可读取下一轮快照。正式平台怎样分批必须以其实际接口为准。
    """
    converted, source_manifest, initial, validation, all_rows, by_group, future_groups = _verified_public(
        task_id, baseline_root, config_root, conversion_root)
    release = _monitor_rounds(task_id, by_group, future_groups)
    output_root = Path(output_root).resolve() / task_id
    if (output_root / "roles.json").exists():
        raise ValueError("monitor stream must use a separate directory from the old role stream")
    output_root.mkdir(parents=True, exist_ok=True)
    visible = set()
    snapshots = []
    for number in range(1, 11):
        new_ids = {sample_id for sample_id, round_number in release.items() if round_number == number}
        visible.update(new_ids)
        rows = [row for row in all_rows if row["id"] in visible]
        if len(rows) != len(visible):
            raise ValueError("cumulative monitor snapshot has missing or duplicated rows")
        path = output_root / f"round-{number:02d}.jsonl"
        write_once(path, _encode_rows(rows))
        snapshots.append({"round_id": f"round-{number:02d}", "path": str(path),
                          "sha256": digest_file(path), "rows": len(rows),
                          "new_rows": len(new_ids), "new_ids_sha256": digest_json(sorted(new_ids)),
                          "new_groups": sorted({group_key(row, task_id) for row in rows
                                                if row["id"] in new_ids})})
    result = {"format": MONITOR_FORMAT, "task_id": task_id,
              "scope": "public_A_local_monitor_only", "rounds": 10,
              "conversion_sha256": digest_file(converted / "manifest.json"),
              "converted_rows_sha256": source_manifest["output_sha256"],
              "initial_rows": len(initial), "validation_rows": len(validation),
              "monitor_rows": len(release), "validation_use": "baseline_selection_and_gate_only",
              "snapshots": snapshots}
    write_once(output_root / "manifest.json", (json.dumps(result, ensure_ascii=False, sort_keys=True,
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
