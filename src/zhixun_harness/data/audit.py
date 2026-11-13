"""只审计赛事提供的公开 JSONL，并固定划分 selection 与 gate。"""

from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path

from zhixun_harness.common import digest_file, write_once


def _unique_object(pairs):
    """解析单个 JSON 对象时拒绝重复键，避免字段被后出现的值覆盖。"""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value):
    """拒绝 JSON 中非标准的 NaN 或 Infinity 常量。"""
    raise ValueError(f"nonfinite JSON number: {value}")


def _feature_paths(value, prefix=()):
    """递归枚举数值特征的路径，并拒绝非有限数值或其他类型。

    字典键按固定顺序遍历；返回的路径序列用于检查各样本特征结构一致。
    """
    if isinstance(value, dict):
        for key in sorted(value):
            if not isinstance(key, str):
                raise ValueError("feature key must be text")
            yield from _feature_paths(value[key], prefix + (key,))
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from _feature_paths(child, prefix + (index,))
    elif isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        yield prefix
    else:
        raise ValueError("features must be finite numbers")


def group_key(row, task_id):
    """返回样本所属的不可拆分分组键，供数据隔离检查使用。

    A 按源批次，B 按整根 bearing，C 按 FD 子集和整台 engine 分组；
    所需 ``meta`` 字段缺失或类型错误时直接报错。
    """
    meta = row["meta"]
    if task_id == "A":
        value = meta.get("source_batch")
        if type(value) is not int or value < 1 or type(meta.get("source_index")) is not int:
            raise ValueError("A requires source_batch/source_index")
        return f"batch:{value}"
    if task_id == "B":
        value = meta.get("bearing")
        if not isinstance(value, str) or not value:
            raise ValueError("B requires bearing")
        return f"bearing:{value}"
    subset, unit = meta.get("source_subset"), meta.get("unit")
    if not isinstance(subset, str) or type(unit) is not int:
        raise ValueError("C requires source_subset/unit")
    return f"{subset}:unit:{unit}"


def read_public(path, spec, expected_paths=None):
    """读取公开 JSONL，逐行校验样本 ID、特征结构、标签和来源分组。

    ``expected_paths`` 用训练集的特征路径约束验证集 schema。
    返回 ``(rows, ids, groups, feature_paths)``；禁止空数据、重复 ID、
    非有限特征和不符合任务契约的标签。
    """
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError(f"invalid public dataset: {path}")
    rows, ids, groups = [], set(), set()
    feature_paths = expected_paths
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if not isinstance(row, dict) or not {"id", "inputs", "answer", "meta"} <= row.keys():
                raise ValueError(f"line {number}: missing id, inputs, answer or meta")
            if not isinstance(row["id"], str) or not row["id"] or row["id"] in ids:
                raise ValueError(f"line {number}: duplicate or empty ID")
            if not isinstance(row["inputs"], dict) or not isinstance(row["meta"], dict):
                raise ValueError(f"line {number}: invalid inputs/meta")
            # 先检查 A/C 的专属输入形状，再用通用数值路径检查所有任务的 schema。
            if spec["task_id"] == "A" and (set(row["inputs"]) != {"features"} or
                    not isinstance(row["inputs"]["features"], list) or len(row["inputs"]["features"]) != 128):
                raise ValueError(f"line {number}: A needs 128 features")
            if spec["task_id"] == "C" and (set(row["inputs"]) != {"settings", "sensors"} or
                    len(row["inputs"]["settings"]) != 3 or len(row["inputs"]["sensors"]) != 21):
                raise ValueError(f"line {number}: C needs 3 settings and 21 sensors")
            current = tuple(_feature_paths(row["inputs"]))
            if len(current) != spec["feature_count"] or (feature_paths is not None and current != feature_paths):
                raise ValueError(f"line {number}: feature schema mismatch")
            feature_paths = current
            answer = row["answer"]
            if spec["task"] == "classification":
                if answer not in spec["classes"]:
                    raise ValueError(f"line {number}: unknown class")
            elif isinstance(answer, bool) or not isinstance(answer, (int, float)) or not math.isfinite(answer) or answer < 0:
                raise ValueError(f"line {number}: invalid nonnegative RUL")
            ids.add(row["id"])
            groups.add(group_key(row, spec["task_id"]))
            rows.append(row)
    if not rows:
        raise ValueError(f"empty public dataset: {path}")
    return rows, ids, groups, feature_paths


def split_validation(rows, spec):
    """根据任务来源结构，固定划分候选筛选集与独立 gate 集。

    A 在当前单一验证批次内按类别和时间切分，确保六类均存在；
    B 将整根 bearing 留给 gate；C 在每个 FD 子集中按整台 engine 切分。
    返回 ``(selection, gate, method)``，并检查分组不泄漏。
    """
    task_id = spec["task_id"]
    selected = set()
    method = ""
    if task_id == "A":
        # A 的公开验证样本同属一个批次，只能按类别分别排序时间索引后切分。
        by_class = defaultdict(list)
        for row in rows:
            by_class[row["answer"]].append(row)
        for label in spec["classes"]:
            part = sorted(by_class[label], key=lambda row: row["meta"]["source_index"])
            if len(part) < 4:
                raise ValueError(f"insufficient A validation class: {label}")
            selected.update(row["id"] for row in part[:len(part) // 2])
        method = "class-stratified chronological split within source batch; weak drift evidence"
    elif task_id == "B":
        # 同根 bearing 的相邻快照相似，因此整根轴承只能落在一侧。
        by_group = defaultdict(list)
        for row in rows:
            by_group[group_key(row, task_id)].append(row)
        if len(by_group) < 3:
            raise ValueError("B validation requires at least three bearings")
        gate_group = max(by_group, key=lambda key: (len(by_group[key]), key))
        selected.update(row["id"] for key, part in by_group.items() if key != gate_group for row in part)
        method = f"whole-bearing split; largest bearing {gate_group} reserved for gate"
    else:
        # 用稳定哈希在每个 FD 子集内选择整台 engine，避免随机切分造成泄漏。
        by_subset = defaultdict(lambda: defaultdict(list))
        for row in rows:
            key = group_key(row, task_id)
            by_subset[row["meta"]["source_subset"]][key].append(row)
        for subset, groups in by_subset.items():
            keys = sorted(groups, key=lambda key: hashlib.sha256(key.encode()).hexdigest())
            if len(keys) < 2:
                raise ValueError(f"C subset has too few units: {subset}")
            gate_count = max(1, round(len(keys) * 0.3))
            selected.update(row["id"] for key in keys[gate_count:] for row in groups[key])
        method = "whole-engine hash split, stratified by FD subset"
    selection = [row for row in rows if row["id"] in selected]
    gate = [row for row in rows if row["id"] not in selected]
    if not selection or not gate or {row["id"] for row in selection} & {row["id"] for row in gate}:
        raise ValueError("invalid validation split")
    if task_id != "A" and {group_key(row, task_id) for row in selection} & {group_key(row, task_id) for row in gate}:
        raise ValueError("group leakage between selection and gate")
    if task_id == "A":
        for part in (selection, gate):
            if set(row["answer"] for row in part) != set(spec["classes"]):
                raise ValueError("A split lacks a class")
    return selection, gate, method


def _jsonl(rows):
    """按原顺序将样本编码为紧凑的 UTF-8 JSONL 字节串。"""
    return ("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)).encode()


def audit_and_split(spec, run_dir, train_path=None):
    """审计合法 train/公开 validation，并写出不可变的 selection/gate 文件。

    ``train_path`` 省略时沿用原包公开 train；回放时传入累计训练池。
    两份数据必须在 ID 与来源分组上互不重叠。返回验证样本、两份切分
    样本和审计摘要；摘要包含路径、行数、分组数及 SHA，供 runner 留痕。
    """
    root = spec["package_root"]
    train_path = root / "public/train.jsonl" if train_path is None else Path(train_path)
    validation_path = root / "public/validation.jsonl"
    train, train_ids, train_groups, paths = read_public(train_path, spec)
    validation, val_ids, val_groups, _ = read_public(validation_path, spec, paths)
    if train_ids & val_ids or train_groups & val_groups:
        raise ValueError("public train/validation ID or group leakage")
    selection, gate, method = split_validation(validation, spec)
    selection_path, gate_path = run_dir / "selection.jsonl", run_dir / "gate.jsonl"
    write_once(selection_path, _jsonl(selection))
    write_once(gate_path, _jsonl(gate))
    summary = {"train": {"path": str(train_path), "sha256": digest_file(train_path), "rows": len(train), "groups": len(train_groups)},
               "validation": {"path": str(validation_path), "sha256": digest_file(validation_path), "rows": len(validation), "groups": len(val_groups)},
               "selection": {"sha256": digest_file(selection_path), "rows": len(selection), "groups": len({group_key(row, spec['task_id']) for row in selection})},
               "gate": {"sha256": digest_file(gate_path), "rows": len(gate), "groups": len({group_key(row, spec['task_id']) for row in gate})},
               "split_method": method}
    if spec["task_id"] == "A":
        summary["selection"]["classes"] = dict(Counter(row["answer"] for row in selection))
        summary["gate"]["classes"] = dict(Counter(row["answer"] for row in gate))
    return validation, selection, gate, summary
