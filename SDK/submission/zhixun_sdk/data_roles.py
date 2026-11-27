"""为逐轮到达的新样本固定监测/训练与 gate 角色。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
import re

from .platform_data import PublicData, split_validation


MODES = ("fixed-validation", "stable-three-way", "structure-aware")
DEFAULT_MODE = MODES[1]
_A_ID = re.compile(r"^gas_b(\d+)_")
BEARING_SNAPSHOT_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")
_C_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")
ENGINE_CYCLE_ID = _C_ID  # C 的公开样本 ID：子集、发动机编号、当前循环。


@dataclass(frozen=True)
class RoundData:
    """完成角色锁定后的数据：训练池来源、更新前监测、待训、selection、gate 与划分摘要。"""

    training_rows: list[dict]  # 排除留出行后，合法可训练的累计行。
    monitor_rows: list[dict]  # 本轮新到且分配为训练角色的更新前监测行。
    pending_training_rows: list[dict]  # 合法训练角色中，尚未进入已采纳训练历史的行。
    selection_rows: list[dict]  # 仅旧 fixed-validation 实验分支使用；默认分支为空。
    gate_rows: list[dict]  # 上线门控用，不参与训练或生成方案。
    role_summary: dict  # 本轮划分模式和各用途数量，供记录与大模型参考。


def _id_hash(value: str) -> bytes:
    """对样本或设备身份作稳定排序，重跑时保持相同分配。"""
    return hashlib.sha256(value.encode("utf-8")).digest()


def _engine_id(identity: str) -> str | None:
    """提取本地 C 公开流中的发动机身份；未知 ID 不作臆测。"""
    match = _C_ID.fullmatch(identity)
    return match.group(1) + ":" + match.group(2) if match else None


def assign_stable_roles(rows: list[dict], train_fraction: float = .70) -> dict[str, str]:
    """按样本 ID 稳定分配新批；默认 70% 监测/训练、30% 共用评估 gate。"""
    ranked = sorted(rows, key=lambda row: _id_hash(row["id"]))
    size = len(ranked)
    if size < 2:
        return {row["id"]: "train" for row in rows}
    train_end = min(size - 1, max(1, round(size * train_fraction)))
    return {row["id"]: ("train" if index < train_end else "gate")
            for index, row in enumerate(ranked)}


def assign_structured_roles(task_id: str, rows: list[dict], *,
                            prior_engine_roles: dict[str, str] | None = None,
                            train_fraction: float = .70) -> dict[str, str] | None:
    """A 按来源/类别分层，B 按轴承时块留间隔，C 按整机并兼顾各 FD 留出。"""
    role_by_id = {}  # 样本 ID 到训练、selection、gate 或 unused 角色的映射。
    if task_id == "A":
        source_class_groups = defaultdict(list)
        for row in rows:
            match = _A_ID.match(row["id"])
            if match is None:
                return None
            source_class_groups[(match.group(1), row["answer"])].append(row)
        for group_rows in source_class_groups.values():
            role_by_id.update(assign_stable_roles(group_rows))
        return role_by_id
    if task_id == "B":
        for row in rows:
            match = BEARING_SNAPSHOT_ID.fullmatch(row["id"])
            if match is None:
                return None
            # 固定的二十快照周期可跨批次复现，角色交界处留一快照间隔。
            position = (int(match.group(2)) - 1) % 20
            role_by_id[row["id"]] = ("train" if 1 <= position <= 13 else
                                     "gate" if 15 <= position <= 19 else "unused")
        return role_by_id
    engine_rows = defaultdict(list)  # 同一台发动机的全部可见循环共用一个角色。
    for row in rows:
        match = _C_ID.fullmatch(row["id"])
        if match is None:
            return None
        engine_rows[(match.group(1), match.group(2))].append(row["id"])
    engines_by_subset = defaultdict(list)  # FD 子集到本轮首次到达的完整发动机。
    for engine_key in engine_rows:
        engines_by_subset[engine_key[0]].append(engine_key)
    remaining = {subset: sorted(keys, key=lambda key: _id_hash(": ".join(key)))
                 for subset, keys in engines_by_subset.items()}  # 稳定排序便于复现。
    prior_count = defaultdict(int)  # 此前各 FD 已分配角色的发动机数。
    prior_gate_count = defaultdict(int)  # 此前各 FD 已分给 gate 的发动机数。
    for device, role in (prior_engine_roles or {}).items():
        subset = device.split(":", 1)[0]
        prior_count[subset] += 1
        if role == "gate":
            prior_gate_count[subset] += 1
    new_count = {subset: len(keys) for subset, keys in remaining.items()}
    engine_count = len(engine_rows)
    gate_count = min(engine_count - 1, max(1, round(engine_count * (1 - train_fraction)))) if engine_count >= 2 else 0
    gate_engines = set()  # 本轮被完整留出的发动机，训练和 gate 不共享循环。
    selected_by_subset = defaultdict(int)
    for _ in range(gate_count):
        # 优先补足累计留出比例低的 FD，而不是总把较大的 FD 放到排序末尾。
        subset = max((name for name, keys in remaining.items() if keys),
                     key=lambda name: ((prior_count[name] + new_count[name]) *
                                       (1 - train_fraction) - prior_gate_count[name] -
                                       selected_by_subset[name], name))
        gate_engines.add(remaining[subset].pop(0))
        selected_by_subset[subset] += 1
    for engine_key, sample_ids in engine_rows.items():
        role = "gate" if engine_key in gate_engines else "train"
        role_by_id.update({sample_id: role for sample_id in sample_ids})
    return role_by_id


def split_round(task_id: str, round_index: int, state: dict,
                public_data: PublicData, classes: list[str]) -> RoundData:
    """给首次出现的样本分配固定用途，再从累计数据恢复本轮各集合。

    输入是 ``platform_data`` 审核过的 ``PublicData`` 和可继承的状态；
    返回 ``RoundData``，其中训练/监测行与 selection/gate 行互不重叠。
    留出分配写回状态，保证平台重发旧行时不改变用途。
    """
    # 公开投影中的四组数据还没有隔离训练、selection 和 gate 的用途。
    training_rows = public_data.training_rows
    validation_rows = public_data.validation_rows
    newly_arrived_rows = public_data.newly_arrived_rows
    pending_training_rows = public_data.pending_training_rows
    mode = os.environ.get("ZHIXUN_SPLIT_MODE", DEFAULT_MODE)
    if mode not in MODES:
        raise ValueError(f"未知数据划分方式：{mode}")
    if state.get("split_mode") not in (None, mode):
        raise ValueError("同一次运行中不得改变数据角色划分方式")
    state["split_mode"] = mode
    if mode == MODES[0]:
        selection_rows, gate_rows = split_validation(validation_rows, task_id, classes)
        return RoundData(training_rows, newly_arrived_rows, pending_training_rows,
                         selection_rows, gate_rows,
                         {"mode": mode, "train": len(training_rows),
                          "selection": len(selection_rows), "gate": len(gate_rows),
                          "pending_train": len(pending_training_rows),
                          "new_train": len(newly_arrived_rows), "new_gate": 0,
                          "train_fraction": None})
    heldout_roles = state.setdefault("heldout_roles", {})  # 首次分配后跨轮沿用的留出角色。
    # 平台公开 train 只含逐轮下发的新数据；首轮全部样本也要固定用途并监测。
    eligible_arrivals = newly_arrived_rows
    train_fraction = state.get("next_train_fraction", .70)  # 上一轮方案只影响本轮首次下发的行。
    if mode == MODES[1]:
        assigned_roles = assign_stable_roles(eligible_arrivals, train_fraction)
    else:
        if task_id == "C":
            remembered_engine_roles = state.setdefault("group_roles", {})
            known_roles = {row["id"]: remembered_engine_roles[engine_id]
                           for row in eligible_arrivals
                           if (engine_id := _engine_id(row["id"])) in remembered_engine_roles}
            new_engine_rows = [row for row in eligible_arrivals
                               if _engine_id(row["id"]) is not None and row["id"] not in known_roles]
            unrecognized_rows = [row for row in eligible_arrivals if _engine_id(row["id"]) is None]
            assigned_roles = assign_structured_roles(
                task_id, new_engine_rows, prior_engine_roles=remembered_engine_roles,
                train_fraction=train_fraction) or {}
            assigned_roles.update(assign_stable_roles(unrecognized_rows, train_fraction))
            assigned_roles.update(known_roles)
            for row in new_engine_rows:
                remembered_engine_roles[_engine_id(row["id"])] = assigned_roles[row["id"]]
        else:
            assigned_roles = assign_structured_roles(task_id, eligible_arrivals)
        if assigned_roles is None:
            assigned_roles = assign_stable_roles(eligible_arrivals, train_fraction)
    train_caps_json = os.environ.get("ZHIXUN_TRAIN_CAPS")
    if train_caps_json:
        train_caps_by_round = json.loads(train_caps_json)
        round_train_cap = train_caps_by_round.get(str(round_index))
        if type(round_train_cap) is not int or round_train_cap < 0:
            raise ValueError("本轮实验训练行数上限非法")
        train_ids = sorted((sample_id for sample_id, role in assigned_roles.items() if role == "train"), key=_id_hash)
        for sample_id in train_ids[round_train_cap:]:
            assigned_roles[sample_id] = "unused"
    for identity, role in assigned_roles.items():
        if role != "train":
            heldout_roles[identity] = role
    allowed_training_rows = [row for row in training_rows if row["id"] not in heldout_roles]
    monitor_rows = [row for row in eligible_arrivals if row["id"] not in heldout_roles]
    allowed_pending_rows = [row for row in pending_training_rows if row["id"] not in heldout_roles]
    selection_rows = [row for row in training_rows if heldout_roles.get(row["id"]) == "selection"]
    gate_rows = [row for row in training_rows if heldout_roles.get(row["id"]) == "gate"]
    role_summary = {
        "mode": mode, "train": len(allowed_training_rows), "selection": len(selection_rows),
        "gate": len(gate_rows), "pending_train": len(allowed_pending_rows),
        "new_train": len(monitor_rows),
        "new_gate": sum(role == "gate" for role in assigned_roles.values()),
        "train_fraction": train_fraction,
        "heldout": len(heldout_roles), "unused": sum(role == "unused" for role in heldout_roles.values())}
    return RoundData(allowed_training_rows, monitor_rows, allowed_pending_rows,
                     selection_rows, gate_rows, role_summary)
