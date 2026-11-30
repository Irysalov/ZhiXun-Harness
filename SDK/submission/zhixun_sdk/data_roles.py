"""为逐轮到达的新样本固定监测/训练与 gate 角色。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import os
import re

from .platform_data import PublicData, split_validation


MODES = ("fixed-validation", "stable-three-way", "structure-aware", "device-isolated")
DEFAULT_MODE = MODES[1]
_A_ID = re.compile(r"^gas_b(\d+)_")
BEARING_SNAPSHOT_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")
_C_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")
ENGINE_CYCLE_ID = _C_ID  # C 的公开样本 ID：子集、发动机编号、当前循环。
DEVICE_INPUT_FIELDS = frozenset({"bearing", "bearing_id", "device", "device_id",
                                 "equipment_id", "machine_id", "unit_id", "asset_id"})


def default_mode(task_id: str) -> str:
    """三个任务默认按来源、轴承时块或完整发动机分配训练与 gate。"""
    return "structure-aware"


@dataclass(frozen=True)
class RoundData:
    """完成角色锁定后的数据：训练池来源、更新前监测、待训、selection、gate 与划分摘要。"""

    training_rows: list[dict]  # 排除留出行后，合法可训练的累计行。
    monitor_rows: list[dict]  # 本轮新到且分配为训练角色的更新前监测行。
    pending_training_rows: list[dict]  # 合法训练角色中，尚未进入已采纳训练历史的行。
    selection_rows: list[dict]  # 仅旧 fixed-validation 实验分支使用；默认分支为空。
    gate_rows: list[dict]  # 上线门控用，不参与训练或生成方案。
    role_summary: dict  # 本轮划分模式和各用途数量，供记录与大模型参考。


def bearing_id_visibility(training_rows: list[dict], new_rows: list[dict]) -> dict:
    """只用 B 的公开训练行统计设备编号可见性，供平台轮次报告展示。

    输入分别是平台本轮累计公开行和首次到达行；只输出数量与输入字段名，
    不保存样本 ID、轴承编号、特征值或隐藏预测行。
    """
    # 可解析编号只表示训练行的 id 符合公开数据格式，不代表预测样本也提供 id。
    visible_bearings = set()
    cumulative_parseable = 0
    input_fields = set()
    for row in training_rows:
        match = BEARING_SNAPSHOT_ID.fullmatch(row["id"])
        if match:
            cumulative_parseable += 1
            visible_bearings.add(match.group(1))
        input_fields.update(row["inputs"])
    new_parseable = sum(BEARING_SNAPSHOT_ID.fullmatch(row["id"]) is not None
                        for row in new_rows)
    return {"public_cumulative_rows": len(training_rows),
            "public_new_rows": len(new_rows),
            "cumulative_rows_with_bearing_id": cumulative_parseable,
            "new_rows_with_bearing_id": new_parseable,
            "distinct_visible_bearings": len(visible_bearings),
            "public_input_fields": sorted(input_fields),
            "explicit_device_fields_in_inputs": sorted(input_fields & DEVICE_INPUT_FIELDS),
            "predict_sample_id_available_in_sdk": False}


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
        # 每 20 个时点保留两处间隔；下一轮比例决定其余时点的训练/gate 边界。
        train_end = min(17, max(3, round(20 * train_fraction) - 1))
        for row in rows:
            match = BEARING_SNAPSHOT_ID.fullmatch(row["id"])
            if match is None:
                return None
            # 固定的二十快照周期可跨批次复现，角色交界处留一快照间隔。
            position = (int(match.group(2)) - 1) % 20
            role_by_id[row["id"]] = ("train" if 1 <= position <= train_end else
                                     "gate" if train_end + 2 <= position <= 19 else "unused")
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
    known_count = sum(prior_count.values())  # 已分配的发动机也计入目标比例，避免单机逐轮下发时永远没有 gate。
    known_gate_count = sum(prior_gate_count.values())
    target_gate_count = round((known_count + engine_count) * (1 - train_fraction))
    if known_count + engine_count >= 2 and known_gate_count == 0:
        target_gate_count = max(1, target_gate_count)
    gate_count = min(engine_count, max(0, target_gate_count - known_gate_count))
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
    mode = os.environ.get("ZHIXUN_SPLIT_MODE", default_mode(task_id))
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
    if mode == "device-isolated":
        if task_id not in ("B", "C"):
            raise ValueError("整设备隔离只适用于 B/C")
        arrival_roles = state.setdefault("arrival_device_roles", {})  # 首次到达的整台设备到固定用途。
        assigned_roles = {}
        if eligible_arrivals:
            role_policy = (os.environ.get("ZHIXUN_C_DEVICE_ROLE_POLICY", "target-ratio")
                           if task_id == "C" else "target-ratio")
            if role_policy not in ("target-ratio", "paired-fd"):
                raise ValueError("ZHIXUN_C_DEVICE_ROLE_POLICY 不受支持")
            if role_policy == "paired-fd":
                visible_engines = {_engine_id(row["id"]) for row in eligible_arrivals}
                if len(visible_engines) == 1 and None not in visible_engines:
                    fd_subset = next(iter(visible_engines)).split(":", 1)[0]
                else:
                    fd_subset = None  # 编号不可解析时仍按整轮交替，绝不拆开一台设备。
                earlier_fds = state.setdefault("arrival_device_fds", {})
                same_fd_arrivals = sum(value == fd_subset for value in earlier_fds.values())
                arrival_role = "train" if same_fd_arrivals % 2 == 0 else "gate"
                earlier_fds[str(round_index)] = fd_subset
            else:
                device_count = len(arrival_roles) + 1  # 只计有新数据的轮次，每轮恰好一台完整设备。
                prior_gate_count = sum(role == "gate" for role in arrival_roles.values())
                target_gate_count = round(device_count * (1 - train_fraction))
                if device_count >= 2 and prior_gate_count == 0:
                    target_gate_count = max(1, target_gate_count)
                arrival_role = "gate" if prior_gate_count < target_gate_count else "train"
            assigned_roles = {row["id"]: arrival_role for row in eligible_arrivals}
            arrival_roles[str(round_index)] = arrival_role
        structure_status = "whole_arrival_device"
    elif mode == MODES[1]:
        assigned_roles = assign_stable_roles(eligible_arrivals, train_fraction)
        structure_status = "not_requested"  # 本轮没有尝试按设备结构分配。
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
            assigned_roles = assign_structured_roles(
                task_id, eligible_arrivals, train_fraction=train_fraction)
        if assigned_roles is None:
            assigned_roles = assign_stable_roles(eligible_arrivals, train_fraction)
            structure_status = "unrecognized_ids"  # 公开 ID 不含可解析设备编号。
        else:
            structure_status = "applied"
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
        "new_unused": sum(role == "unused" for role in assigned_roles.values()),
        "train_fraction": train_fraction,
        "arrival_unit": "whole_device" if mode == "device-isolated" else "sample_or_group",
        "assigned_device_count": (len(state.get("arrival_device_roles", {}))
                                  if mode == "device-isolated" else None),
        "gate_device_count": (len({_engine_id(row["id"]) for row in gate_rows
                                   if _engine_id(row["id"]) is not None})
                              if task_id == "C" and mode == "structure-aware" else
                              sum(role == "gate" for role in state.get("arrival_device_roles", {}).values())
                              if mode == "device-isolated" else None),
        "train_device_count": (len({_engine_id(row["id"]) for row in allowed_training_rows
                                    if _engine_id(row["id"]) is not None})
                               if task_id == "C" and mode == "structure-aware" else None),
        "device_role_policy": (os.environ.get("ZHIXUN_C_DEVICE_ROLE_POLICY", "target-ratio")
                               if task_id == "C" and mode == "device-isolated" else None),
        "heldout": len(heldout_roles), "unused": sum(role == "unused" for role in heldout_roles.values()),
        "structure_status": structure_status}
    return RoundData(allowed_training_rows, monitor_rows, allowed_pending_rows,
                     selection_rows, gate_rows, role_summary)
