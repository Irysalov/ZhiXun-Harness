"""在模拟平台上比较三种新数据划分，并把原始结果留在 simulator/runs。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.2"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform  # noqa: E402
from simulator.run import _rows  # noqa: E402
from zhixun_sdk.data_roles import assign_stable_roles, assign_structured_roles  # noqa: E402
from zhixun_sdk.industrial import package_root  # noqa: E402


STREAM = SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1"
OUTPUT = SDK_ROOT / "simulator/runs/critical-split-v1"
MODES = ("fixed-validation", "stable-three-way", "structure-aware")


def _hash(value: str) -> bytes:
    return hashlib.sha256(value.encode("utf-8")).digest()


def _group(task: str, row: dict) -> str:
    """只在模拟平台侧识别公开 A 数据来源，分组信息不写入 SDK 下发行。"""
    identity = row["id"]
    if task == "A":
        match = re.match(r"^gas_b(\d+)_", identity)
        return f"batch:{match.group(1)}" if match else identity
    if task == "B":
        match = re.match(r"^xjtu_(Bearing\d+_\d+)_s", identity)
        return match.group(1) if match else identity
    match = re.match(r"^(fd\d+)_train_u(\d+)_c", identity)
    return f"{match.group(1)}:unit:{match.group(2)}" if match else identity


def load_public(task: str) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """加载公开基线与监测流；把统一的外部评分组从全部下发轮次扣除。"""
    root = package_root(task)
    initial = _rows(root / "public/train.jsonl")
    validation = _rows(root / "public/validation.jsonl")
    stream = _rows(STREAM / task / "round-10.jsonl")
    if task == "A":
        outer_groups = {"batch:10"}
    elif task == "B":
        outer_groups = {"Bearing3_5"}
    else:
        groups = defaultdict(set)
        for row in stream:
            key = _group(task, row)
            groups[key.split(":")[0]].add(key)
        outer_groups = set()
        for keys in groups.values():
            unique = sorted(set(keys), key=_hash)
            outer_groups.update(unique[:max(2, round(len(unique) * .10))])
    outer = [row for row in stream if _group(task, row) in outer_groups]
    available = [row for row in stream if _group(task, row) not in outer_groups]
    if not outer or not available:
        raise ValueError("独立评分集或可下发数据为空")
    ids = [{row["id"] for row in part} for part in (initial, validation, available, outer)]
    if any(ids[i] & ids[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("公开数据用途发生重叠")
    return initial, validation, available, outer


def _partition(rows: list[dict], slots: tuple[int, ...]) -> list[list[dict]]:
    """按序切为接近等量的片段，并映射到指定的到达轮次。"""
    result = [[] for _ in range(10)]
    for index, row in enumerate(rows):
        slot = min(len(slots) - 1, index * len(slots) // len(rows))
        result[slots[slot] - 1].append(row)
    return result


def arrival_batches(task: str, available: list[dict], schedule: str) -> list[list[dict]]:
    """构造十轮均衡、集中、来源偏斜的到达顺序；每个样本仅首次到达一次。"""
    if schedule == "bursty":
        slots = (1, 4, 7, 10)
    else:
        slots = tuple(range(1, 11))
    result = [[] for _ in range(10)]
    if schedule == "skewed":
        groups = defaultdict(list)
        for row in available:
            groups[_group(task, row)].append(row)
        if task == "A":
            for index, key in enumerate(sorted(groups, key=lambda name: int(name.split(":")[1]))):
                result[min(9, round(index * 9 / (len(groups) - 1)))].extend(groups[key])
        elif task == "B":
            for index, key in enumerate(sorted(groups)):
                ordered = sorted(groups[key], key=lambda row: row["id"])
                early = .75 if index % 2 == 0 else .25
                boundary = round(len(ordered) * early)
                for half, block in enumerate((ordered[:boundary], ordered[boundary:])):
                    chunks = _partition(block, (1, 2, 3, 4, 5) if half == 0 else (6, 7, 8, 9, 10))
                    for round_index, chunk in enumerate(chunks):
                        result[round_index].extend(chunk)
        else:
            ordered = sorted(groups)
            total = sum(len(groups[key]) for key in ordered)
            seen = 0
            for key in ordered:
                slot = min(9, seen * 10 // total)
                result[slot].extend(groups[key])
                seen += len(groups[key])
        return result
    if task == "A":
        return _partition(sorted(available, key=lambda row: (_group(task, row), row["id"])), slots)
    groups = defaultdict(list)
    for row in available:
        groups[_group(task, row)].append(row)
    if task == "B":
        for group in groups.values():
            chunks = _partition(sorted(group, key=lambda row: row["id"]), slots)
            for index, chunk in enumerate(chunks):
                result[index].extend(chunk)
    else:
        # 同一台发动机的全部循环始终只在一轮下发。
        load = {slot: 0 for slot in slots}
        for key in sorted(groups, key=lambda name: (-len(groups[name]), _hash(name))):
            slot = min(slots, key=lambda item: (load[item], item))
            result[slot - 1].extend(groups[key])
            load[slot] += len(groups[key])
    return result


def _snapshots(initial: list[dict], arrivals: list[list[dict]]) -> list[list[dict]]:
    cumulative = list(initial)
    result = []
    for batch in arrivals:
        cumulative.extend(batch)
        result.append(list(cumulative))
    return result


def _caps(task: str, arrivals: list[list[dict]]) -> dict[str, int]:
    """取稳定三分和结构分组在各轮可训行数的较小值。"""
    result = {}
    for number, rows in enumerate(arrivals, 1):
        stable = assign_stable_roles(rows)
        grouped = assign_structured_roles(task, rows) or stable
        result[str(number)] = min(sum(role == "train" for role in stable.values()),
                                  sum(role == "train" for role in grouped.values()))
    return result


def _run(task: str, experiment: str, schedule: str, mode: str, initial: list[dict],
         validation: list[dict], arrivals: list[list[dict]], outer: list[dict],
         *, caps: dict[str, int] | None = None, mask_stable: bool = False) -> dict:
    """一次运行独占模拟平台状态，逐轮保存留出集分数及决策。"""
    if mask_stable:
        arrivals = [[row for row in batch if roles[row["id"]] == "train"]
                    for batch in arrivals for roles in [assign_stable_roles(batch)]]
    root = OUTPUT / experiment / task / schedule / mode
    if root.exists():
        raise FileExistsError(f"实验产物已存在：{root}")
    env_before = {key: os.environ.get(key) for key in ("ZHIXUN_SPLIT_MODE", "ZHIXUN_TRAIN_CAPS")}
    os.environ["ZHIXUN_SPLIT_MODE"] = mode
    if caps is None:
        os.environ.pop("ZHIXUN_TRAIN_CAPS", None)
    else:
        os.environ["ZHIXUN_TRAIN_CAPS"] = json.dumps(caps)
    available_rounds = [number for number, batch in enumerate(arrivals, 1) if batch]
    if schedule in ("uniform", "same-ids", "same-count"):
        train_rounds = (2, 5, 8)
    elif schedule == "bursty":
        train_rounds = tuple(available_rounds[:3])
    else:
        train_rounds = tuple(available_rounds[index * (len(available_rounds) - 1) // 4]
                             for index in (1, 2, 3))
    if len(set(train_rounds)) != 3:
        raise ValueError("可下发轮次不足以做三次训练")
    platform = SimulatedPlatform(task, _snapshots(initial, arrivals), validation,
                                 root / "platform", model_action="Scheduled",
                                 score_rows=outer, train_rounds=train_rounds)
    try:
        records = []
        for number in range(1, 11):
            current_before = (platform._measure(platform.parent_id,
                                                platform.artifacts[platform.parent_id][1],
                                                arrivals[number - 1])
                              if arrivals[number - 1] else None)
            result = platform.run_round(number)
            records.append({"round": number, "new_rows": len(arrivals[number - 1]),
                            "arrival_before": current_before,
                            "selected_artifact_id": result["selected_artifact_id"],
                            "model_calls": len(result["model_call_ids"])})
            print(f"{experiment} {task} {schedule} {mode}: {number}/10", flush=True)
        state = json.loads((platform.saved_state / "zhixun_state.json").read_text(encoding="utf-8"))
        summary = {"experiment": experiment, "task": task, "schedule": schedule,
                   "mode": mode, "outer_rows": len(outer), "initial_rows": len(initial),
                   "available_rows": sum(map(len, arrivals)), "train_rounds": train_rounds,
                   "caps": caps, "records": records, "scores": platform.score_history,
                   "events": state["events"], "gate_ledger": state.get("gate_ledger", []),
                   "role_counts": {role: list(state.get("heldout_roles", {}).values()).count(role)
                                   for role in ("selection", "gate", "unused")},
                   "trained_ids_count": len(state["trained_ids"])}
        root.mkdir(parents=True, exist_ok=True)
        (root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        return summary
    finally:
        for key, value in env_before.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def main() -> None:
    global OUTPUT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=("main", "matched", "robust", "all"), required=True)
    parser.add_argument("--task", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--schedule", choices=("bursty", "skewed"),
                        help="仅用于 robust，指定需要重跑的到达节奏")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    args = parser.parse_args()
    OUTPUT = args.output_root.resolve()
    tasks = ("A", "B", "C") if args.task == "all" else (args.task,)
    experiments = ("main", "matched", "robust") if args.experiment == "all" else (args.experiment,)
    for task in tasks:
        initial, validation, available, outer = load_public(task)
        for experiment in experiments:
            if experiment == "main":
                batches = arrival_batches(task, available, "uniform")
                for mode in MODES:
                    _run(task, experiment, "uniform", mode, initial, validation, batches, outer)
            elif experiment == "matched":
                batches = arrival_batches(task, available, "uniform")
                _run(task, experiment, "same-ids", MODES[0], initial, validation, batches,
                     outer, mask_stable=True)
                _run(task, experiment, "same-ids", MODES[1], initial, validation, batches, outer)
                caps = _caps(task, batches)
                for mode in MODES[1:]:
                    _run(task, experiment, "same-count", mode, initial, validation,
                         batches, outer, caps=caps)
            else:
                for schedule in ((args.schedule,) if args.schedule else ("bursty", "skewed")):
                    batches = arrival_batches(task, available, schedule)
                    for mode in MODES:
                        _run(task, experiment, schedule, mode, initial, validation, batches, outer)


if __name__ == "__main__":
    main()
