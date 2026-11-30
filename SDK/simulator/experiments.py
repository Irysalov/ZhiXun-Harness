"""在模拟平台上比较三种新数据划分，并把原始结果留在 simulator/runs。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform, baseline_fixture_root, verify_local_sources  # noqa: E402
from simulator.run import _rows  # noqa: E402
from simulator.stage_scoring import (drift_stages, freeze_validation_stages,
                                     reference_metric, score_objective, score_task,
                                     stage_gain)  # noqa: E402
from zhixun_sdk.data_roles import assign_stable_roles, assign_structured_roles  # noqa: E402
from zhixun_sdk.system_state import digest  # noqa: E402
from zhixun_sdk.verifier import (MAX_CLASS_F1_DROP, MAX_GROUP_REGRESSION_DROP,
                                MIN_CLASS_GAIN, MIN_REGRESSION_GAIN)  # noqa: E402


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


def _eleven_fold_roles(task: str, stream: list[dict], seed: int) -> dict[str, int]:
    """把公开流稳定分为十一份；B 用时块、C 用整机，避免同设备瞬邻点任意散落。"""
    strata = defaultdict(list)  # A 的来源/类别、B 的轴承、C 的工况分别作为局部分层。
    for row in stream:
        group = _group(task, row)
        key = (group, row["answer"]) if task == "A" else group if task == "B" else group.split(":")[0]
        strata[key].append(row)
    roles = {}  # 样本 ID 到本地评分折号；此表只存在于模拟平台侧。
    for key, rows in strata.items():
        offset = int.from_bytes(_hash(f"{seed}:{key}")[:4], "big") % 11
        if task == "B":
            ordered = sorted(rows, key=lambda row: int(re.search(r"_s(\d+)$", row["id"]).group(1)))
            for index, row in enumerate(ordered):
                roles[row["id"]] = (min(10, index * 11 // len(ordered)) + offset) % 11
        elif task == "C":
            devices = defaultdict(list)
            for row in rows:
                devices[_group(task, row)].append(row["id"])
            for index, device in enumerate(sorted(devices, key=lambda value: _hash(f"{seed}:{value}"))):
                for sample_id in devices[device]:
                    roles[sample_id] = (index + offset) % 11
        else:
            for index, row in enumerate(sorted(rows, key=lambda item: _hash(f"{seed}:{item['id']}"))):
                roles[row["id"]] = (index + offset) % 11
    return roles


def score_group_names(task: str, stream: list[dict]) -> list[str]:
    """列出本地可整组封存的来源、轴承或四工况发动机折。"""
    if task == "C":
        return [f"engine-fold-{index:02d}" for index in range(11)]
    return sorted({_group(task, row) for row in stream})


def load_public(task: str, score_fold: int = 0,
                score_seed: int = 20261123,
                score_split: str = "eleven-fold") -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """按选定口径封存评分组；整组模式的 A/B 不拆来源或轴承。"""
    root = baseline_fixture_root(task)
    baseline_train_rows = _rows(root / "public/train.jsonl")  # 仅用于确认模拟新批与基线已训样本不重叠。
    validation = _rows(root / "public/validation.jsonl")
    stream = _rows(STREAM / task / "round-10.jsonl")
    if score_split not in ("eleven-fold", "task-grouped"):
        raise ValueError("未知封存划分口径")
    group_names = score_group_names(task, stream) if score_split == "task-grouped" else list(range(11))
    if not 0 <= score_fold < len(group_names):
        raise ValueError(f"当前任务的封存组编号必须在 0..{len(group_names) - 1}")
    if score_split == "task-grouped" and task in ("A", "B"):
        chosen_group = group_names[score_fold]  # 整个来源 batch 或整根轴承留在模拟宿主。
        outer = [row for row in stream if _group(task, row) == chosen_group]
        available = [row for row in stream if _group(task, row) != chosen_group]
    else:
        fold_by_id = _eleven_fold_roles(task, stream, score_seed)
        outer = [row for row in stream if fold_by_id[row["id"]] == score_fold]
        available = [row for row in stream if fold_by_id[row["id"]] != score_fold]
    if not outer or not available:
        raise ValueError("独立评分集或可下发数据为空")
    ids = [{row["id"] for row in part} for part in (baseline_train_rows, validation, available, outer)]
    if any(ids[i] & ids[j] for i in range(4) for j in range(i + 1, 4)):
        raise ValueError("公开数据用途发生重叠")
    return baseline_train_rows, validation, available, outer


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


def grouped_arrival_batches(task: str, available: list[dict], score_seed: int,
                            score_fold: int) -> list[list[dict]]:
    """封存组确定后，另行组成十轮；A 尽量整批，B 连续，C 每轮含四工况整机。"""
    if task == "B":
        return arrival_batches(task, available, "uniform")
    if task == "A":
        source_rows = defaultdict(list)  # 来源 batch 到原顺序样本；仅为凑够十轮拆最大的批次。
        for row in available:
            source_rows[_group(task, row)].append(row)
        chunks = [(source, rows) for source, rows in sorted(source_rows.items())]
        while len(chunks) < 10:
            largest = max(range(len(chunks)), key=lambda index: len(chunks[index][1]))
            source, rows = chunks[largest]
            if len(rows) < 2:
                raise ValueError("A 的来源批次不足以组成十轮")
            middle = len(rows) // 2
            chunks[largest:largest + 1] = [(source, rows[:middle]), (source, rows[middle:])]
        if len(chunks) != 10:
            raise ValueError("A 的来源批次已超过十轮，不能保持整批到达")
        return [rows for _, rows in chunks]
    stream = _rows(STREAM / task / "round-10.jsonl")
    fold_by_id = _eleven_fold_roles(task, stream, score_seed)
    batches = [[] for _ in range(11)]  # C 每个 fold 包含四工况的若干完整发动机。
    for row in available:
        batches[fold_by_id[row["id"]]].append(row)
    result = [batch for index, batch in enumerate(batches) if index != score_fold]
    if len(result) != 10 or any({_group(task, row).split(":")[0] for row in batch} !=
                                {"fd001", "fd002", "fd003", "fd004"} for batch in result):
        raise ValueError("C 的十轮下发未覆盖全部四个工况")
    return result


def device_trajectory_batches(task: str, available: list[dict], seed: int,
                              paired_fd: bool = False
                              ) -> tuple[list[list[dict]], list[dict]]:
    """模拟每个非空轮只下发一台 B/C 设备的完整轨迹。

    C 从四个 FD 子集各稳定抽取两台发动机；B 使用至多三根完整轴承。
    未被选中的公开设备留在模拟宿主，不进入 Harness 的累计 train。
    """
    if task not in ("B", "C"):
        raise ValueError("整设备轨迹下发仅适用于 B/C")
    device_rows = defaultdict(list)  # 设备编号到该设备全部公开快照或循环。
    for row in available:
        device_rows[_group(task, row)].append(row)
    if task == "B":
        selected_devices = sorted(device_rows, key=lambda name: _hash(f"{seed}:{name}"))[:3]
        arrival_rounds = (1, 5, 8)
    else:
        subsets = defaultdict(list)  # FD 工况到候选发动机编号，避免只选到单一工况。
        for device in device_rows:
            subsets[device.split(":", 1)[0]].append(device)
        order = ([(subset, position) for subset in sorted(subsets) for position in range(2)]
                 if paired_fd else
                 [(subset, position) for position in range(2) for subset in sorted(subsets)])
        selected_devices = [device for subset, position in order
                            for device in sorted(subsets[subset],
                                                 key=lambda name: _hash(f"{seed}:{name}"))[position:position + 1]]
        arrival_rounds = (1, 2, 4, 5, 7, 8, 9, 10)
    if not selected_devices or len(selected_devices) > len(arrival_rounds):
        raise ValueError("没有可用于整设备下发的完整轨迹")
    arrivals = [[] for _ in range(10)]  # 固定空轮；非空轮恰好一台设备。
    for number, device in zip(arrival_rounds, selected_devices):
        cycle_pattern = r"_s(\d+)$" if task == "B" else r"_c(\d+)$"
        arrivals[number - 1] = sorted(device_rows[device], key=lambda row: int(
            re.search(cycle_pattern, row["id"]).group(1)))
    selected = set(selected_devices)
    undelivered = [row for row in available if _group(task, row) not in selected]
    if len({row["id"] for batch in arrivals for row in batch}) + len(undelivered) != len(available):
        raise ValueError("整设备日程遗漏或重复了公开样本")
    return arrivals, undelivered


def sparse_arrival_batches(task: str, base_batches: list[list[dict]]) -> list[list[dict]]:
    """把完整十批重排为空轮和小批；所有样本只下发一次，次序保持向前。

    第 2、3、6 轮没有新增；第 4、7 轮只到少量样本。C 的小批保留完整发动机，
    B 从每根轴承的当前连续块前端取样，避免打乱单轴承时间顺序。
    """
    if len(base_batches) != 10:
        raise ValueError("稀疏下发必须从十个基础批次构造")

    def small_prefix(rows: list[dict]) -> tuple[list[dict], list[dict]]:
        """拆出当前基础批次的小额到达，余量在下一有数据轮下发。"""
        if task == "C":
            devices = defaultdict(list)
            for row in rows:
                devices[_group(task, row)].append(row)
            smallest = min(devices, key=lambda name: (len(devices[name]), name))
            chosen = {row["id"] for row in devices[smallest]}
            return ([row for row in rows if row["id"] in chosen],
                    [row for row in rows if row["id"] not in chosen])
        if task == "B":
            groups = defaultdict(list)
            for row in rows:
                groups[_group(task, row)].append(row)
            chosen = {row["id"] for group in groups.values()
                      for row in sorted(group, key=lambda item: item["id"])
                      [:max(1, len(group) // 50)]}
            return ([row for row in rows if row["id"] in chosen],
                    [row for row in rows if row["id"] not in chosen])
        count = max(1, len(rows) // 50)
        return rows[:count], rows[count:]

    early_small, early_rest = small_prefix(base_batches[1])
    late_small, late_rest = small_prefix(base_batches[4])
    arrivals = [base_batches[0], [], [], early_small,
                early_rest + base_batches[2] + base_batches[3], [], late_small,
                late_rest + base_batches[5] + base_batches[6],
                base_batches[7] + base_batches[8], base_batches[9]]
    before = {row["id"] for batch in base_batches for row in batch}
    after = [row["id"] for batch in arrivals for row in batch]
    if len(after) != len(before) or set(after) != before:
        raise ValueError("稀疏下发遗漏或重复了样本")
    return arrivals


def b_platform_sparse_batches(available: list[dict]) -> list[list[dict]]:
    """模拟 B 在第 1/5/8 轮分别大量、约十行、约数十行地首次下发。

    仅重排模拟平台可下发的公开新行；同一轴承的快照按编号保持向前。
    真实平台的设备组成未知，此处只检验到达数量失衡对决策的影响。
    """
    if len(available) < 70:
        raise ValueError("B 稀疏日程至少需要七十条可下发新行")
    ordered = sorted(available, key=lambda row: (
        _group("B", row), int(re.search(r"_s(\d+)$", row["id"]).group(1))))
    small_count = min(11, max(8, round(len(ordered) * .02)))  # 第五轮模拟 8~11 行。
    late_count = min(70, max(50, round(len(ordered) * .12)))  # 第八轮模拟约 50~70 行。
    first_end = len(ordered) - small_count - late_count
    arrivals = [[] for _ in range(10)]  # 其余轮只重发此前累计快照，无新行。
    arrivals[0] = ordered[:first_end]
    arrivals[4] = ordered[first_end:first_end + small_count]
    arrivals[7] = ordered[first_end + small_count:]
    return arrivals


def c_platform_sparse_batches(available: list[dict]) -> list[list[dict]]:
    """模拟 C 首轮下发多数完整发动机，随后小批追加且中间有空轮。

    每个 FD 内稳定排序，再把约 70% 的发动机放在首轮；剩余设备分到
    第 4、7、9、10 轮。只在模拟平台侧使用公开 ID，Harness 仍只收到累计行。
    """
    by_fd = defaultdict(list)  # 工况到全部可下发的整台发动机编号。
    by_engine = defaultdict(list)  # 发动机编号到完整循环行。
    for row in available:
        engine = _group("C", row)
        by_engine[engine].append(row)
    for engine in by_engine:
        by_fd[engine.split(":", 1)[0]].append(engine)
    arrivals = [[] for _ in range(10)]
    for fd, engines in sorted(by_fd.items()):
        ranked = sorted(engines, key=lambda key: _hash(f"c-platform-sparse:{key}"))
        for index, engine in enumerate(ranked):
            position = index / len(ranked)
            round_number = (1 if position < .70 else 4 if position < .80 else
                            7 if position < .90 else 9 if position < .95 else 10)
            arrivals[round_number - 1].extend(sorted(by_engine[engine], key=lambda row: int(
                re.search(r"_c(\d+)$", row["id"]).group(1))))
    before = {row["id"] for row in available}
    delivered = [row["id"] for batch in arrivals for row in batch]
    if len(delivered) != len(before) or set(delivered) != before:
        raise ValueError("C 首批集中日程遗漏或重复公开样本")
    return arrivals


def _snapshots(arrivals: list[list[dict]]) -> list[list[dict]]:
    """逐轮累计已下发的新行，不把基线已训旧行放进平台 train。"""
    cumulative = []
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


def _run(task: str, experiment: str, schedule: str, mode: str, baseline_train_rows: list[dict],
         validation: list[dict], arrivals: list[list[dict]], outer: list[dict],
         *, caps: dict[str, int] | None = None, mask_stable: bool = False,
         undelivered_rows: list[dict] | None = None,
         model_action: str = "Scheduled", model_id: str | None = None,
         plan_replay: Path | None = None,
         score_fold: int = 0, score_seed: int = 20261123,
         score_split: str = "eleven-fold", score_group: str | None = None,
         run_started: float | None = None, resume: bool = False,
         device_order: str = "grouped") -> dict:
    """运行十轮；整组封存时在全部决定完成后单独计时评测。"""
    task_started = run_started if run_started is not None else time.perf_counter()
    if mask_stable:
        arrivals = [[row for row in batch if roles[row["id"]] == "train"]
                    for batch in arrivals for roles in [assign_stable_roles(batch)]]
    experiment_root = OUTPUT / experiment  # 每种实验有独立根目录，避免覆盖历史结果。
    if score_split == "task-grouped":
        group_slug = re.sub(r"[^A-Za-z0-9_-]", "-", score_group or "unknown")
        experiment_root = experiment_root / score_split / task / f"holdout-{group_slug}"
    elif score_fold:
        experiment_root /= f"fold-{score_fold}"
    root = (experiment_root / schedule / mode if score_split == "task-grouped" else
            experiment_root / task / schedule / mode)
    if root.exists() and not resume:
        raise FileExistsError(f"实验产物已存在：{root}")
    env_before = {key: os.environ.get(key) for key in ("ZHIXUN_SPLIT_MODE", "ZHIXUN_TRAIN_CAPS")}
    os.environ["ZHIXUN_SPLIT_MODE"] = mode
    if caps is None:
        os.environ.pop("ZHIXUN_TRAIN_CAPS", None)
    else:
        os.environ["ZHIXUN_TRAIN_CAPS"] = json.dumps(caps)
    available_rounds = [number for number, batch in enumerate(arrivals, 1) if batch]
    if experiment == "benchmark" and schedule == "bursty":
        train_rounds = (4, 7, 10)
    elif schedule in ("uniform", "sparse", "b-platform-sparse", "c-platform-sparse", "device-trajectory", "same-ids", "same-count"):
        train_rounds = (2, 5, 8)
    elif schedule == "bursty":
        train_rounds = tuple(available_rounds[:3])
    else:
        train_rounds = tuple(available_rounds[index * (len(available_rounds) - 1) // 4]
                             for index in (1, 2, 3))
    if model_action == "Scheduled" and len(set(train_rounds)) != 3:
        raise ValueError("可下发轮次不足以做三次训练")
    if model_action != "Scheduled":
        train_rounds = ()
    delivered_validation = validation if mode == "fixed-validation" else []  # 默认实验不借用基线旧验证行。
    platform = SimulatedPlatform(task, _snapshots(arrivals), delivered_validation,
                                 root / "platform", model_action=model_action,
                                 score_rows=outer if score_split == "eleven-fold" else None,
                                 train_rounds=train_rounds, model_id=model_id,
                                 resume=resume, plan_replay=plan_replay)
    stage_specs = freeze_validation_stages(task, validation, _group)  # 平台私有的旧 validation 阶段。
    metric_name = "macro_f1" if task == "A" else "rmse"  # 官方各任务主指标。
    baseline_values = [platform._measure("baseline", platform.artifacts["baseline"][1],
                                         stage["rows"])[metric_name] for stage in stage_specs]
    local_drift_events = drift_stages(task, baseline_values)
    stage_records = []  # 阶段结束后用当时选中的模型测评，不用最终模型倒填历史分数。

    def measure_stage(number: int, selected_id: str) -> None:
        """在冻结的 validation 阶段上测量已确认选择，并记录本地参考增益。"""
        stage = next((item for item in stage_specs if item["end_round"] == number), None)
        if stage is None:
            return
        index = stage["stage"] - 1
        baseline = baseline_values[index]
        reference = reference_metric(task, baseline)
        measured = platform._measure(selected_id, platform.artifacts[selected_id][1],
                                     stage["rows"])[metric_name]
        stage_records.append({"stage": stage["stage"], "end_round": number,
                              "row_count": stage["row_count"],
                              "row_ids_sha256": stage["row_ids_sha256"],
                              "selected_artifact_id": selected_id,
                              "baseline_metric": baseline, "reference_metric": reference,
                              "selected_metric": measured,
                              "drift_event": stage["stage"] in local_drift_events,
                              "gain": stage_gain(task, baseline, measured, reference)})

    try:
        optimization_started = time.perf_counter()  # 十轮优化含更新前预测、模型调用、试训与 gate。
        records = []
        for item in platform.audit_summaries:
            number = item["round"]
            parent_id = item["parent_artifact_id"]
            records.append({"round": number, "new_rows": len(arrivals[number - 1]),
                            "arrival_before": platform._measure(parent_id,
                                                               platform.artifacts[parent_id][1],
                                                               arrivals[number - 1]),
                            "selected_artifact_id": item["decision"]["selected_artifact_id"],
                            "model_calls": len(item["model_call_ids"])})
            measure_stage(number, item["decision"]["selected_artifact_id"])
        for number in range(len(records) + 1, 11):
            current_before = (platform._measure(platform.parent_id,
                                                platform.artifacts[platform.parent_id][1],
                                                arrivals[number - 1])
                              if arrivals[number - 1] else None)
            result = platform.run_round(number)
            records.append({"round": number, "new_rows": len(arrivals[number - 1]),
                            "arrival_before": current_before,
                            "selected_artifact_id": result["selected_artifact_id"],
                            "model_calls": len(result["model_call_ids"])})
            measure_stage(number, result["selected_artifact_id"])
            print(f"{experiment} {task} {schedule} {mode}: {number}/10", flush=True)
        optimization_seconds = time.perf_counter() - optimization_started
        final_stage_values = [platform._measure(platform.parent_id,
                                                platform.artifacts[platform.parent_id][1],
                                                stage["rows"])[metric_name]
                              for stage in stage_specs]
        local_stage_score = score_task(task, stage_records, final_stage_values)
        evaluation_seconds = None  # 旧十一折实验沿用原逐轮平台评分，不混写新的分段计时。
        if score_split == "task-grouped":
            evaluation_started = time.perf_counter()
            baseline_metrics = platform._measure("baseline", platform.artifacts["baseline"][1], outer)
            final_metrics = platform._measure(platform.parent_id,
                                              platform.artifacts[platform.parent_id][1], outer)
            platform.score_history = [{"round": 10, "selected_artifact_id": platform.parent_id,
                                       "before": baseline_metrics, "after": final_metrics}]
            evaluation_seconds = time.perf_counter() - evaluation_started
        state = json.loads((platform.saved_state / "zhixun_state.json").read_text(encoding="utf-8"))
        summary = {"experiment": experiment, "task": task, "schedule": schedule,
                   "score_fold": score_fold, "score_split": score_split,
                   "score_group": score_group,
                   "mode": mode, "device_order": device_order, "outer_rows": len(outer),
                   "baseline_train_excluded_rows": len(baseline_train_rows),
                   "available_rows": sum(map(len, arrivals)), "train_rounds": train_rounds,
                   "undelivered_public_rows": len(undelivered_rows or []),
                   "model_action": model_action, "model_name": platform.model_name,
                   "caps": caps, "records": records, "scores": platform.score_history,
                   "validation_stages": stage_records,
                   "final_model_on_old_stages": final_stage_values,
                   "local_stage_score": local_stage_score,
                   "events": state["events"], "gate_ledger": state.get("gate_ledger", []),
                   "role_counts": {role: list(state.get("heldout_roles", {}).values()).count(role)
                                   for role in ("selection", "gate", "unused")},
                   "trained_ids_count": len(state["trained_ids"])}
        root.mkdir(parents=True, exist_ok=True)
        # 这些摘要锁定共同数据和每轮到达顺序；平台评分组只作本地开发评分。
        protocol = {"task": task, "rounds": 10, "schedule": schedule, "split_mode": mode,
                    "device_order": device_order,
                    "model_action": model_action, "model_name": platform.model_name,
                    "cnn_mode": os.environ.get(f"ZHIXUN_{task}_CNN_MODE"),
                    "cnn_ablation": (os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline")
                                     if task == "B" else None),
                    "single_architecture": (os.environ.get(f"ZHIXUN_{task}_SINGLE_ARCHITECTURE",
                                                          "3x8-mean-12") if task in ("B", "C") else None),
                    "c_input_preprocessing": (os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none")
                                              if task == "C" else None),
                    "c_fpt_label_mode": (os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none")
                                         if task == "C" else None),
                    "c_allowed_model_type": os.environ.get("ZHIXUN_C_ALLOWED_MODEL_TYPE") if task == "C" else None,
                    "c_skill_sha256": (hashlib.sha256(Path(os.environ["ZHIXUN_C_SKILL_FILE"]).read_bytes()).hexdigest()
                                       if task == "C" and os.environ.get("ZHIXUN_C_SKILL_FILE") else None),
                    "c_continuity_policy": (os.environ.get("ZHIXUN_C_CONTINUITY_POLICY", "strict")
                                            if task == "C" else None),
                    "cnn_window_length": os.environ.get(f"ZHIXUN_{task}_SEQUENCE_LENGTH"),
                    "cnn_initialization": (os.environ.get(f"ZHIXUN_{task}_CNN_INITIALIZATION", "parent")
                                           if task in ("B", "C") else None),
                    "fixed_normalization_blend": (os.environ.get(f"ZHIXUN_{task}_FIXED_NORMALIZATION_BLEND")
                                                  if task in ("B", "C") else None),
                    "b_epoch_limit": os.environ.get("ZHIXUN_B_MAX_EPOCHS") if task == "B" else None,
                    "b_recent_gate_policy": (os.environ.get("ZHIXUN_B_RECENT_GATE_POLICY", "off")
                                             if task == "B" else None),
                    "training_trigger_policy": os.environ.get("ZHIXUN_TRAIN_TRIGGER_POLICY", "model"),
                    "score_split": score_split, "score_group": score_group,
                    "score_role": "development", "seed": 42,
                    "source_manifest": "platform/source_manifest.json",
                    "trigger_eligible_rounds": list(range(1, 11)),
                    "initial_checkpoint_sha256": "sha256:" + hashlib.sha256(
                        (baseline_fixture_root(task) / "checkpoint.npz").read_bytes()).hexdigest(),
                    "baseline_train_excluded_sha256": digest(baseline_train_rows),
                    "validation_sha256": digest(delivered_validation),
                    "baseline_validation_excluded_sha256": digest(validation),
                    "stage_validation_rule": ("旧 validation 按任务结构冻结为四个互斥阶段；"
                                              "A 按类、B 按轴承时间、C 按 FD 分层整机；"
                                              "阶段结束轮次为 2/5/8/10，阶段行不下发 Harness"),
                    "local_reference_rule": "A 基线 F1 向 1 提高 10%；B/C 基线 RMSE 降低 10%；仅为本地参考目标",
                    "local_drift_rule": "相邻冻结阶段的基线主指标恶化超过 10% 时标记本地漂移事件",
                    "arrival_sha256": [digest(batch) for batch in arrivals],
                    "undelivered_public_rows": len(undelivered_rows or []),
                    "undelivered_public_sha256": digest(undelivered_rows or []),
                    "arrival_rule": ("非空轮仅下发一台设备的完整有序轨迹；其他公开设备不下发"
                                     if schedule == "device-trajectory" else
                                     "按所选模拟日程下发"),
                    "score_sha256": digest(outer), "score_rows": len(outer),
                    "score_fold": score_fold, "score_seed": score_seed,
                    "score_rule": ("A 整来源、B 整根轴承、C 四工况整机分折；十轮结束后才计算封存评分"
                                   if score_split == "task-grouped" else
                                   "模拟平台将公开流分为 11 份，只下发其中 10 份"),
                    "split_rule": ("每次新到的整台设备整体进入训练或 gate；角色跨轮固定；基线旧行不下发"
                                   if mode == "device-isolated" else
                                   "新批按 ID 哈希约 70/30 分为监测训练与共用 gate；下一批比例可由模型调整；基线旧行不下发"
                                   if mode == "stable-three-way" else
                                   "A 按来源和类别分层、B 按轴承时间块留间隔、C 按整台发动机分组；分为训练与共用 gate；"
                                   "角色跨轮固定；基线旧行不下发"),
                    "gate_thresholds": {"A_min_macro_f1_gain": MIN_CLASS_GAIN,
                                        "A_max_class_f1_drop": MAX_CLASS_F1_DROP,
                                        "B_C_min_relative_rmse_gain": MIN_REGRESSION_GAIN,
                                        "B_C_min_group_macro_gain": MIN_REGRESSION_GAIN,
                                        "B_C_max_group_rmse_drop": MAX_GROUP_REGRESSION_DROP},
                    "training_policy": "大模型最多逐次提出 3 个候选；每次从同一父检查点续训；默认 AdamW",
                    "gate_policy": ("新数据共用 gate 评估每个候选并可反馈下一次尝试；整组封存评分仅在十轮后计算"
                                    if score_split == "task-grouped" else
                                    "新数据共用 gate 评估每个候选并可反馈下一次尝试；平台封存折每轮结算后由模拟宿主评分，不经 SDK 返回 Harness")}
        (root / "protocol.json").write_text(
            json.dumps(protocol, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if score_split == "task-grouped":
            total_seconds = time.perf_counter() - task_started
            summary["timing_seconds"] = {
                "ten_round_optimization": round(optimization_seconds, 3),
                "heldout_evaluation": round(evaluation_seconds, 3),
                "preparation_and_reporting": round(max(0, total_seconds - optimization_seconds - evaluation_seconds), 3),
                "total": round(total_seconds, 3)}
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
    parser.add_argument("--experiment", choices=("benchmark", "main", "matched", "robust", "all"), required=True)
    parser.add_argument("--task", choices=("A", "B", "C", "all"), default="all")
    parser.add_argument("--schedule", choices=("uniform", "sparse", "b-platform-sparse", "c-platform-sparse",
                                               "device-trajectory", "bursty", "skewed"),
                        help="benchmark 可选 device-trajectory：B/C 非空轮各下发一台完整设备")
    parser.add_argument("--device-order", choices=("grouped", "paired"), default="grouped",
                        help="C 整机下发实验：按 FD 成对下发第一台训练、第二台 gate")
    parser.add_argument("--model-action", choices=("Rule", "Scheduled", "Train", "PyTRiO", "Replay"), default="Rule",
                        help="benchmark 使用固定规则、预定训练轮次或真实模型；其余旧实验仍用预定轮次")
    parser.add_argument("--model-id", choices=("Qwen/Qwen3.5-4B", "Qwen/Qwen3.8-27B"),
                        help="benchmark 的 PyTRiO 模型 ID")
    parser.add_argument("--plan-replay", type=Path,
                        help="benchmark 固定方案对照：只包含此前 4B 训练参数的 JSON 文件")
    parser.add_argument("--score-split", choices=("eleven-fold", "task-grouped"),
                        default="eleven-fold", help="本地封存口径；整组模式 A 留来源、B 留轴承、C 留整机")
    parser.add_argument("--score-fold", type=int, choices=range(11),
                        help="指定封存组编号；整组模式 A 为 0..7、B 为 0..2、C 为 0..10")
    parser.add_argument("--score-seed", type=int, default=20261123,
                        help="分折和默认随机抽签的复现种子")
    parser.add_argument("--split-mode", choices=("stable-three-way", "structure-aware", "device-isolated"),
                        default="stable-three-way", help="benchmark 的新批用途划分方式")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", help="从已确认轮次续跑未完成的实验")
    parser.add_argument("--expected-sdk-root", type=Path,
                        help="当前工作区的 SDK 目录；启动了另一份项目时立即报错")
    parser.add_argument("--cpu-core-seconds", type=float,
                        help="三任务整场 CPU 核秒；不填时不计算资源排名分")
    parser.add_argument("--settled-tokens", type=int,
                        help="三任务整场已结算 Token；与 CPU 核秒同时提供")
    parser.add_argument("--competitor-efficiencies", type=float, nargs="*",
                        help="同一冻结批次其他队伍各自最高的原始效率；缺失时不计算资源排名分")
    args = parser.parse_args()
    if args.model_id and (args.experiment != "benchmark" or args.model_action != "PyTRiO"):
        parser.error("--model-id 只用于 benchmark 的 PyTRiO 模式")
    if (args.model_action == "Replay") != (args.plan_replay is not None):
        parser.error("Replay 模式必须且只能同时提供 --plan-replay")
    if args.schedule == "uniform" and args.experiment == "robust":
        parser.error("robust 只比较集中或偏斜下发")
    if args.schedule == "sparse" and args.experiment != "benchmark":
        parser.error("稀疏下发只用于 benchmark")
    if args.schedule == "b-platform-sparse" and (args.experiment != "benchmark" or args.task != "B"):
        parser.error("B 平台稀疏下发只用于 B 的 benchmark")
    if args.schedule == "c-platform-sparse" and (args.experiment != "benchmark" or args.task != "C"):
        parser.error("C 首批集中下发只用于 C 的 benchmark")
    if args.schedule == "device-trajectory" and (args.experiment != "benchmark" or
            args.task not in ("B", "C") or args.score_split != "task-grouped" or
            args.split_mode not in ("structure-aware", "device-isolated") or
            args.model_action == "Scheduled"):
        parser.error("整设备下发仅用于 B/C 的 benchmark + task-grouped + 结构隔离对照")
    if args.device_order == "paired" and (args.task != "C" or args.schedule != "device-trajectory"):
        parser.error("成对工况下发只适用于 C 的整设备日程")
    if args.score_fold is not None and args.experiment != "benchmark":
        parser.error("--score-fold 只用于 benchmark")
    if args.score_split != "eleven-fold" and args.experiment != "benchmark":
        parser.error("--score-split 只用于 benchmark")
    if args.score_split == "task-grouped" and args.schedule not in (
            None, "uniform", "sparse", "b-platform-sparse", "c-platform-sparse", "device-trajectory"):
        parser.error("整组封存实验使用 uniform、sparse、b-platform-sparse 或 device-trajectory")
    if (args.cpu_core_seconds is None) != (args.settled_tokens is None):
        parser.error("CPU 核秒与已结算 Token 须同时提供")
    if args.cpu_core_seconds is not None and (args.cpu_core_seconds < 0 or args.settled_tokens < 0):
        parser.error("资源成本不能为负")
    if args.competitor_efficiencies is not None and any(value < 0 for value in args.competitor_efficiencies):
        parser.error("同行原始效率不能为负")
    if (args.cpu_core_seconds is not None or args.competitor_efficiencies is not None) and (
            args.experiment != "benchmark" or args.task != "all"):
        parser.error("整场资源评分只用于三任务 benchmark")
    if args.score_split == "task-grouped" and args.resume:
        parser.error("整组封存计时实验须从第一轮连续运行；重新试验请换空输出目录")
    if args.split_mode != "stable-three-way" and args.experiment != "benchmark":
        parser.error("--split-mode 只用于 benchmark")
    module_paths = verify_local_sources(args.expected_sdk_root)
    print(f"当前 SDK：{SDK_ROOT.resolve()}；选手入口：{module_paths['contest_submission']}", flush=True)
    OUTPUT = args.output_root.resolve()
    tasks = ("A", "B", "C") if args.task == "all" else (args.task,)
    experiments = ("main", "matched", "robust") if args.experiment == "all" else (args.experiment,)
    task_summaries = []  # 三任务完成后才能按官方规则等权合成客观分。
    for task in tasks:
        task_started = time.perf_counter()  # 总耗时从本任务读取公开数据前开始。
        score_groups = (score_group_names(task, _rows(STREAM / task / "round-10.jsonl"))
                        if args.score_split == "task-grouped" else list(range(11)))
        selected_fold = (args.score_fold if args.score_fold is not None else
                         random.Random(f"{args.score_seed}:{task}:task-grouped").randrange(len(score_groups))
                         if args.score_split == "task-grouped" else
                         random.Random(args.score_seed).randrange(11))
        if not 0 <= selected_fold < len(score_groups):
            parser.error(f"{task} 的封存组编号必须在 0..{len(score_groups) - 1}")
        score_group = str(score_groups[selected_fold]) if args.score_split == "task-grouped" else None
        if args.score_split == "task-grouped":
            print(f"{task} 封存组：{score_group}；编号 {selected_fold}", flush=True)
        baseline_train_rows, validation, available, outer = load_public(task, selected_fold,
                                                                       args.score_seed, args.score_split)
        for experiment in experiments:
            if experiment == "benchmark":
                schedule = args.schedule or "uniform"
                undelivered = []  # 本地公开流中没有选入十轮的设备，不可进入训练或门控。
                if schedule == "device-trajectory":
                    batches, undelivered = device_trajectory_batches(
                        task, available, args.score_seed, paired_fd=args.device_order == "paired")
                elif schedule == "b-platform-sparse":
                    batches = b_platform_sparse_batches(available)
                elif schedule == "c-platform-sparse":
                    batches = c_platform_sparse_batches(available)
                else:
                    base_batches = (grouped_arrival_batches(task, available, args.score_seed, selected_fold)
                                    if args.score_split == "task-grouped" else
                                    arrival_batches(task, available, "uniform" if schedule == "sparse" else schedule))
                    batches = sparse_arrival_batches(task, base_batches) if schedule == "sparse" else base_batches
                task_summaries.append(_run(task, experiment, schedule, args.split_mode,
                                           baseline_train_rows, validation, batches, outer,
                                           undelivered_rows=undelivered,
                                           model_action=args.model_action, model_id=args.model_id,
                                           plan_replay=args.plan_replay,
                                           score_fold=selected_fold, score_seed=args.score_seed,
                                           score_split=args.score_split, score_group=score_group,
                                           run_started=task_started, resume=args.resume,
                                           device_order=args.device_order))
            elif experiment == "main":
                batches = arrival_batches(task, available, "uniform")
                for mode in MODES:
                    _run(task, experiment, "uniform", mode, baseline_train_rows, validation, batches, outer)
            elif experiment == "matched":
                batches = arrival_batches(task, available, "uniform")
                _run(task, experiment, "same-ids", MODES[0], baseline_train_rows, validation, batches,
                     outer, mask_stable=True)
                _run(task, experiment, "same-ids", MODES[1], baseline_train_rows, validation, batches, outer)
                caps = _caps(task, batches)
                for mode in MODES[1:]:
                    _run(task, experiment, "same-count", mode, baseline_train_rows, validation,
                         batches, outer, caps=caps)
            else:
                for schedule in ((args.schedule,) if args.schedule else ("bursty", "skewed")):
                    batches = arrival_batches(task, available, schedule)
                    for mode in MODES:
                        _run(task, experiment, schedule, mode, baseline_train_rows, validation, batches, outer)
    if args.experiment == "benchmark" and len(task_summaries) == 3:
        combined = score_objective(
            [item["local_stage_score"] for item in task_summaries],
            cpu_core_seconds=args.cpu_core_seconds, settled_tokens=args.settled_tokens or 0,
            released_labels=sum(item["available_rows"] for item in task_summaries),
            competitor_efficiencies=args.competitor_efficiencies)
        combined.update(reference_kind="local_proxy", drift_events_kind="baseline_stage_proxy",
                        cpu_and_tokens_kind="user_supplied" if args.cpu_core_seconds is not None else "unavailable")
        score_path = OUTPUT / "benchmark" / "objective-score.json"
        score_path.parent.mkdir(parents=True, exist_ok=True)
        score_path.write_text(json.dumps(combined, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(f"三任务本地阶段评分：{score_path}", flush=True)


if __name__ == "__main__":
    main()
