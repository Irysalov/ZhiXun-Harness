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
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.2"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform, baseline_fixture_root, verify_local_sources  # noqa: E402
from simulator.run import _rows  # noqa: E402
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
         model_action: str = "Scheduled", model_id: str | None = None,
         plan_replay: Path | None = None,
         score_fold: int = 0, score_seed: int = 20261123,
         score_split: str = "eleven-fold", score_group: str | None = None,
         run_started: float | None = None, resume: bool = False) -> dict:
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
    elif schedule in ("uniform", "same-ids", "same-count"):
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
            print(f"{experiment} {task} {schedule} {mode}: {number}/10", flush=True)
        optimization_seconds = time.perf_counter() - optimization_started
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
                   "mode": mode, "outer_rows": len(outer),
                   "baseline_train_excluded_rows": len(baseline_train_rows),
                   "available_rows": sum(map(len, arrivals)), "train_rounds": train_rounds,
                   "model_action": model_action, "model_name": platform.model_name,
                   "caps": caps, "records": records, "scores": platform.score_history,
                   "events": state["events"], "gate_ledger": state.get("gate_ledger", []),
                   "role_counts": {role: list(state.get("heldout_roles", {}).values()).count(role)
                                   for role in ("selection", "gate", "unused")},
                   "trained_ids_count": len(state["trained_ids"])}
        root.mkdir(parents=True, exist_ok=True)
        # 这些摘要锁定共同数据和每轮到达顺序；平台评分组只作本地开发评分。
        protocol = {"task": task, "rounds": 10, "schedule": schedule, "split_mode": mode,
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
                    "c_continuity_policy": (os.environ.get("ZHIXUN_C_CONTINUITY_POLICY", "strict")
                                            if task == "C" else None),
                    "cnn_window_length": os.environ.get(f"ZHIXUN_{task}_SEQUENCE_LENGTH"),
                    "cnn_initialization": (os.environ.get(f"ZHIXUN_{task}_CNN_INITIALIZATION", "parent")
                                           if task in ("B", "C") else None),
                    "fixed_normalization_blend": (os.environ.get(f"ZHIXUN_{task}_FIXED_NORMALIZATION_BLEND")
                                                  if task in ("B", "C") else None),
                    "b_epoch_limit": os.environ.get("ZHIXUN_B_MAX_EPOCHS") if task == "B" else None,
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
                    "arrival_sha256": [digest(batch) for batch in arrivals],
                    "score_sha256": digest(outer), "score_rows": len(outer),
                    "score_fold": score_fold, "score_seed": score_seed,
                    "score_rule": ("A 整来源、B 整根轴承、C 四工况整机分折；十轮结束后才计算封存评分"
                                   if score_split == "task-grouped" else
                                   "模拟平台将公开流分为 11 份，只下发其中 10 份"),
                    "split_rule": ("新批按 ID 哈希约 70/30 分为监测训练与共用 gate；下一批比例可由模型调整；基线旧行不下发"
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
    parser.add_argument("--schedule", choices=("uniform", "bursty", "skewed"),
                        help="benchmark 默认均匀下发；robust 默认复测集中和来源偏斜")
    parser.add_argument("--model-action", choices=("Rule", "Scheduled", "PyTRiO", "Replay"), default="Rule",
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
    parser.add_argument("--split-mode", choices=("stable-three-way", "structure-aware"),
                        default="stable-three-way", help="benchmark 的新批用途划分方式")
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--resume", action="store_true", help="从已确认轮次续跑未完成的实验")
    parser.add_argument("--expected-sdk-root", type=Path,
                        help="当前工作区的 SDK 目录；启动了另一份项目时立即报错")
    args = parser.parse_args()
    if args.model_id and (args.experiment != "benchmark" or args.model_action != "PyTRiO"):
        parser.error("--model-id 只用于 benchmark 的 PyTRiO 模式")
    if (args.model_action == "Replay") != (args.plan_replay is not None):
        parser.error("Replay 模式必须且只能同时提供 --plan-replay")
    if args.schedule == "uniform" and args.experiment == "robust":
        parser.error("robust 只比较集中或偏斜下发")
    if args.score_fold is not None and args.experiment != "benchmark":
        parser.error("--score-fold 只用于 benchmark")
    if args.score_split != "eleven-fold" and args.experiment != "benchmark":
        parser.error("--score-split 只用于 benchmark")
    if args.score_split == "task-grouped" and args.schedule not in (None, "uniform"):
        parser.error("整组封存实验使用 --schedule uniform")
    if args.score_split == "task-grouped" and args.resume:
        parser.error("整组封存计时实验须从第一轮连续运行；重新试验请换空输出目录")
    if args.split_mode != "stable-three-way" and args.experiment != "benchmark":
        parser.error("--split-mode 只用于 benchmark")
    module_paths = verify_local_sources(args.expected_sdk_root)
    print(f"当前 SDK：{SDK_ROOT.resolve()}；选手入口：{module_paths['contest_submission']}", flush=True)
    OUTPUT = args.output_root.resolve()
    tasks = ("A", "B", "C") if args.task == "all" else (args.task,)
    experiments = ("main", "matched", "robust") if args.experiment == "all" else (args.experiment,)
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
                batches = (grouped_arrival_batches(task, available, args.score_seed, selected_fold)
                           if args.score_split == "task-grouped" else
                           arrival_batches(task, available, schedule))
                _run(task, experiment, schedule, args.split_mode, baseline_train_rows, validation,
                     batches, outer, model_action=args.model_action, model_id=args.model_id,
                     plan_replay=args.plan_replay,
                     score_fold=selected_fold, score_seed=args.score_seed,
                     score_split=args.score_split, score_group=score_group,
                     run_started=task_started, resume=args.resume)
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


if __name__ == "__main__":
    main()
