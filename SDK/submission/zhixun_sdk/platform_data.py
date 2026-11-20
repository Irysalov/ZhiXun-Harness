"""审核平台公开投影，识别累计下发中的新样本，并写入本轮数据文件。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path

from .industrial import original_modules
from .system_state import digest


@dataclass(frozen=True)
class PublicData:
    """已审核的本轮数据；四个字段分别表示累计训练、公开验证、首次到达和未进入已采纳历史的样本。"""

    training_rows: list[dict]  # 平台本轮重发的全部累计训练行，尚未按用途留出。
    validation_rows: list[dict]  # 平台本轮公开的验证投影，可能逐轮变化。
    newly_arrived_rows: list[dict]  # 相对上轮首次出现的行，用于更新前监测。
    pending_training_rows: list[dict]  # 未进入已采纳训练历史的行，供后续训练池选取。


def audit_rows(rows, task_id: str, task_config: dict,
               expected_paths: list[str], role: str) -> list[dict]:
    """只保留 SDK 授权字段，并拒绝重复 ID、坏标签或特征变形。"""
    _, data_module = original_modules(task_id)
    seen_ids = set()
    audited_rows = []
    for row in rows:
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= row.keys():
            raise ValueError(f"{role} 样本缺少固定字段")
        sample_id = row["id"]
        if not isinstance(sample_id, str) or not sample_id or sample_id in seen_ids:
            raise ValueError(f"{role} 样本 ID 重复或为空")
        if not isinstance(row["inputs"], dict):
            raise ValueError(f"{role} 输入不是对象")
        feature_paths, _ = data_module.flatten(row["inputs"])
        if feature_paths != expected_paths:
            raise ValueError(f"{role} 特征与父模型不匹配")
        answer = row["answer"]
        if task_id == "A":
            if answer not in task_config["classes"]:
                raise ValueError(f"{role} 出现未知气体类别")
        elif (isinstance(answer, bool) or not isinstance(answer, (int, float)) or
              not math.isfinite(answer) or answer < 0):
            raise ValueError(f"{role} RUL 标签非法")
        seen_ids.add(sample_id)
        audited_rows.append({"id": sample_id, "inputs": row["inputs"], "answer": answer})
    if not audited_rows:
        raise ValueError(f"{role} 数据为空")
    return audited_rows


def receive_public(rnd, state: dict, task_config: dict, parent_model) -> PublicData:
    """审核 SDK 当前累计投影并计算新增与待训样本。

    ``state`` 保存上轮样本摘要；``task_config`` 和 ``parent_model`` 限定合法标签与特征。
    返回 ``PublicData``，并在状态中更新首次出现轮次和已见样本摘要。
    """
    expected_paths = parent_model.meta["paths"]
    training_rows = audit_rows(rnd.data.training_rows(), rnd.dataset_key,
                               task_config, expected_paths, "train")
    validation_rows = audit_rows(rnd.data.validation_rows(), rnd.dataset_key,
                                 task_config, expected_paths, "validation")
    training_ids = {row["id"] for row in training_rows}
    if training_ids & {row["id"] for row in validation_rows}:
        raise ValueError("公开训练与验证 ID 重叠")
    current_hashes = {row["id"]: digest(row) for row in training_rows}
    previous_hashes = state["seen"]
    if any(sample_id not in current_hashes or current_hashes[sample_id] != row_hash
           for sample_id, row_hash in previous_hashes.items()):
        raise ValueError("累计训练投影删除或修改了已下发样本")
    state["validation_sha256"] = digest(validation_rows)
    newly_arrived_rows = [row for row in training_rows if row["id"] not in previous_hashes]
    historical_ids = set(state["historical_ids"])
    parent_trained_ids = set(state["trained_ids"])
    if historical_ids - training_ids or parent_trained_ids - historical_ids:
        raise ValueError("已训历史或活跃父模型训练池不在当前累计投影中")
    pending_training_rows = [row for row in training_rows if row["id"] not in historical_ids]
    for row in newly_arrived_rows:
        state["first_seen"][row["id"]] = rnd.round_index
    state["seen"] = current_hashes
    return PublicData(training_rows, validation_rows, newly_arrived_rows, pending_training_rows)


def split_validation(validation_rows: list[dict], task_id: str,
                     classes: list[str]) -> tuple[list[dict], list[dict]]:
    """按稳定 ID 把公开 validation 分为 selection 和开发 gate。"""
    if task_id == "A":
        by_class = defaultdict(list)
        for row in validation_rows:
            by_class[row["answer"]].append(row)
        if set(by_class) != set(classes) or min(map(len, by_class.values())) < 2:
            raise ValueError("A 验证集无法在每类保留 selection 和 gate")
        selection_ids = set()
        for label in classes:
            ranked_rows = sorted(by_class[label], key=lambda row: hashlib.sha256(row["id"].encode()).digest())
            selection_ids.update(row["id"] for row in ranked_rows[:len(ranked_rows) // 2])
    else:
        if len(validation_rows) < 4:
            raise ValueError("B/C 验证集不足以拆成两份")
        ranked_rows = sorted(validation_rows, key=lambda row: hashlib.sha256(row["id"].encode()).digest())
        selection_ids = {row["id"] for row in ranked_rows[:len(ranked_rows) // 2]}
    selection_rows = [row for row in validation_rows if row["id"] in selection_ids]
    gate_rows = [row for row in validation_rows if row["id"] not in selection_ids]
    return selection_rows, gate_rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """在本轮可写工作区生成训练或 selection 文件，不修改平台投影。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")
