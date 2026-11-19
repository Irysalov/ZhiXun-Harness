"""审计 SDK 公开投影、比较累计批次，并维护跨轮原生状态。"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path

from .industrial import original_modules


STATE_FILE = "zhixun_state.json"


def digest(value) -> str:
    """用稳定 JSON 编码计算身份，避免字典键顺序造成假变化。"""
    raw = json.dumps(value, sort_keys=True, ensure_ascii=False,
                     separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def read_state(rnd) -> dict:
    """从 SDK 只读状态挂载读取上轮事实；首轮建立空状态。"""
    path = Path(rnd.state_path) / STATE_FILE if rnd.state_path else None
    if path is None or not path.is_file():
        if rnd.round_index != 1:
            raise ValueError("非首轮缺少上一轮状态")
        return {"version": 1, "dataset_key": rnd.dataset_key, "last_round": 0,
                "expected_parent_sha256": rnd.parent.checkpoint_sha256,
                "seen": {}, "historical_ids": [], "trained_ids": [], "first_seen": {},
                "validation_sha256": None, "events": []}
    state = json.loads(path.read_text(encoding="utf-8"))
    if (state.get("version") != 1 or state.get("dataset_key") != rnd.dataset_key or
            state.get("last_round") != rnd.round_index - 1 or
            state.get("expected_parent_sha256") != rnd.parent.checkpoint_sha256 or
            not isinstance(state.get("seen"), dict) or
            not isinstance(state.get("historical_ids"), list) or
            not isinstance(state.get("trained_ids"), list) or
            not isinstance(state.get("first_seen"), dict) or
            not isinstance(state.get("events"), list)):
        raise ValueError("状态轮次、任务或父检查点与 SDK 本轮不一致")
    return state


def audit_rows(rows, task_id: str, profile: dict, expected_paths: list[str], role: str) -> list[dict]:
    """只保留 SDK 授权字段，并拒绝重复 ID、坏标签或特征变形。"""
    _, data = original_modules(task_id)
    seen = set()
    result = []
    for row in rows:
        if not isinstance(row, dict) or not {"id", "inputs", "answer"} <= row.keys():
            raise ValueError(f"{role} 样本缺少固定字段")
        identity = row["id"]
        if not isinstance(identity, str) or not identity or identity in seen:
            raise ValueError(f"{role} 样本 ID 重复或为空")
        if not isinstance(row["inputs"], dict):
            raise ValueError(f"{role} 输入不是对象")
        paths, _ = data.flatten(row["inputs"])
        if paths != expected_paths:
            raise ValueError(f"{role} 特征与父模型不匹配")
        answer = row["answer"]
        if task_id == "A":
            if answer not in profile["classes"]:
                raise ValueError(f"{role} 出现未知气体类别")
        elif (isinstance(answer, bool) or not isinstance(answer, (int, float)) or
              not math.isfinite(answer) or answer < 0):
            raise ValueError(f"{role} RUL 标签非法")
        seen.add(identity)
        result.append({"id": identity, "inputs": row["inputs"], "answer": answer})
    if not result:
        raise ValueError(f"{role} 数据为空")
    return result


def receive_public(rnd, state: dict, profile: dict, parent_model) -> tuple[list[dict], list[dict], list[dict], list[dict]]:
    """读取当前训练/验证投影，找出首次出现的新行和父模型未训行。"""
    paths = parent_model.meta["paths"]
    train = audit_rows(rnd.data.training_rows(), rnd.dataset_key, profile, paths, "train")
    validation = audit_rows(rnd.data.validation_rows(), rnd.dataset_key, profile, paths, "validation")
    train_ids = {row["id"] for row in train}
    if train_ids & {row["id"] for row in validation}:
        raise ValueError("公开训练与验证 ID 重叠")
    current = {row["id"]: digest(row) for row in train}
    before = state["seen"]
    if any(identity not in current or current[identity] != row_sha
           for identity, row_sha in before.items()):
        raise ValueError("累计训练投影删除或修改了已下发样本")
    validation_sha = digest(validation)
    if state["validation_sha256"] not in (None, validation_sha):
        raise ValueError("公开验证投影在轮次间发生变化")
    state["validation_sha256"] = validation_sha
    new_rows = [row for row in train if row["id"] not in before]
    historical = set(state["historical_ids"])
    trained = set(state["trained_ids"])
    if historical - train_ids or trained - historical:
        raise ValueError("已训历史或活跃父模型训练池不在当前累计投影中")
    pending = [row for row in train if row["id"] not in historical]
    for row in new_rows:
        state["first_seen"][row["id"]] = rnd.round_index
    state["seen"] = current
    return train, validation, new_rows, pending


def split_validation(validation: list[dict], task_id: str, classes: list[str]):
    """固定划分 selection 与本地开发 gate；不依赖 SDK 未承诺的 meta。"""
    if task_id == "A":
        groups = defaultdict(list)
        for row in validation:
            groups[row["answer"]].append(row)
        if set(groups) != set(classes) or min(map(len, groups.values())) < 2:
            raise ValueError("A 验证集无法在每类保留 selection 和 gate")
        selected = set()
        for label in classes:
            ranked = sorted(groups[label], key=lambda row: hashlib.sha256(row["id"].encode()).digest())
            selected.update(row["id"] for row in ranked[:len(ranked) // 2])
    else:
        if len(validation) < 4:
            raise ValueError("B/C 验证集不足以拆成两份")
        ranked = sorted(validation, key=lambda row: hashlib.sha256(row["id"].encode()).digest())
        selected = {row["id"] for row in ranked[:len(ranked) // 2]}
    selection = [row for row in validation if row["id"] in selected]
    gate = [row for row in validation if row["id"] not in selected]
    return selection, gate


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """将本轮实际训练或筛选行写到可写工作区，原投影不修改。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n")


def save_state(rnd, state: dict, work_dir: Path) -> None:
    """复制只读状态、写新版本，再通过 SDK 保存；不向 /state 写文件。"""
    target = rnd.state_workspace(work_dir / "state")
    (target / STATE_FILE).write_text(json.dumps(state, ensure_ascii=False, sort_keys=True,
                                               separators=(",", ":"), allow_nan=False) + "\n",
                                     encoding="utf-8")
    rnd.save_state(target)
