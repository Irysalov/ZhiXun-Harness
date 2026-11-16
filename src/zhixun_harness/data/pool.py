"""从初始训练集与本轮合法累计快照构造去重、可追溯的训练池。"""

import json
import hashlib
import math
from collections import defaultdict, deque
from pathlib import Path

from zhixun_harness.common import digest_file, digest_json, read_json, write_once
from zhixun_harness.data.audit import _feature_paths, group_key, read_public


HISTORY_MODES = ("full", "sampled", "sampled-half")


def select_history_rows(spec, history_rows, initial_rows, pending_count, mode):
    """从完整合法旧历史中选择本轮回放行，不修改历史本身。

    A 按来源批次、类别及批内时间分层；B/C 按设备及已可见时间进度
    分层。先保证每段最低覆盖，再按设备轮流补足至旧行目标量。哈希只
    使用样本 ID，重跑时不会因随机数状态改变抽样结果。
    """
    if mode not in HISTORY_MODES or type(pending_count) is not int or pending_count < 0:
        raise ValueError("invalid history replay mode or pending count")
    if len({row["id"] for row in history_rows}) != len(history_rows):
        raise ValueError("legal history contains duplicate IDs")
    if mode == "full":
        selected = history_rows
        floor = len(history_rows)
    else:
        task = spec["task_id"]
        bins, per_bin = (4, 2) if task == "A" else (10, 3) if task == "B" else (10, 2)
        grouped = defaultdict(list)
        for row in history_rows:
            key = group_key(row, task)
            if task == "A":
                key += f":class:{row['answer']}"
            grouped[key].append(row)
        initial_ids = {row["id"] for row in initial_rows}
        guaranteed = set(initial_ids if task == "A" else ())
        remaining = {}
        for key, rows in grouped.items():
            field = "source_index" if task == "A" else "snapshot" if task == "B" else "cycle"
            if any(type(row["meta"].get(field)) is not int for row in rows):
                raise ValueError(f"history replay requires integer {field}")
            ordered = sorted(rows, key=lambda row: (row["meta"][field], row["id"]))
            segments = defaultdict(list)
            for index, row in enumerate(ordered):
                segments[index * bins // len(ordered)].append(row)
            for segment in segments.values():
                ranked = sorted(segment, key=lambda row: hashlib.sha256(row["id"].encode()).digest())
                guaranteed.update(row["id"] for row in ranked[:per_bin])
            remaining[key] = deque(sorted((row for row in rows if row["id"] not in guaranteed),
                                          key=lambda row: hashlib.sha256(row["id"].encode()).digest()))
        floor = len(guaranteed)
        fraction_floor = math.ceil(len(history_rows) * 0.5) if mode == "sampled-half" else 0
        target = min(len(history_rows), max(floor, 2 * pending_count, fraction_floor))
        chosen = set(guaranteed)
        while len(chosen) < target:
            progress = False
            for key in sorted(remaining):
                if not remaining[key]:
                    continue
                chosen.add(remaining[key].popleft()["id"])
                progress = True
                if len(chosen) == target:
                    break
            if not progress:
                raise ValueError("history replay could not satisfy its target")
        selected = [row for row in history_rows if row["id"] in chosen]
    return selected, {"history_mode": mode, "eligible_old_rows": len(history_rows),
                      "selected_old_rows": len(selected), "minimum_old_rows": floor,
                      "selected_old_ids_sha256": digest_json([row["id"] for row in selected])}


def select_warning_rows(state, experience, spec, available_rows, new_rows,
                        round_ids, current_round_id, parent_sha):
    """用已结算警告批次的新增 ID 圈定当前父模型尚未训练过的样本。

    历史快照和事实事件均按状态中的 SHA 复核；只从本轮已获准的
    ``available_rows`` 取行，因此历史 gate/selection ID 不会混入训练。
    """
    if not round_ids or round_ids[-1] != current_round_id or len(round_ids) != len(set(round_ids)):
        raise ValueError("warning round list is invalid")
    history = {item["round_id"]: item for item in experience["history"]}
    available = {row["id"]: row for row in available_rows}
    selected = set()
    counts = {}
    for round_id in round_ids:
        if round_id == current_round_id:
            ids = {row["id"] for row in new_rows}
        else:
            item = history.get(round_id)
            if (item is None or item.get("reference_checkpoint_sha256") != parent_sha or
                    not any(signal.get("level") in ("warning", "drift")
                            for signal in (item.get("warnings") or {}).values())):
                raise ValueError("selected history is not a warning from the active parent")
            committed = state["rounds"][round_id]
            run_dir = Path(committed["run_dir"])
            event_path = run_dir / "event.json"
            if digest_file(event_path) != committed["event_sha256"]:
                raise ValueError("selected warning event changed")
            event = read_json(event_path)
            snapshot_path = run_dir / "snapshot.json"
            if (event.get("task_id") != spec["task_id"] or
                    event.get("parent_checkpoint_sha256") != parent_sha or
                    digest_file(snapshot_path) != event.get("snapshot_manifest_sha256")):
                raise ValueError("selected warning snapshot changed or belongs to another parent")
            snapshot = read_json(snapshot_path)
            if snapshot.get("task_id") != spec["task_id"]:
                raise ValueError("selected warning snapshot belongs to another task")
            ids = set(snapshot["new_ids"])
        present = ids & available.keys()
        counts[round_id] = len(present)
        selected.update(present)
    if not {row["id"] for row in new_rows} <= selected:
        raise ValueError("current warning batch is missing from training selection")
    rows = [row for row in available_rows if row["id"] in selected]
    return rows, {"warning_round_ids": round_ids, "per_round_rows": counts,
                  "selected_new_rows": len(rows),
                  "selected_new_ids_sha256": digest_json([row["id"] for row in rows])}


def build_pool(spec, snapshot_rows, reserved_rows, output_path, *, base_rows=None,
               preserve_initial=True):
    """合并本轮选中的合法旧行与新行，拒绝内容冲突和验证组泄漏。"""
    source = spec["package_root"] / "public/train.jsonl"
    initial, _, _, paths = read_public(source, spec)
    base_rows = initial if base_rows is None else base_rows
    by_id = {row["id"]: row for row in base_rows}
    initial_by_id = {row["id"]: row for row in initial}
    if len(by_id) != len(base_rows) or any(
            row_id in initial_by_id and digest_json(initial_by_id[row_id]) != digest_json(row)
            for row_id, row in by_id.items()) or (preserve_initial and
            not initial_by_id.keys() <= by_id.keys()):
        raise ValueError("parent training pool does not preserve initial samples")
    reserved_ids = {row["id"] for row in reserved_rows}
    reserved_groups = {group_key(row, spec["task_id"]) for row in reserved_rows}
    added = []
    for row in snapshot_rows:
        prior = by_id.get(row["id"])
        if prior is not None:
            if digest_json(prior) != digest_json(row):
                raise ValueError("cumulative row conflicts with initial training sample")
            continue
        by_id[row["id"]] = row
        added.append(row["id"])
    rows = list(by_id.values())
    if any(row["id"] in reserved_ids or group_key(row, spec["task_id"]) in reserved_groups
           for row in rows):
        raise ValueError("training pool overlaps reserved validation ID or group")
    # 初始训练 schema 是所有后续样本必须遵循的形状。
    if any(tuple(_feature_paths(row["inputs"])) != tuple(paths) for row in rows):
        raise ValueError("training pool feature schema differs from initial train")
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in rows).encode("utf-8")
    write_once(output_path, data)
    return {"source_sha256": digest_file(source), "pool_sha256": digest_file(output_path),
            "rows": len(rows), "initial_rows": len(initial), "base_rows": len(base_rows),
            "new_ids": added,
            "deduplicated_rows": len(base_rows) + len(snapshot_rows) - len(rows)}
