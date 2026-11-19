"""从当前可见累计投影构造训练池，分开新行与父模型已训旧行。"""

from __future__ import annotations

import hashlib
import math


def _rank(row: dict) -> bytes:
    """稳定 ID 哈希抽样；同一输入重跑得到完全相同的旧行。"""
    return hashlib.sha256(row["id"].encode("utf-8")).digest()


def build_training_pool(train: list[dict], pending: list[dict], state: dict,
                        plan: dict, round_index: int, parent_sha: str) -> tuple[list[dict], dict]:
    """按方案选未训新行，再从活跃父模型真实训练 ID 中回放旧行。"""
    pending_ids = {row["id"] for row in pending}
    if plan["pool_mode"] == "all-untrained":
        chosen_new = pending
        chosen_rounds = sorted({state["first_seen"][row["id"]] for row in pending})
    else:
        # 当前轮加同一父模型下最近两轮报警，总窗口最多三轮。
        recent = [item for item in state["events"][-2:]
                  if item.get("parent_sha256") == parent_sha and
                  (item.get("supervised_level") in ("warning", "drift") or item.get("ks_alarm"))]
        chosen_rounds = sorted({round_index, *(item["round"] for item in recent)})
        chosen_new = [row for row in pending if state["first_seen"][row["id"]] in chosen_rounds]
    if not chosen_new:
        raise ValueError("训练方案未选到任何父模型未训样本")

    old_ids = set(state["historical_ids"])
    old = [row for row in train if row["id"] in old_ids]
    if plan["history_mode"] == "full":
        chosen_old = old
    else:
        target = min(len(old), max(2 * len(chosen_new),
                                   math.ceil(len(old) * .5) if plan["history_mode"] == "sampled-half" else 0))
        chosen_ids = {row["id"] for row in sorted(old, key=_rank)[:target]}
        chosen_old = [row for row in old if row["id"] in chosen_ids]
    result = chosen_old + chosen_new
    if len({row["id"] for row in result}) != len(result) or not {row["id"] for row in chosen_new} <= pending_ids:
        raise ValueError("训练池存在重复或未授权样本")
    return result, {"pool_mode": plan["pool_mode"], "history_mode": plan["history_mode"],
                    "warning_rounds": chosen_rounds, "available_old": len(old),
                    "selected_old": len(chosen_old), "pending_new": len(pending),
                    "selected_new": len(chosen_new),
                    "training_ids": [row["id"] for row in result]}

