"""读取、校验和保存下一轮继承的 Harness 状态。"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path


STATE_FILE = "zhixun_state.json"


def digest(value) -> str:
    """把 JSON 可表示的值转为稳定 SHA256，供数据和报告身份核对。"""
    encoded = json.dumps(value, sort_keys=True, ensure_ascii=False,
                         separators=(",", ":"), allow_nan=False).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def read_state(rnd) -> dict:
    """从 SDK 只读挂载读取上一轮状态；首轮建立与父检查点绑定的空状态。"""
    state_path = Path(rnd.state_path) / STATE_FILE if rnd.state_path else None
    if state_path is None or not state_path.is_file():
        if rnd.round_index != 1:
            raise ValueError("非首轮缺少上一轮状态")
        return {"version": 1, "dataset_key": rnd.dataset_key, "last_round": 0,
                "expected_parent_sha256": rnd.parent.checkpoint_sha256,
                "seen": {}, "historical_ids": [], "trained_ids": [], "first_seen": {},
                "validation_sha256": None, "events": [], "heldout_roles": {},
                "split_mode": None, "group_roles": {}, "arrival_device_roles": {},
                "plan_traces": [],
                "parent_start_round": 0, "next_train_fraction": .70}
    state = json.loads(state_path.read_text(encoding="utf-8"))
    if (state.get("version") != 1 or state.get("dataset_key") != rnd.dataset_key or
            state.get("last_round") != rnd.round_index - 1 or
            state.get("expected_parent_sha256") != rnd.parent.checkpoint_sha256 or
            not isinstance(state.get("seen"), dict) or
            not isinstance(state.get("historical_ids"), list) or
            not isinstance(state.get("trained_ids"), list) or
            not isinstance(state.get("first_seen"), dict) or
            not isinstance(state.get("events"), list) or
            not isinstance(state.get("plan_traces", []), list) or
            type(state.get("parent_start_round", 0)) is not int or
            not isinstance(state.get("heldout_roles", {}), dict) or
            not isinstance(state.get("group_roles", {}), dict) or
            not isinstance(state.get("arrival_device_roles", {}), dict)):
        raise ValueError("状态轮次、任务或父检查点与 SDK 本轮不一致")
    state.setdefault("next_train_fraction", .70)  # 兼容旧状态；调整只用于尚未到达的新行。
    return state


def save_state(rnd, state: dict, work_dir: Path) -> None:
    """在可写工作区生成状态副本，再通过 SDK 交给平台持久化。"""
    state_dir = rnd.state_workspace(work_dir / "state")
    serialized_state = json.dumps(state, ensure_ascii=False, sort_keys=True,
                                  separators=(",", ":"), allow_nan=False)
    api_key = os.environ.get("PYTRIO_API_KEY")  # 本地真实调用时存在的密钥，不属于可继承状态。
    if api_key:
        encoded_key = json.dumps(api_key, ensure_ascii=False)[1:-1]
        serialized_state = serialized_state.replace(encoded_key, "[已隐藏密钥]")
    (state_dir / STATE_FILE).write_text(serialized_state + "\n", encoding="utf-8")
    rnd.save_state(state_dir)
