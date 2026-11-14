"""用文件模拟平台的累计快照下发和先提交后续批屏障。"""

import json
from pathlib import Path

from zhixun_harness.common import atomic_json, digest_file, digest_json, read_json, write_once
from zhixun_harness.integrations.platform import validate_decision


class LocalPlatform:
    """持久化本地轮次回执，供第三、四步在没有正式 SDK 时验收。"""

    def __init__(self, root):
        self.root = Path(root).resolve()
        self.manifest_path = self.root / "manifest.json"
        self.state_path = self.root / "state.json"
        self.manifest = read_json(self.manifest_path)
        if self.manifest.get("format") != "zhixun.local-platform.v1":
            raise ValueError("local platform manifest has wrong format")

    @classmethod
    def create(cls, root, task_id, snapshots):
        """登记按顺序提供的完整累计快照；不复制也不修改来源文件。"""
        if task_id not in ("A", "B", "C") or not 1 <= len(snapshots) <= 10:
            raise ValueError("local platform requires one task and 1..10 rounds")
        rounds = []
        for number, source in enumerate(snapshots, 1):
            path = Path(source).resolve()
            if not path.is_file() or path.is_symlink():
                raise ValueError("local platform snapshot is unavailable or linked")
            rounds.append({"round_id": f"round-{number:02d}", "snapshot_path": str(path),
                           "snapshot_sha256": digest_file(path)})
        root = Path(root).resolve()
        manifest = {"format": "zhixun.local-platform.v1", "task_id": task_id, "rounds": rounds}
        data = (readable_json(manifest) + "\n").encode("utf-8")
        write_once(root / "manifest.json", data)
        state_path = root / "state.json"
        if not state_path.exists():
            atomic_json(state_path, {"manifest_sha256": digest_file(root / "manifest.json"), "decisions": []})
        return cls(root)

    def _state(self):
        """核对已提交轮次身份和清单，防止修改模拟数据后继续运行。"""
        state = read_json(self.state_path) if self.state_path.exists() else None
        if not isinstance(state, dict) or state.get("manifest_sha256") != digest_file(self.manifest_path):
            raise ValueError("local platform manifest identity changed")
        decisions = state.get("decisions")
        if not isinstance(decisions, list) or len(decisions) > len(self.manifest["rounds"]):
            raise ValueError("local platform state is invalid")
        for number, item in enumerate(decisions):
            if item.get("round_id") != self.manifest["rounds"][number]["round_id"]:
                raise ValueError("local platform decision order changed")
            if item.get("receipt_sha256") != digest_json({"index": number,
                                                            "decision": item.get("decision_sha256")}):
                raise ValueError("local platform receipt changed")
        return state

    def receive_round(self):
        """只返回当前累计快照；上一轮未提交时重复返回同一轮。"""
        index = len(self._state()["decisions"])
        if index == len(self.manifest["rounds"]):
            return None
        round_item = self.manifest["rounds"][index]
        if digest_file(round_item["snapshot_path"]) != round_item["snapshot_sha256"]:
            raise ValueError("local platform snapshot changed after registration")
        return {"task_id": self.manifest["task_id"], **round_item}

    def submit_decision(self, decision):
        """原子保存决定；回执丢失后的同键重交返回原回执。"""
        state = self._state()
        if not isinstance(decision, dict):
            raise ValueError("decision must be an object")
        index = next((number for number, item in enumerate(self.manifest["rounds"])
                      if item["round_id"] == decision.get("round_id")), None)
        if index is None:
            raise ValueError("decision refers to an unknown round")
        context = {"task_id": self.manifest["task_id"], **self.manifest["rounds"][index]}
        validate_decision(context, decision)
        decision_sha = digest_json(decision)
        if index < len(state["decisions"]):
            prior = state["decisions"][index]
            if prior["decision_sha256"] != decision_sha:
                raise ValueError("already submitted round has another decision")
            return prior
        if index != len(state["decisions"]):
            raise ValueError("previous round must be submitted first")
        receipt = {"round_id": decision["round_id"], "decision_sha256": decision_sha,
                   "accepted": True, "receipt_sha256": digest_json({"index": index, "decision": decision_sha})}
        state["decisions"].append(receipt)
        atomic_json(self.state_path, state)
        return receipt


def readable_json(value):
    """以固定格式编码平台清单，供重复准备时逐字节比较。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
