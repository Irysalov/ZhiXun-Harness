"""定义逐轮接收快照和提交模型决定的最小平台契约。"""

from pathlib import Path
from typing import Protocol

from zhixun_harness.common import digest_file


class PlatformAdapter(Protocol):
    """平台适配器每次只开放一轮，收到决定后才允许读取下一轮。"""

    def receive_round(self):
        """返回当前 ``RoundContext``；全部轮次确认后返回 ``None``。"""

    def submit_decision(self, decision):
        """提交本轮模型或保留决定，返回可持久核对的提交回执。"""


def validate_decision(context, decision):
    """核对提交对象与当前轮、快照和旧模型的身份绑定。

    这里只固定本地模拟器的字段；正式字段及提交方式以平台运行协议为准。
    ``keep`` 可以由主动 NoTrain、门控拒绝或故障保留产生。
    """
    required = {"task_id", "round_id", "snapshot_sha256", "parent_checkpoint_sha256",
                "checkpoint_sha256", "action", "reason"}
    if not isinstance(decision, dict) or set(decision) not in (required, required | {"checkpoint_path"}):
        raise ValueError("decision fields do not match platform contract")
    if any(decision[key] != context[key] for key in ("task_id", "round_id", "snapshot_sha256")):
        raise ValueError("decision refers to another round or snapshot")
    if decision["action"] not in ("keep", "promote") or not decision["reason"]:
        raise ValueError("decision action or reason is invalid")
    if (not isinstance(decision["parent_checkpoint_sha256"], str) or
            not decision["parent_checkpoint_sha256"].startswith("sha256:") or
            not isinstance(decision["checkpoint_sha256"], str) or
            not decision["checkpoint_sha256"].startswith("sha256:")):
        raise ValueError("decision checkpoint identity is invalid")
    if decision["action"] == "keep" and decision["checkpoint_sha256"] != decision["parent_checkpoint_sha256"]:
        raise ValueError("keep decision must retain the parent checkpoint")
    if "checkpoint_path" in decision:
        checkpoint = Path(decision["checkpoint_path"])
        if (not checkpoint.is_file() or checkpoint.is_symlink() or
                checkpoint.stat().st_size > 64 * 1024 * 1024 or
                digest_file(checkpoint) != decision["checkpoint_sha256"]):
            raise ValueError("submitted checkpoint is unavailable, oversized or changed")
    return decision
