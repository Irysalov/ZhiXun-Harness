"""验证累计快照差分和本地平台的先提交后续批协议。"""

import json
from pathlib import Path
import tempfile
import unittest

from zhixun_harness.data.snapshot import inspect_snapshot
from zhixun_harness.integrations.local_platform import LocalPlatform


def _row(sample_id, bearing, answer):
    """生成符合轴承任务形状的最小带标签样本。"""
    return {"id": sample_id, "inputs": {"features": [0.0] * 34},
            "answer": answer, "meta": {"bearing": bearing}}


def _write_rows(path, rows):
    """写入测试临时目录中的完整累计快照。"""
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _keep(context):
    """生成与当前轮绑定的保留旧检查点决定。"""
    return {"task_id": context["task_id"], "round_id": context["round_id"],
            "snapshot_sha256": context["snapshot_sha256"],
            "parent_checkpoint_sha256": "sha256:parent", "checkpoint_sha256": "sha256:parent",
            "action": "keep", "reason": "insufficient evidence"}


class SnapshotPlatformTests(unittest.TestCase):
    """仅用临时文件核验第三步契约，不触碰工业基线。"""

    def test_repeated_rows_are_not_new_and_revisions_are_not_silent(self):
        """第二轮重发旧行时只把新 ID 计入新增；修订和删除均禁用训练。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second, changed, missing = (root / name for name in
                                                ("first.jsonl", "second.jsonl", "changed.jsonl", "missing.jsonl"))
            old = _row("b1-1", "b1", 10.0)
            new = _row("b2-1", "b2", 8.0)
            spec = {"task_id": "B", "task": "regression", "feature_count": 34}
            _write_rows(first, [old])
            _, previous = inspect_snapshot(first, spec)
            _write_rows(second, [old, new])
            rows, current = inspect_snapshot(second, spec, previous)
            self.assertEqual([row["id"] for row in rows], ["b1-1", "b2-1"])
            self.assertEqual(current["new_ids"], ["b2-1"])
            self.assertEqual(current["unchanged_ids"], ["b1-1"])
            self.assertTrue(current["usable_for_training"])
            _write_rows(changed, [{**old, "answer": 9.0}, new])
            _, revised = inspect_snapshot(changed, spec, previous)
            self.assertEqual(revised["revised_ids"], ["b1-1"])
            self.assertFalse(revised["usable_for_training"])
            _write_rows(missing, [new])
            _, removed = inspect_snapshot(missing, spec, previous)
            self.assertEqual(removed["missing_ids"], ["b1-1"])
            self.assertFalse(removed["usable_for_training"])

    def test_submit_barrier_and_idempotent_receipt(self):
        """本轮未提交时不能取得下一批，重复提交相同决定只返回原回执。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            first, second = root / "first.jsonl", root / "second.jsonl"
            _write_rows(first, [_row("b1-1", "b1", 10.0)])
            _write_rows(second, [_row("b1-1", "b1", 10.0), _row("b2-1", "b2", 8.0)])
            platform = LocalPlatform.create(root / "platform", "B", [first, second])
            context = platform.receive_round()
            self.assertEqual(context["round_id"], "round-01")
            self.assertEqual(platform.receive_round(), context)
            premature = {**_keep(context), "round_id": "round-02",
                         "snapshot_sha256": platform.manifest["rounds"][1]["snapshot_sha256"]}
            with self.assertRaisesRegex(ValueError, "previous round"):
                platform.submit_decision(premature)
            receipt = platform.submit_decision(_keep(context))
            restarted = LocalPlatform(root / "platform")
            self.assertEqual(restarted.submit_decision(_keep(context)), receipt)
            second_context = restarted.receive_round()
            self.assertEqual(second_context["round_id"], "round-02")
            with self.assertRaisesRegex(ValueError, "another decision"):
                restarted.submit_decision({**_keep(context), "reason": "changed after submission"})
            with self.assertRaisesRegex(ValueError, "retain the parent"):
                restarted.submit_decision({**_keep(second_context), "checkpoint_sha256": "sha256:other"})
            restarted.submit_decision(_keep(second_context))
            self.assertIsNone(restarted.receive_round())

    def test_registered_snapshot_cannot_change(self):
        """下发源文件被替换后，模拟平台拒绝使用原登记身份。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "snapshot.jsonl"
            _write_rows(source, [_row("b1-1", "b1", 10.0)])
            platform = LocalPlatform.create(root / "platform", "B", [source])
            _write_rows(source, [_row("b1-1", "b1", 9.0)])
            with self.assertRaisesRegex(ValueError, "snapshot changed"):
                platform.receive_round()


if __name__ == "__main__":
    unittest.main()
