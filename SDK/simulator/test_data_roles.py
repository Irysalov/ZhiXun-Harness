"""验证新样本角色在累计重发、设备分组和时间间隔下不会泄漏。"""

from __future__ import annotations

import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))

from zhixun_sdk.data_roles import assign_structured_roles, split_round  # noqa: E402
from zhixun_sdk.platform_data import PublicData, receive_public  # noqa: E402
from zhixun_sdk.system_state import digest  # noqa: E402


class DataRoleTests(unittest.TestCase):
    """只测角色决策和累计恢复，不调用工业模型或平台网络。"""

    def test_default_split_uses_new_rows(self):
        """未设置模式时，从新行划出独立的训练、selection 和 gate。"""
        rows = [{"id": f"sample-{index:02d}"} for index in range(20)]
        state = {}
        with patch.dict(os.environ, {}, clear=True):
            divided = split_round("B", 2, "parent", state,
                                  PublicData(rows, [], rows, rows), [])
        self.assertEqual(divided.role_summary["mode"], "stable-three-way")
        self.assertEqual((len(divided.training_rows), len(divided.monitor_rows),
                          len(divided.pending_training_rows)), (14, 14, 14))
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (3, 3))
        self.assertFalse({row["id"] for row in divided.training_rows} &
                         ({row["id"] for row in divided.selection_rows} |
                          {row["id"] for row in divided.gate_rows}))

    def test_fixed_validation_remains_selectable(self):
        """显式选择旧分支时，全部新行仍可训练。"""
        rows = [{"id": f"sample-{index:02d}"} for index in range(20)]
        validation = [{"id": f"validation-{index}"} for index in range(4)]
        with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "fixed-validation"}):
            divided = split_round("B", 2, "parent", {},
                                  PublicData(rows, validation, rows, rows), [])
        self.assertEqual(divided.role_summary["mode"], "fixed-validation")
        self.assertEqual(len(divided.training_rows), len(rows))
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (2, 2))

    def test_b_temporal_boundaries_have_gaps(self):
        rows = [{"id": f"xjtu_Bearing1_5_s{number:06d}"} for number in range(1, 41)]
        roles = assign_structured_roles("B", rows)
        self.assertEqual(roles[rows[0]["id"]], "unused")
        self.assertEqual(roles[rows[1]["id"]], "train")
        self.assertEqual(roles[rows[14]["id"]], "unused")
        self.assertEqual(roles[rows[15]["id"]], "selection")
        self.assertEqual(roles[rows[17]["id"]], "unused")
        self.assertEqual(roles[rows[18]["id"]], "gate")
        self.assertEqual(roles[rows[20]["id"]], "unused")

    def test_c_engine_role_persists_when_more_cycles_arrive(self):
        initial = [{"id": f"fd001_train_u{unit:04d}_c{cycle:05d}"}
                   for unit in range(1, 11) for cycle in (1, 2)]
        validation = [{"id": f"v{index}"} for index in range(4)]
        state = {}
        with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "structure-aware"}):
            divided = split_round("C", 2, "parent", state,
                                  PublicData(initial, validation, initial, initial), [])
            heldout = state["heldout_roles"].copy()
            self.assertTrue(divided.selection_rows and divided.gate_rows)
            self.assertFalse(set(heldout) & {row["id"] for row in divided.training_rows})
            self.assertFalse(set(heldout) & {row["id"] for row in divided.pending_training_rows})
            later = [{"id": f"fd001_train_u{unit:04d}_c00003"} for unit in range(1, 11)]
            expanded = initial + later
            divided = split_round("C", 3, "parent", state,
                                  PublicData(expanded, validation, later, expanded), [])
        for row in later:
            unit = row["id"].split("_")[2][1:]
            old_id = f"fd001_train_u{unit}_c00001"
            if old_id in heldout:
                self.assertEqual(state["heldout_roles"][row["id"]], heldout[old_id])
        self.assertFalse(set(state["heldout_roles"]) & {row["id"] for row in divided.training_rows})
        self.assertFalse(set(state["heldout_roles"]) & {row["id"] for row in divided.pending_training_rows})
        self.assertFalse({row["id"] for row in divided.selection_rows} &
                         {row["id"] for row in divided.gate_rows})


class PublicProjectionTests(unittest.TestCase):
    """验证轮次公开投影的变化不会影响累计训练数据校验。"""

    def test_current_validation_can_change_between_rounds(self):
        """更新验证投影摘要，同时保留已下发训练行的身份检查。"""
        train_row = {"id": "train-1", "inputs": {"x": 1}, "answer": 1}
        validation_row = {"id": "validation-2", "inputs": {"x": 2}, "answer": 2}
        data = SimpleNamespace(training_rows=lambda: iter([train_row]),
                               validation_rows=lambda: iter([validation_row]))
        rnd = SimpleNamespace(dataset_key="B", round_index=2, data=data)
        parent = SimpleNamespace(meta={"paths": ["x"]})
        state = {"seen": {"train-1": digest(train_row)}, "validation_sha256": "old",
                 "historical_ids": [], "trained_ids": [], "first_seen": {}}
        with patch("zhixun_sdk.platform_data.audit_rows", side_effect=lambda rows, *_: list(rows)):
            public_data = receive_public(rnd, state, {}, parent)
        self.assertEqual((public_data.training_rows, public_data.validation_rows,
                          public_data.newly_arrived_rows, public_data.pending_training_rows),
                         ([train_row], [validation_row], [], [train_row]))
        self.assertEqual(state["validation_sha256"], digest([validation_row]))


if __name__ == "__main__":
    unittest.main()
