"""用小型样本验证数据隔离、固定计划、门控拒绝和安全恢复契约。"""

import copy
import json
from pathlib import Path
import tempfile
import unittest

from zhixun_harness.analysis.metrics import calculate
from zhixun_harness.common import digest_file
from zhixun_harness.core.runner import _verify_progress
from zhixun_harness.data.audit import group_key, split_validation
from zhixun_harness.improver.fixed import make_fixed_plan
from zhixun_harness.registry.champion import finish_round
from zhixun_harness.verifier.gate import decide


class FirstStepTests(unittest.TestCase):
    """仅用内存或临时文件检验本地规则，不修改原始工业模型包。"""

    def test_a_split_retains_all_classes_without_random_mixing(self):
        """确认 A 的 selection/gate 都覆盖六类，且同类样本按时间先后切开。"""
        classes = ["Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene"]
        rows = [{"id": f"{label}-{index}", "answer": label,
                 "meta": {"source_batch": 2, "source_index": index}}
                for label in classes for index in range(5)]
        selection, gate, method = split_validation(rows, {"task_id": "A", "classes": classes})
        self.assertEqual(set(row["answer"] for row in selection), set(classes))
        self.assertEqual(set(row["answer"] for row in gate), set(classes))
        for label in classes:
            self.assertLess(max(row["meta"]["source_index"] for row in selection if row["answer"] == label),
                            min(row["meta"]["source_index"] for row in gate if row["answer"] == label))
        self.assertIn("weak drift evidence", method)

    def test_b_split_keeps_bearings_whole(self):
        """确认 B 将整根 bearing 留给 gate，不与 selection 混合。"""
        rows = [{"id": f"{bearing}-{index}", "answer": 1,
                 "meta": {"bearing": bearing}} for bearing, count in (("b1", 3), ("b2", 4), ("b3", 5))
                for index in range(count)]
        selection, gate, _ = split_validation(rows, {"task_id": "B"})
        self.assertFalse({group_key(row, "B") for row in selection} & {group_key(row, "B") for row in gate})
        self.assertEqual(len(gate), 5)

    def test_regression_gate_rejects_worse_candidate(self):
        """确认 RUL 候选误差变大时，Verifier 不允许替换父模型。"""
        spec = {"task_id": "B", "task": "regression", "metric": "rmse", "unit": "minutes"}
        rows = [{"id": "a", "answer": 10, "meta": {"bearing": "b1"}},
                {"id": "b", "answer": 20, "meta": {"bearing": "b1"}}]
        parent = [{"outputs": {"value": 11}}, {"outputs": {"value": 19}}]
        candidate = [{"outputs": {"value": 15}}, {"outputs": {"value": 25}}]
        decision = decide(spec, rows, parent, candidate, {"training_seconds": 1}, 600)
        self.assertFalse(decision["accepted"])
        self.assertGreater(decision["candidate"]["rmse"], decision["parent"]["rmse"])

    def test_rejected_round_preserves_champion_and_configuration(self):
        """确认拒绝候选时，活跃检查点与其训练配置一起保持原样。"""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "state.json"
            state = {"rounds": {}, "champion": {"checkpoint": "original.npz", "configuration": {"epochs": 5}}}
            original = copy.deepcopy(state["champion"])
            decision = {"accepted": False, "decision_sha256": "sha256:example"}
            (Path(root) / "event.json").write_text('{"accepted":false}', encoding="utf-8")
            finish_round(path, state, "local-1", "sha256:request", Path(root), decision, {},
                         {"task_id": "A"}, {})
            self.assertEqual(state["champion"], original)
            self.assertFalse(state["rounds"]["local-1"]["accepted"])
            self.assertEqual(state["rounds"]["local-1"]["event_sha256"],
                             digest_file(Path(root) / "event.json"))

    def test_completed_stage_rejects_changed_artifact(self):
        """确认已登记的阶段产物被修改后，恢复检查会报错。"""
        with tempfile.TemporaryDirectory() as root:
            run_dir = Path(root)
            artifact = run_dir / "plan.json"
            artifact.write_text("{}", encoding="utf-8")
            progress = {"stages": {"plan": {"outputs": {"plan.json": digest_file(artifact)}}}}
            (run_dir / "progress.json").write_text(json.dumps(progress), encoding="utf-8")
            _verify_progress(run_dir)
            artifact.write_text('{"changed":true}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "artifact changed"):
                _verify_progress(run_dir)

    def test_fixed_improver_uses_bounded_strategy_and_binds_inputs(self):
        """确认固定计划记录父模型/数据身份，并拒绝越界训练参数。"""
        profile = {"learning_rate": 0.002, "batch_size": 64}
        plan = make_fixed_plan("round-1", profile, "sha256:parent", "sha256:train",
                               "sha256:selection", 1, None, None)
        self.assertEqual((plan["learning_rate"], plan["batch_size"]), (0.002, 64))
        self.assertEqual(plan["parent_checkpoint_sha256"], "sha256:parent")
        self.assertEqual(plan["selection_sha256"], "sha256:selection")
        with self.assertRaisesRegex(ValueError, "parameter bounds"):
            make_fixed_plan("round-1", profile, "p", "t", "s", 6, None, None)


if __name__ == "__main__":
    unittest.main()

