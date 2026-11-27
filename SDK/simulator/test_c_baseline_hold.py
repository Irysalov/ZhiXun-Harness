"""验证 C 的单候选 1 epoch 试训和父模型保留策略。"""

from __future__ import annotations

from itertools import islice
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform, baseline_fixture_root  # noqa: E402
from zhixun_sdk.improver import validate_plan  # noqa: E402
from zhixun_sdk.strategy import c_train_policy, training_epoch_limit  # noqa: E402


class ConservativeCTests(unittest.TestCase):
    """用真实 SDK 帧和工业训练器核对 C 的候选次数及继承状态。"""

    def test_policy_caps_model_request_to_one_epoch(self):
        """即使模型请求较多 epoch，执行方案仍只包含 1 epoch。"""
        evidence = {"data_roles": {"pending_train": 20, "gate": 10}}
        task = {"profile": "C", "task": "regression"}
        proposal = {"action": "Train", "reason": "检查新批次", "epochs": 100,
                    "learning_rate": .001, "batch_size": 32,
                    "pool_mode": "all-untrained"}
        with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "baseline-only"}):
            plan = validate_plan(proposal, evidence, task)
        self.assertEqual(plan["epochs"], 1)
        self.assertEqual(plan["requested_epochs"], 100)

    def test_standard_policy_remains_selectable(self):
        """显式关闭保守策略后，C 恢复原有单候选上限。"""
        with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard"}):
            self.assertEqual(c_train_policy(), "standard")
            self.assertEqual(training_epoch_limit("C"), 500)

    def test_sdk_submits_one_candidate_but_keeps_parent(self):
        """候选完成一次真实续训和 gate 评估后，SDK 仍继承父检查点。"""
        public_train = baseline_fixture_root("C") / "public" / "train.jsonl"
        with public_train.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in islice(stream, 80)]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            platform = SimulatedPlatform("C", [rows], [], Path(temporary) / "platform",
                                         model_action="Train")
            with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "baseline-only"}):
                decision = platform.run_round(1)
            event = json.loads((platform.saved_state / "zhixun_state.json").read_text(
                encoding="utf-8"))["events"][0]
            self.assertEqual(decision["selected_artifact_id"], "baseline")
            self.assertEqual(event["decision"], "Keep")
            self.assertEqual(len(event["trial_results"]), 1)
            trial = event["trial_results"][0]
            self.assertEqual(trial["plan"]["epochs"], 1)
            self.assertEqual(trial["acceptance_rule"], "c_baseline_hold")
            self.assertFalse(trial["accepted"])
            self.assertIn("candidate_artifact_id", trial)
            self.assertEqual(platform.parent_id, "baseline")


if __name__ == "__main__":
    unittest.main()
