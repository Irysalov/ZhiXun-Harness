"""验证 C 的单候选 1 epoch 试训和父模型保留策略。"""

from __future__ import annotations

import copy
from itertools import islice
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform, baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import split_round  # noqa: E402
from zhixun_sdk.improver import validate_plan  # noqa: E402
from zhixun_sdk.industrial import (original_modules, predict_one, predict_rows,
                                   reset_online_prediction_state)  # noqa: E402
from zhixun_sdk.platform_data import PublicData  # noqa: E402
from zhixun_sdk.strategy import c_train_policy, training_epoch_limit  # noqa: E402


class ConservativeCTests(unittest.TestCase):
    """用真实 SDK 帧和工业训练器核对 C 的候选次数及继承状态。"""

    def test_default_policy_uses_standard_training(self):
        """未提供实验开关时 C 正常训练，没有单候选 epoch 硬上限。"""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(c_train_policy(), "standard")
            self.assertIsNone(training_epoch_limit("C"))

    def test_causal_smoothing_matches_sdk_stream_and_resets(self):
        """同一行序的批量验证与 SDK 逐行入口一致，重开测量后结果可复现。"""
        from contest_harness.predict import Sample
        from contest_harness.predict import serve_predictions

        checkpoint = baseline_fixture_root("C") / "checkpoint.npz"
        public = baseline_fixture_root("C") / "public" / "validation.jsonl"
        with public.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in islice(stream, 40)]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            directory = Path(temporary)
            (directory / "checkpoint.npz").write_bytes(checkpoint.read_bytes())
            with patch.dict(os.environ, {"ZHIXUN_C_CAUSAL_SMOOTHING": "on",
                                       "CONTEST_ARTIFACT_PATH": str(directory / "checkpoint.npz")}):
                expected = predict_rows("C", directory / "checkpoint.npz", rows)
                context = {"dataset_key": "C", "artifact_id": "test-c"}
                reset_online_prediction_state()
                actual = [predict_one(Sample("regression", row["inputs"], context), directory)
                          for row in rows]
                reset_online_prediction_state()
                repeated = [predict_one(Sample("regression", row["inputs"], context), directory)
                            for row in rows]
                sdk_context = {"protocol": "contest.predict-context.v1", "dataset_key": "C",
                               "task": "regression", "artifact": {}, "artifact_id": "test-c"}
                requests = io.StringIO("".join(json.dumps({"task": "regression",
                                                            "inputs": row["inputs"]}) + "\n"
                                               for row in rows))
                replies = io.StringIO()
                reset_online_prediction_state()
                with patch.dict(os.environ, {"CONTEST_PREDICTION_CONTEXT":
                                             json.dumps(sdk_context)}), patch(
                                                 "contest_harness.predict.model_dir",
                                                 return_value=directory):
                    serve_predictions(predict_one, requests, replies)
        np.testing.assert_allclose([item["outputs"]["value"] for item in expected],
                                   [item["value"] for item in actual], rtol=0, atol=1e-10)
        self.assertEqual(actual, repeated)
        sdk_values = [json.loads(line)["outputs"]["value"] for line in replies.getvalue().splitlines()]
        np.testing.assert_allclose([item["value"] for item in actual], sdk_values,
                                   rtol=0, atol=1e-10)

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
        """常规模式允许多候选，epoch 由训练器和轮次时间预算控制。"""
        with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard"}):
            self.assertEqual(c_train_policy(), "standard")
            self.assertIsNone(training_epoch_limit("C"))

    def test_standard_policy_obeys_explicit_experiment_budget(self):
        """常规 C 实验可给单候选设置上限，候选数与上线门控不受影响。"""
        with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard",
                                  "ZHIXUN_C_MAX_EPOCHS": "300"}):
            self.assertEqual(training_epoch_limit("C"), 300)
            proposal = {"action": "Train", "reason": "比较完整训练",
                        "epochs": 3000, "learning_rate": .001,
                        "batch_size": 64, "pool_mode": "all-untrained"}
            result = validate_plan(proposal,
                                   {"data_roles": {"pending_train": 30, "gate": 20}},
                                   {"profile": "C", "task": "regression"})
            self.assertEqual(result["epochs"], 300)
            self.assertEqual(result["requested_epochs"], 3000)

    def test_paired_fd_roles_hold_out_whole_second_engines(self):
        """成对下发时先训练、再留出同工况整机，第二台 gate 到达前不够实验门槛。"""
        device_specs = (("fd001", "0001"), ("fd001", "0002"),
                        ("fd002", "0001"), ("fd002", "0002"))
        state = {}
        cumulative = []
        with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "device-isolated",
                                  "ZHIXUN_C_DEVICE_ROLE_POLICY": "paired-fd"}):
            for round_number, (fd_subset, engine_number) in enumerate(device_specs, 1):
                new_rows = [{"id": f"{fd_subset}_train_u{engine_number}_c{cycle}",
                             "answer": 100 - cycle} for cycle in range(1, 4)]
                cumulative.extend(new_rows)
                round_data = split_round("C", round_number, state,
                                         PublicData(cumulative, [], new_rows, cumulative), [])
                self.assertEqual(round_data.role_summary["gate_device_count"],
                                 round_number // 2)
                self.assertEqual(round_data.role_summary["new_gate"],
                                 len(new_rows) if round_number % 2 == 0 else 0)
            self.assertEqual(len(round_data.training_rows), 6)
            self.assertEqual(len(round_data.gate_rows), 6)
            self.assertFalse({row["id"] for row in round_data.training_rows} &
                             {row["id"] for row in round_data.gate_rows})

    def test_trajectory_loss_works_across_minibatches(self):
        """同机配对行分属不同 mini-batch 时，轨迹损失仍须参与更新。"""
        c_model, _ = original_modules("C")
        features = np.asarray([[0.0, 0.0], [1.0, 1.0]], dtype=np.float64)
        labels = np.asarray([120.0, 115.0], dtype=np.float64)
        parent = c_model.Model("regression", ["a", "b"], [], features, labels,
                               hidden=4, batch_size=1)
        parent.meta["profile"] = "C"
        reference = {name: values.copy() for name, values in parent.params.items()}
        ordinary = copy.deepcopy(parent)
        ordinary.fit(features, labels, 1, adaptation_mode="full-device-parent",
                     sample_weights=np.ones(2), reference_params=reference)
        with_trajectory = copy.deepcopy(parent)
        with_trajectory.fit(features, labels, 1, adaptation_mode="full-device-parent-trend",
                            sample_weights=np.ones(2),
                            trajectory_pairs=np.asarray([[0, 1]], dtype=np.int64),
                            reference_params=reference)
        self.assertGreater(np.linalg.norm(ordinary.params["w2"] -
                                          with_trajectory.params["w2"]), 1e-8)

    def test_sdk_submits_one_candidate_but_keeps_parent(self):
        """候选完成一次真实续训和 gate 评估后，SDK 仍继承父检查点。"""
        public_train = baseline_fixture_root("C") / "public" / "train.jsonl"
        with public_train.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in islice(stream, 80)]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            platform = SimulatedPlatform("C", [rows], [], Path(temporary) / "platform",
                                         model_action="Train")
            with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "baseline-only",
                                       "ZHIXUN_SPLIT_MODE": "stable-three-way"}):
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
