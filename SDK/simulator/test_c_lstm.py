"""核验 C LSTM 的 SDK 检查点、父血缘续训和无编号逐行预测。"""

from __future__ import annotations

import json
from io import StringIO
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))

from contest_harness.predict import serve_predictions  # noqa: E402
from contest_submission import predict as sdk_predict  # noqa: E402
from zhixun_sdk.c_lstm import FORMAT, LSTMModel, train_candidate  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_one, reset_online_prediction_state  # noqa: E402


@unittest.skip("C LSTM 已退出提交路径；历史探索脚本单独保留")
class LSTMContractTests(unittest.TestCase):
    """用公开 C 样本复现首候选与下一代候选的最小真实训练。"""

    def test_first_training_and_resumed_prediction(self):
        """首轮随机建网，第二轮沿用 LSTM 权重；预测只接收当前行 inputs。"""
        source = SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1/C/round-01.jsonl"
        rows = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()[:64]]
        parent = SDK_ROOT / "industrial_baselines/cpu-c-guide-20261110-v1/checkpoint.npz"
        plan = {"epochs": 1, "learning_rate": .001, "batch_size": 16,
                "optimizer": "AdamW", "weight_decay": .01,
                "regularization": "none", "regularization_strength": 0,
                "normalization_blend": 0}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            train_path, gate_path = root / "train.jsonl", root / "gate.jsonl"
            for path, selected in ((train_path, rows[:48]), (gate_path, rows[48:])):
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                        for row in selected), encoding="utf-8")
            first_dir = root / "first"
            first_report = train_candidate(parent, train_path, gate_path,
                                           first_dir, plan, "test-first")
            first_checkpoint = first_dir / "checkpoint.npz"
            first = LSTMModel.load(first_checkpoint)
            self.assertEqual(first.meta["format"], FORMAT)
            self.assertEqual(first.mean.shape, first.scale.shape)
            self.assertFalse(first_report["configuration"]["parent_weights_reused"])
            self.assertGreater(first_checkpoint.stat().st_size, 0)
            with patch.dict("os.environ", {"CONTEST_DATASET_KEY": "C"}):
                reset_online_prediction_state()
                sample = SimpleNamespace(dataset_key="C", artifact_id="first",
                                         inputs=rows[48]["inputs"])
                value = predict_one(sample, first_dir)["value"]
            self.assertGreaterEqual(value, 0)
            context = {"protocol": "contest.predict-context.v1", "dataset_key": "C",
                       "task": "regression", "artifact": {}, "artifact_id": "first"}
            requests = StringIO("".join(json.dumps({"task": "regression", "inputs": row["inputs"]}) + "\n"
                                        for row in rows[48:50]))
            replies = StringIO()
            prediction_env = {"CONTEST_PREDICTION_CONTEXT": json.dumps(context),
                              "CONTEST_DATASET_KEY": "C", "CONTEST_TASK": "regression"}
            with patch.dict(os.environ, prediction_env), patch(
                    "contest_harness.predict.model_dir", return_value=first_dir):
                reset_online_prediction_state()
                serve_predictions(sdk_predict, requests, replies)
            self.assertEqual(len(replies.getvalue().splitlines()), 2)
            self.assertTrue(all(json.loads(line)["outputs"]["value"] >= 0
                                for line in replies.getvalue().splitlines()))
            second_report = train_candidate(first_checkpoint, train_path, gate_path,
                                            root / "second", plan, "test-second")
            self.assertTrue(second_report["configuration"]["parent_weights_reused"])
            self.assertTrue(second_report["configuration"]["optimizer_state_reused"])
            self.assertGreater(load_model("C", str(root / "second/checkpoint.npz")).meta["steps"],
                               first.meta["steps"])

    def test_opaque_device_ids_fall_back_to_current_row(self):
        """设备编号不可解析时仍从当前行补齐窗口，训练与预测均能完成。"""
        source = SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1/C/round-01.jsonl"
        original = [json.loads(line) for line in source.read_text(encoding="utf-8").splitlines()[:32]]
        rows = [{**row, "id": f"opaque-{index}"} for index, row in enumerate(original)]
        parent = SDK_ROOT / "industrial_baselines/cpu-c-guide-20261110-v1/checkpoint.npz"
        plan = {"epochs": 1, "learning_rate": .001, "batch_size": 16,
                "optimizer": "AdamW", "weight_decay": .01,
                "regularization": "none", "regularization_strength": 0,
                "normalization_blend": 0}
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            for name, selected in (("train", rows[:24]), ("gate", rows[24:])):
                (root / f"{name}.jsonl").write_text(
                    "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
                    encoding="utf-8")
            train_candidate(parent, root / "train.jsonl", root / "gate.jsonl",
                            root / "candidate", plan, "test-opaque")
            model = LSTMModel.load(root / "candidate/checkpoint.npz")
            self.assertEqual(model.meta["continuity_threshold"], 0)
            reset_online_prediction_state()
            sample = SimpleNamespace(dataset_key="C", artifact_id="opaque",
                                     inputs=rows[24]["inputs"])
            self.assertGreaterEqual(predict_one(sample, root / "candidate")["value"], 0)


if __name__ == "__main__":
    unittest.main()
