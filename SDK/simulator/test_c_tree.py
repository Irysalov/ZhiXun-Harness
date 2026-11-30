"""验证 C 的 L 树候选可从 SDK 父检查点建立、评估并逐行预测。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "submission"))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))

from simulator.host import SimulatedPlatform, baseline_fixture_root  # noqa: E402
from zhixun_sdk.improver import validate_plan  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_one, predict_rows  # noqa: E402
from zhixun_sdk.target import train_from_parent  # noqa: E402


class CTreeTests(unittest.TestCase):
    """使用两台互不重叠的公开发动机测试树训练及预测接口。"""

    def test_tree_candidate_follows_parent_and_predicts(self):
        """候选只用训练行拟合，检查点和训练报告能由通用入口读取。"""
        groups = {}  # 发动机身份到公开样本的映射，用于隔离训练与 gate。
        with (baseline_fixture_root("C") / "public" / "train.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                match = re.match(r"^(fd\d+_train_u\d+)_c", row["id"])
                if match:
                    groups.setdefault(match.group(1), []).append(row)
                if len(groups) >= 2 and all(len(rows) >= 60 for rows in groups.values()):
                    break
        train_rows, gate_rows = [rows[:60] for rows in list(groups.values())[:2]]
        proposal = {"action": "Train", "reason": "比较轻量树与原 MLP",
                    "model_type": "c-l-tree", "epochs": 3, "learning_rate": .05,
                    "batch_size": 128, "pool_mode": "all-untrained"}
        with patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard"}):
            plan = validate_plan(proposal, {"data_roles": {"pending_train": 60, "gate": 60}},
                                 {"profile": "C", "task": "regression"})
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary)
            train_path, gate_path = root / "train.jsonl", root / "gate.jsonl"
            for path, rows in ((train_path, train_rows), (gate_path, gate_rows)):
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
                                encoding="utf-8")
            candidate, report = train_from_parent(
                "C", baseline_fixture_root("C") / "checkpoint.npz", train_path, gate_path,
                root, plan, 1, 1, 180)
            checkpoint = candidate / "checkpoint.npz"
            self.assertEqual(report["model_type"], "c-l-tree")
            self.assertFalse(report["configuration"]["parent_weights_reused"])
            self.assertEqual(report["completed_epochs"], 3)
            self.assertEqual(load_model("C", str(checkpoint)).meta["feature_count"], 534)
            batch = predict_rows("C", checkpoint, gate_rows[:3])
            sample = SimpleNamespace(dataset_key="C", artifact_id="test-tree",
                                     inputs=gate_rows[0]["inputs"])
            single = predict_one(sample, candidate)
            self.assertEqual(single["value"], batch[0]["outputs"]["value"])
            self.assertTrue(all(math.isfinite(row["outputs"]["value"]) for row in batch))
            next_plan = {**plan, "epochs": 2}
            next_work = root / "next_round"
            next_work.mkdir()
            successor, next_report = train_from_parent(
                "C", checkpoint, train_path, gate_path, next_work, next_plan, 2, 1, 180)
            self.assertEqual(next_report["initial_steps"], report["final_steps"])
            self.assertEqual(load_model("C", str(successor / "checkpoint.npz")).meta["model_type"],
                             "c-l-tree")

    def test_tree_parent_cannot_be_passed_to_mlp_trainer(self):
        """树晋升后只能重新拟合树或保留父模型，避免错误加载权重。"""
        proposal = {"action": "Train", "reason": "错误地转回 MLP",
                    "model_type": "baseline-mlp", "epochs": 2, "learning_rate": .001,
                    "batch_size": 32, "pool_mode": "all-untrained"}
        with self.assertRaisesRegex(ValueError, "只能继续拟合 C 树"):
            validate_plan(proposal, {"data_roles": {"pending_train": 20, "gate": 10}},
                          {"profile": "C", "task": "regression",
                           "parent_model_type": "c-l-tree"})

    def test_tree_candidate_uses_sdk_round_frames(self):
        """训练、上传和 gate 均通过 SDK 帧，晋升结果由门控独立决定。"""
        groups = {}  # 取两台公开发动机，避免同一设备同时进入训练和 gate。
        with (baseline_fixture_root("C") / "public" / "train.jsonl").open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                match = re.match(r"^(fd\d+_train_u\d+)_c", row["id"])
                if match:
                    groups.setdefault(match.group(1), []).append(row)
                if len(groups) >= 2 and all(len(rows) >= 60 for rows in groups.values()):
                    break
        visible_rows = [row for rows in list(groups.values())[:2] for row in rows[:60]]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            platform = SimulatedPlatform("C", [visible_rows], [], Path(temporary) / "platform",
                                         model_action="Train")
            original_model = platform._model

            def propose_tree(frame, start):
                """只把模拟方案中的模型类型改为树，其他帧仍由原模拟网关处理。"""
                response = original_model(frame, start)
                message = response["response"]["choices"][0]["message"]
                proposal = json.loads(message["content"])
                if proposal.get("action") == "Train" and "epochs" in proposal:
                    proposal.update(model_type="c-l-tree", epochs=3, learning_rate=.05)
                    message["content"] = json.dumps(proposal, ensure_ascii=False)
                return response

            with patch.object(platform, "_model", side_effect=propose_tree), patch.dict(
                    os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard",
                                 "ZHIXUN_SPLIT_MODE": "structure-aware",
                                 "ZHIXUN_STAGED_DECISION": "1", "ZHIXUN_GATE_REVIEW": "model"}):
                platform.run_round(1)
            state = json.loads((platform.saved_state / "zhixun_state.json").read_text(encoding="utf-8"))
            trials = state["events"][0]["trial_results"]
            completed = [trial for trial in trials if trial.get("candidate_artifact_id")]
            self.assertTrue(completed)
            self.assertEqual(completed[0]["plan"]["model_type"], "c-l-tree")
            self.assertEqual(state["last_round"], 1)


if __name__ == "__main__":
    unittest.main()
