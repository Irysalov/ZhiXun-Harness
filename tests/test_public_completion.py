"""检验公开 A 研究角色、部分类别退化判断与最差设备门控。"""

import json
from pathlib import Path
import tempfile
import unittest

from zhixun_harness.common import digest_file
from zhixun_harness.data.public_stream import prepare_research_stream, split_visible_roles
from zhixun_harness.strategy.policy import assess_warnings, propose_plan
from zhixun_harness.verifier.gate import decide
from test_stream import _fixture, _row, _rows


class PublicCompletionTests(unittest.TestCase):
    """只测会造成训练/门控泄漏或永久 NoTrain 的边界。"""

    def test_b_groups_keep_one_role_through_cumulative_rounds(self):
        """三根新轴承按整组固定用途，最大组训练，历史重发不改角色。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            package = baseline / "bearing"
            old = [json.loads(line) for name in ("train", "validation")
                   for line in (package / "public" / f"{name}.jsonl").read_text().splitlines()]
            new = ([_row("b1", "Bearing1_5", 10)] +
                   [_row(f"b2-{index}", "Bearing2_5", 10) for index in range(4)] +
                   [_row(f"b3-{index}", "Bearing3_5", 10) for index in range(2)])
            source = root / "converted" / "B"
            _rows(source / "all.jsonl", old + new)
            (source / "manifest.json").write_text(json.dumps({"task_id": "B",
                "conversion_verified": True, "output_sha256": digest_file(source / "all.jsonl")}), encoding="utf-8")
            manifest = prepare_research_stream("B", baseline, config, root / "converted",
                                               root / "research", rounds=3)
            self.assertEqual(manifest["roles"], {"bearing:Bearing1_5": "selection",
                                                  "bearing:Bearing2_5": "train",
                                                  "bearing:Bearing3_5": "gate"})
            for item in manifest["snapshots"]:
                rows = [json.loads(line) for line in Path(item["path"]).read_text().splitlines()]
                parts = split_visible_roles(rows, manifest, "B")
                self.assertEqual(sum(len(part) for part in parts.values()), len(rows))
                self.assertFalse({row["id"] for row in parts["train"]} &
                                 {row["id"] for row in parts["selection"] + parts["gate"]})

    def test_a_partial_class_batch_can_trigger_candidate(self):
        """新气体批次缺少第六类时仍按已出现类别比较退化。"""
        spec = {"task_id": "A", "task": "classification", "metric": "macro_f1",
                "classes": ["a", "b", "c"]}
        evidence = {"task_id": "A", "new_rows": 20, "groups": ["batch:3"],
                    "class_support": {"a": 10, "b": 10}, "selection_reference": 0.8,
                    "selection_class_f1": {"a": 0.9, "b": 0.9, "c": 0.6},
                    "current_metrics": {"macro_f1": 0.5, "class_f1": {"a": 0.6, "b": 0.6, "c": 0}},
                    "mean_feature_shift": 1.0}
        profile = {"learning_rate": 0.001, "batch_size": 32}
        plan = propose_plan(evidence, profile, spec)
        self.assertEqual(plan["action"], "Train")

    def test_input_shift_alone_records_warning_without_training(self):
        """K-S 告警不能替代已有标签的性能退化证据。"""
        spec = {"task_id": "B", "task": "regression", "metric": "rmse"}
        evidence = {"task_id": "B", "round_id": "round-01", "new_rows": 20,
                    "groups": ["bearing:new"], "class_support": None,
                    "current_metrics": {"rmse": 10.0}, "selection_reference": 10.0,
                    "reference_checkpoint_sha256": "sha256:parent",
                    "batch_ks_drift": {"status": "tested", "is_drift": True,
                                       "drifted_feature_indices": [0]}}
        evidence["warnings"] = assess_warnings(evidence, spec)
        plan = propose_plan(evidence, {"learning_rate": 0.001, "batch_size": 32}, spec)
        self.assertEqual(evidence["warnings"]["input_ks"]["level"], "warning")
        self.assertEqual(plan["action"], "NoTrain")
        self.assertEqual(plan["warning_round_ids"], [])

    def test_light_degradation_needs_corroborrating_input_warning(self):
        """轻度监督退化只在本批 K-S 同时报警时训练。"""
        spec = {"task_id": "B", "task": "regression", "metric": "rmse"}
        evidence = {"task_id": "B", "round_id": "round-01", "new_rows": 20,
                    "groups": ["bearing:new"], "class_support": None,
                    "current_metrics": {"rmse": 10.7}, "selection_reference": 10.0,
                    "reference_checkpoint_sha256": "sha256:parent",
                    "batch_ks_drift": {"status": "tested", "is_drift": False,
                                       "drifted_feature_indices": []}}
        profile = {"learning_rate": 0.001, "batch_size": 32}
        self.assertEqual(propose_plan(evidence, profile, spec)["action"], "NoTrain")
        evidence["batch_ks_drift"]["is_drift"] = True
        evidence["batch_ks_drift"]["drifted_feature_indices"] = [0]
        plan = propose_plan(evidence, profile, spec)
        self.assertEqual(plan["action"], "Train")
        self.assertEqual(plan["warning_round_ids"], ["round-01"])

    def test_ablation_modes_use_only_their_selected_training_signal(self):
        """四组消融只改变训练触发信号，参数和标签覆盖要求保持一致。"""
        spec = {"task_id": "B", "task": "regression", "metric": "rmse"}
        profile = {"learning_rate": 0.001, "batch_size": 32}
        evidence = {"task_id": "B", "round_id": "round-01", "new_rows": 20,
                    "groups": ["bearing:new"], "class_support": None,
                    "current_metrics": {"rmse": 10.7}, "selection_reference": 10.0,
                    "reference_checkpoint_sha256": "sha256:parent",
                    "batch_ks_drift": {"status": "tested", "is_drift": True,
                                       "drifted_feature_indices": [0]}}
        expected = {"combined": "Train", "performance-only": "NoTrain",
                    "ks-only": "Train", "always-train": "Train"}
        for mode, action in expected.items():
            with self.subTest(mode=mode):
                plan = propose_plan(evidence, profile, spec, decision_mode=mode)
                self.assertEqual(plan["action"], action)
                if action == "Train":
                    self.assertEqual(plan["parameters"], {"epochs": 1,
                        "learning_rate": 0.001, "batch_size": 32})
                    self.assertEqual(plan["warning_round_ids"], ["round-01"])
        evidence["current_metrics"]["rmse"] = 10.0
        self.assertEqual(propose_plan(evidence, profile, spec,
                                     decision_mode="combined")["action"], "NoTrain")
        self.assertEqual(propose_plan(evidence, profile, spec,
                                     decision_mode="ks-only")["action"], "Train")
        evidence["batch_ks_drift"].update(status="disabled", is_drift=None)
        self.assertEqual(propose_plan(evidence, profile, spec,
                                     decision_mode="ks-only")["action"], "NoTrain")
        self.assertEqual(propose_plan(evidence, profile, spec,
                                     decision_mode="always-train")["action"], "Train")
        evidence["new_rows"] = 3
        self.assertEqual(propose_plan(evidence, profile, spec,
                                     decision_mode="always-train")["action"], "NoTrain")

    def test_refined_rule_requires_coverage_or_repeated_evidence(self):
        """拒绝单批轻微波动；严重退化及连续退化仍能启动续训。"""
        spec = {"task_id": "C", "task": "regression", "metric": "rmse"}
        profile = {"learning_rate": 0.001, "batch_size": 32}
        evidence = {"task_id": "C", "round_id": "round-02", "new_rows": 100,
                    "groups": ["engine:1", "engine:2", "engine:3"], "class_support": None,
                    "current_metrics": {"rmse": 112.0}, "selection_reference": 100.0,
                    "reference_checkpoint_sha256": "sha256:parent",
                    "batch_ks_drift": {"status": "tested", "is_drift": False,
                                       "drifted_feature_indices": []}}
        self.assertEqual(propose_plan(evidence, profile, spec,
                                      decision_mode="refined")["action"], "NoTrain")
        experience = {"task_id": "C", "scope": "committed_non_gate_facts", "history": [{
            "round_id": "round-01", "reference_checkpoint_sha256": "sha256:parent",
            "warnings": {"supervised": {"level": "warning"}}}]}
        plan = propose_plan(evidence, profile, spec, experience,
                            decision_mode="refined", pool_mode="warning-window")
        self.assertEqual(plan["action"], "Train")
        self.assertEqual(plan["warning_round_ids"], ["round-01", "round-02"])
        self.assertEqual(plan["parameters"], {"epochs": 1, "learning_rate": 0.001,
                                              "batch_size": 32})
        evidence["current_metrics"]["rmse"] = 135.0
        self.assertEqual(propose_plan(evidence, profile, spec,
                                      decision_mode="refined")["action"], "Train")
        evidence["new_rows"] = 15
        self.assertEqual(propose_plan(evidence, profile, spec,
                                      decision_mode="refined")["action"], "NoTrain")

    def test_gate_rejects_worse_device_despite_overall_rmse_gain(self):
        """候选总体误差下降但原来良好的设备明显退化时保留父模型。"""
        spec = {"task_id": "B", "task": "regression", "metric": "rmse", "unit": "minutes"}
        rows = [_row("a", "old-good", 0), _row("b", "old-bad", 10)]
        parent = [{"outputs": {"value": 0}}, {"outputs": {"value": 0}}]
        candidate = [{"outputs": {"value": 3}}, {"outputs": {"value": 10}}]
        decision = decide(spec, rows, parent, candidate, {"training_seconds": 1}, 600)
        self.assertGreater(decision["gain"], 0)
        self.assertFalse(decision["accepted"])
        self.assertEqual(decision["reason"], "worst gate group regressed")


if __name__ == "__main__":
    unittest.main()
