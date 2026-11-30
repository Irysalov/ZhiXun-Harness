"""验证样本角色、公开投影核验及模拟宿主的模型调用边界。"""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import (PYTRIO_MODEL_ID, PYTRIO_MODEL_IDS, SimulatedPlatform, _ChunkedUpload, baseline_fixture_root,
                            Round, source_manifest, verify_local_sources)  # noqa: E402
from simulator.audit import RoundAudit  # noqa: E402
from simulator.experiments import (_group, b_platform_sparse_batches, device_trajectory_batches,
                                   grouped_arrival_batches, load_public,
                                   score_group_names)  # noqa: E402
from simulator.run import prepare_snapshots  # noqa: E402
from zhixun_sdk.analysis_tools import _regression_analysis  # noqa: E402
from zhixun_sdk.data_roles import (RoundData, assign_structured_roles, default_mode,
                                   bearing_id_visibility, split_round)  # noqa: E402
from zhixun_sdk.experience import model_experience, summarize_round  # noqa: E402
from zhixun_sdk.industrial import FeatureCache, load_model, original_modules, predict_rows  # noqa: E402
from zhixun_sdk.improver import request_plan, validate_plan  # noqa: E402
from zhixun_sdk.monitoring import (available_monitoring_history, evidence,
                                   performance_history_settings, recent_reference_rows,
                                   select_performance_history, training_permission)  # noqa: E402
from zhixun_sdk.platform_data import PublicData, receive_public  # noqa: E402
from zhixun_sdk.strategy import (STRATEGY_VERSION, build_context, round_time_budget,
                                 staged_decision_enabled)  # noqa: E402
from zhixun_sdk.system_state import digest, save_state  # noqa: E402
from zhixun_sdk.successor import finish_round  # noqa: E402
from zhixun_sdk.target import build_training_pool, candidate_fingerprint  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate, verify_candidate  # noqa: E402


class RemainingLifeAnalysisTests(unittest.TestCase):
    """检查寿命分段诊断只读取当前公开监测行的标签与父模型预测。"""

    def test_c_reports_opposite_biases_and_device_difference(self):
        """整体误差会掩盖高寿命低估和低寿命高估，设备差异也不能省略。"""
        rows = ([{"id": f"fd001_train_u0001_c{cycle}", "answer": 200}
                 for cycle in range(1, 21)] +
                [{"id": f"fd001_train_u0002_c{cycle}", "answer": 200}
                 for cycle in range(1, 21)] +
                [{"id": f"fd001_train_u0003_c{cycle}", "answer": 20}
                 for cycle in range(1, 21)])
        outputs = ([{"outputs": {"value": 100}} for _ in range(20)] +
                   [{"outputs": {"value": 210}} for _ in range(20)] +
                   [{"outputs": {"value": 40}} for _ in range(20)])
        analysis = _regression_analysis("C", rows, outputs)["life_range_errors"]
        self.assertEqual(analysis["high_rul"]["signed_bias_pred_minus_true"], -45)
        self.assertEqual(analysis["low_rul"]["signed_bias_pred_minus_true"], 20)
        self.assertEqual(analysis["high_rul_device_summary"]["eligible_devices"], 2)
        self.assertEqual(analysis["high_rul_device_summary"]["lowest_signed_bias_devices"][0][
            "signed_bias_pred_minus_true"], -100)
        self.assertEqual(analysis["high_rul_device_summary"]["highest_signed_bias_device"][
            "signed_bias_pred_minus_true"], 10)
        self.assertNotIn("life_range_errors", _regression_analysis("B", rows, outputs))

    def test_c_marks_short_or_empty_monitor_range_insufficient(self):
        """缺少足够标签时返回不足，而非误判为没有高寿命偏差。"""
        rows = [{"id": "fd001_train_u0001_c1", "answer": 200}]
        outputs = [{"outputs": {"value": 100}}]
        analysis = _regression_analysis("C", rows, outputs)["life_range_errors"]
        self.assertEqual(analysis["high_rul"]["status"], "insufficient")
        self.assertEqual(analysis["low_rul"]["status"], "insufficient")
        self.assertEqual(_regression_analysis("C", [], [])["life_range_errors"]["rows"], 0)


class DataRoleTests(unittest.TestCase):
    """只测角色决策和累计恢复，不调用工业模型或平台网络。"""

    def test_rollback_defaults_are_task_specific(self):
        """A 保留额外训练判断，B/C 回到单阶段；C 采用原稳定划分。"""
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual([default_mode(task) for task in "ABC"],
                             ["structure-aware", "structure-aware", "structure-aware"])
            self.assertEqual([staged_decision_enabled(task) for task in "ABC"],
                             [True, False, False])

    def test_bearing_id_visibility_uses_only_public_fields(self):
        """统计可解析的公开 ID，并明确区分训练 ID 与预测输入。"""
        rows = [
            {"id": "xjtu_Bearing1_5_s000001", "inputs": {"features": [1]}},
            {"id": "xjtu_Bearing1_5_s000002", "inputs": {"features": [2]}},
            {"id": "opaque-3", "inputs": {"features": [3], "device_id": "private"}},
        ]
        visibility = bearing_id_visibility(rows, rows[1:])
        self.assertEqual(visibility["cumulative_rows_with_bearing_id"], 2)
        self.assertEqual(visibility["new_rows_with_bearing_id"], 1)
        self.assertEqual(visibility["distinct_visible_bearings"], 1)
        self.assertEqual(visibility["explicit_device_fields_in_inputs"], ["device_id"])
        self.assertFalse(visibility["predict_sample_id_available_in_sdk"])
        self.assertNotIn("Bearing1_5", json.dumps(visibility))
        self.assertNotIn("private", json.dumps(visibility))

    def test_bearing_visibility_is_in_finish_record_configuration(self):
        """训练和不训练的完成帧都能把简短统计送入平台报告。"""
        received = []
        rnd = SimpleNamespace(call_ids=["model-call-1"],
                              finish=lambda **kwargs: received.append(kwargs))
        visibility = bearing_id_visibility(
            [{"id": "xjtu_Bearing2_5_s000001", "inputs": {"features": [1]}}], [])
        finish_round(rnd, "baseline", None, "保留父模型", [], visibility)
        self.assertEqual(received[0]["configuration"]["device_id_visibility"], visibility)
        self.assertEqual(received[0]["model_call_ids"], ["model-call-1"])

    def test_default_split_uses_new_rows(self):
        """B 的公开 ID 不含轴承号时，自动退回稳定的七三抽样。"""
        rows = [{"id": f"sample-{index:02d}"} for index in range(20)]
        state = {}
        with patch.dict(os.environ, {}, clear=True):
            divided = split_round("B", 2, state,
                                  PublicData(rows, [], rows, rows), [])
        self.assertEqual(divided.role_summary["mode"], "structure-aware")
        self.assertEqual(divided.role_summary["structure_status"], "unrecognized_ids")
        self.assertEqual((len(divided.training_rows), len(divided.monitor_rows),
                          len(divided.pending_training_rows)), (14, 14, 14))
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (0, 6))
        self.assertFalse({row["id"] for row in divided.training_rows} &
                         ({row["id"] for row in divided.selection_rows} |
                          {row["id"] for row in divided.gate_rows}))

    def test_b_default_time_blocks_follow_next_fraction(self):
        """B 可解析轴承号时留时间间隔，下一轮比例会改变训练时点数。"""
        rows = [{"id": f"xjtu_Bearing1_5_s{number:06d}"} for number in range(1, 41)]
        with patch.dict(os.environ, {}, clear=True):
            default = split_round("B", 1, {}, PublicData(rows, [], rows, rows), [])
            adjusted = split_round("B", 1, {"next_train_fraction": .5},
                                   PublicData(rows, [], rows, rows), [])
        self.assertEqual(default.role_summary["structure_status"], "applied")
        self.assertEqual((len(default.training_rows), len(default.gate_rows)), (26, 10))
        self.assertEqual((len(adjusted.training_rows), len(adjusted.gate_rows)), (18, 18))
        self.assertEqual(default.role_summary["unused"], 4)
        self.assertEqual(default.role_summary["new_unused"], 4)

    def test_next_round_uses_previously_selected_train_fraction(self):
        """模型本轮设定的比例只改变后续首次到达行的角色。"""
        rows = [{"id": f"new-{index}"} for index in range(20)]
        state = {"next_train_fraction": .5}
        with patch.dict(os.environ, {}, clear=True):
            divided = split_round("B", 2, state, PublicData(rows, [], rows, rows), [])
        self.assertEqual((len(divided.monitor_rows), len(divided.gate_rows)), (10, 10))
        self.assertEqual(divided.role_summary["train_fraction"], .5)

    def test_fixed_validation_remains_selectable(self):
        """显式选择旧分支时，全部新行仍可训练。"""
        rows = [{"id": f"sample-{index:02d}"} for index in range(20)]
        validation = [{"id": f"validation-{index}"} for index in range(4)]
        with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "fixed-validation"}):
            divided = split_round("B", 2, {},
                                  PublicData(rows, validation, rows, rows), [])
        self.assertEqual(divided.role_summary["mode"], "fixed-validation")
        self.assertEqual(len(divided.training_rows), len(rows))
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (2, 2))

    def test_first_batch_is_split_and_monitored(self):
        """基线旧行不下发时，首轮全部 train 都是新到样本。"""
        rows = [{"id": f"sample-{index:02d}"} for index in range(20)]
        validation = [{"id": f"validation-{index}"} for index in range(4)]
        with patch.dict(os.environ, {}, clear=True):
            divided = split_round("B", 1, {},
                                  PublicData(rows, validation, rows, rows), [])
        self.assertEqual(len(divided.monitor_rows), 14)
        self.assertEqual(len(divided.training_rows), 14)
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (0, 6))

    def test_small_new_batch_does_not_borrow_old_validation(self):
        """新批不足以形成留出集时，默认保留空集，不借用旧验证行。"""
        rows = [{"id": f"sample-{index}"} for index in range(4)]
        old_validation = [{"id": f"old-{index}"} for index in range(10)]
        with patch.dict(os.environ, {}, clear=True):
            divided = split_round("B", 1, {},
                                  PublicData(rows, old_validation, rows, rows), [])
        self.assertEqual((len(divided.selection_rows), len(divided.gate_rows)), (0, 1))
        self.assertEqual(len(divided.monitor_rows), 3)

    def test_simulator_first_round_excludes_baseline_train(self):
        """模拟平台的首轮 train 只含第一批新行，不混入基线已训数据。"""
        stream_dir = SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1"
        snapshots, validation = prepare_snapshots("B", stream_dir, 2)
        first_batch = {row["id"] for row in snapshots[0]}
        baseline_ids = {row["id"] for row in load_public("B")[0]}
        self.assertTrue(first_batch)
        self.assertFalse(first_batch & baseline_ids)
        self.assertLess(len(snapshots[0]), len(snapshots[1]))
        self.assertEqual(validation, [])

    def test_b_temporal_boundaries_have_gaps(self):
        rows = [{"id": f"xjtu_Bearing1_5_s{number:06d}"} for number in range(1, 41)]
        roles = assign_structured_roles("B", rows)
        self.assertEqual(roles[rows[0]["id"]], "unused")
        self.assertEqual(roles[rows[1]["id"]], "train")
        self.assertEqual(roles[rows[14]["id"]], "unused")
        self.assertEqual(roles[rows[15]["id"]], "gate")
        self.assertEqual(roles[rows[17]["id"]], "gate")
        self.assertEqual(roles[rows[18]["id"]], "gate")
        self.assertEqual(roles[rows[20]["id"]], "unused")

    def test_c_engine_role_persists_when_more_cycles_arrive(self):
        initial = [{"id": f"fd001_train_u{unit:04d}_c{cycle:05d}"}
                   for unit in range(1, 11) for cycle in (1, 2)]
        validation = [{"id": f"v{index}"} for index in range(4)]
        state = {}
        with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "structure-aware"}):
            divided = split_round("C", 2, state,
                                  PublicData(initial, validation, initial, initial), [])
            heldout = state["heldout_roles"].copy()
            self.assertTrue(divided.gate_rows)
            self.assertFalse(divided.selection_rows)
            self.assertFalse(set(heldout) & {row["id"] for row in divided.training_rows})
            self.assertFalse(set(heldout) & {row["id"] for row in divided.pending_training_rows})
            later = [{"id": f"fd001_train_u{unit:04d}_c00003"} for unit in range(1, 11)]
            expanded = initial + later
            divided = split_round("C", 3, state,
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

    def test_c_single_engines_across_rounds_eventually_create_gate(self):
        """每批仅一台新发动机时，第二批也能建立与训练设备隔离的 gate。"""
        first = [{"id": "fd001_train_u0001_c00001"}]
        second = [{"id": "fd001_train_u0002_c00001"}]
        first_roles = assign_structured_roles("C", first)
        previous = {"fd001:0001": first_roles[first[0]["id"]]}
        second_roles = assign_structured_roles("C", second, prior_engine_roles=previous)
        self.assertEqual(first_roles[first[0]["id"]], "train")
        self.assertEqual(second_roles[second[0]["id"]], "gate")

    def test_c_structured_gate_covers_uneven_fd_subsets_across_rounds(self):
        """多工况发动机数量不均时，累计 gate 覆盖四个 FD 且整机角色固定。"""
        prior = {}  # 已分配发动机身份到训练或 gate 的角色，模拟跨轮状态。
        allocated = {}  # 记录两轮所有样本的用途，检查不发生跨用途复用。
        for counts in ({"fd001": 2, "fd002": 4, "fd003": 1, "fd004": 3},
                       {"fd001": 2, "fd002": 4, "fd003": 1, "fd004": 3}):
            rows = []  # 每台新发动机只取一个循环，便于直接核对设备角色。
            for subset, count in counts.items():
                start = 1 + sum(device.startswith(subset + ":") for device in prior)
                rows.extend({"id": f"{subset}_train_u{unit:04d}_c00001"}
                            for unit in range(start, start + count))
            roles = assign_structured_roles("C", rows, prior_engine_roles=prior)
            self.assertIsNotNone(roles)
            for row in rows:
                identity = row["id"]
                device = identity.rsplit("_c", 1)[0].replace("_train_u", ":")
                self.assertNotIn(device, prior)
                prior[device] = roles[identity]
                allocated[identity] = roles[identity]
        gate_subsets = {device.split(":", 1)[0] for device, role in prior.items()
                        if role == "gate"}
        train_subsets = {device.split(":", 1)[0] for device, role in prior.items()
                         if role == "train"}
        self.assertEqual(gate_subsets, {"fd001", "fd002", "fd003", "fd004"})
        self.assertEqual(train_subsets, gate_subsets)
        self.assertEqual(len(allocated), len(prior))

    def test_ks_reference_uses_recent_arrivals_across_parent_changes(self):
        """K-S 参考按到达轮次选择，不因父模型续训后训练池变化而改变。"""
        rows = [{"id": f"round-{round_index}-{position}"}
                for round_index in (1, 2, 4, 7) for position in range(3)]
        first_seen = {row["id"]: int(row["id"].split("-")[1]) for row in rows}
        reference, source = recent_reference_rows(rows, first_seen, 8)
        self.assertEqual(source, "recent_arrivals")
        self.assertEqual({first_seen[row["id"]] for row in reference}, {4, 7})
        initial, source = recent_reference_rows(rows[:3], first_seen, 1)
        self.assertEqual((initial, source), ([], "no_history"))
        first_reference, source = recent_reference_rows(rows, first_seen, 2)
        self.assertEqual(source, "recent_arrivals")
        self.assertEqual({first_seen[row["id"]] for row in first_reference}, {1})

    def test_performance_history_keeps_all_eligible_rows_and_selects_recent_or_all(self):
        """可用历史完整保留；recent 仅限制本轮计算，all 使用全部既往批次。"""
        rows = [{"id": f"round-{number}-{position}"}
                for number in (1, 2, 3, 4, 5, 7) for position in range(11)]
        first_seen = {row["id"]: int(row["id"].split("-")[1]) for row in rows}
        available = available_monitoring_history(rows, first_seen, 7, 0)
        self.assertEqual({first_seen[row["id"]] for row in available}, {1, 2, 3, 4, 5})
        recent, recent_summary = select_performance_history(available, first_seen, "recent", 3)
        self.assertEqual(recent_summary["available_rounds"], [1, 2, 3, 4, 5])
        self.assertEqual(recent_summary["selected_rounds"], [3, 4, 5])
        self.assertEqual({first_seen[row["id"]] for row in recent}, {3, 4, 5})
        full, full_summary = select_performance_history(available, first_seen, "all", 3)
        self.assertEqual(full_summary["selected_rounds"], [1, 2, 3, 4, 5])
        self.assertEqual(full, available)
        after_promotion = available_monitoring_history(rows, first_seen, 7, 5)
        self.assertEqual(after_promotion, [])
        self.assertEqual(available_monitoring_history(rows, first_seen, 2, 0), rows[:11])
        with patch.dict(os.environ, {"ZHIXUN_PERFORMANCE_HISTORY_MODE": "recent",
                                 "ZHIXUN_PERFORMANCE_HISTORY_MAX_BATCHES": "2"}):
            self.assertEqual(performance_history_settings(), ("recent", 2))
        with patch.dict(os.environ, {"ZHIXUN_PERFORMANCE_HISTORY_MAX_BATCHES": "0"}):
            with self.assertRaisesRegex(ValueError, "正整数"):
                performance_history_settings()

    def test_supervised_evidence_compares_only_monitor_rows(self):
        """同一父模型比较历史监测行与本批新行，得到有时间含义的退化信号。"""
        older = [{"id": f"older-{index}", "answer": 0} for index in range(20)]
        recent = [{"id": f"recent-{index}", "answer": 0} for index in range(20)]
        predicted_ids = []  # 记录预测器实际收到的样本，确保没有读取留出数据。

        def predict_monitor(task_id, checkpoint, rows, feature_cache):
            """模拟同一父模型在近期批次误差变大的预测。"""
            predicted_ids.extend(row["id"] for row in rows)
            return [{"outputs": {"value": 2 if row["id"].startswith("recent") else 1}}
                    for row in rows]

        with (patch("zhixun_sdk.monitoring.ks_drift", return_value={"is_drift": False}),
              patch("zhixun_sdk.monitoring.analyze_visible_data", return_value={})):
            result = evidence("B", recent, [], older, "parent", [], predict_monitor)
            first_round = evidence("B", older, [], [], "parent", [], predict_monitor)
        self.assertEqual(result["supervised"]["level"], "drift")
        self.assertEqual((result["reference_metric"]["rmse"], result["supervised_metric"]["rmse"]),
                         (1, 2))
        self.assertEqual(set(predicted_ids), {row["id"] for row in older + recent})
        self.assertEqual(first_round["supervised"]["level"], "no_reference")

    def test_optional_program_training_threshold(self):
        """硬门槛仅在监测性能明确退化时放行，默认仍交给模型决定。"""
        evidence_data = {"new_rows": 25, "reference_rows": 50,
                         "supervised": {"level": "warning"}}
        self.assertTrue(training_permission(evidence_data, "model")["allowed"])
        self.assertFalse(training_permission(evidence_data, "performance-drift")["allowed"])
        evidence_data["supervised"]["level"] = "no_reference"
        self.assertFalse(training_permission(evidence_data, "performance-drift")["allowed"])
        evidence_data["supervised"]["level"] = "drift"
        self.assertTrue(training_permission(evidence_data, "performance-drift")["allowed"])
        with self.assertRaisesRegex(ValueError, "训练触发策略"):
            training_permission(evidence_data, "invalid")

    def test_a_compares_only_classes_present_in_both_monitor_windows(self):
        """A 的退化幅度只取两段都有足够标签的类别，避免类别构成变化误报警。"""
        classes = ["gas-a", "gas-b", "gas-c"]
        older = [{"id": f"older-{label}-{index}", "answer": label}
                 for label in classes[:2] for index in range(10)]
        recent = [{"id": f"recent-{label}-{index}", "answer": label}
                  for label in classes[1:] for index in range(10)]

        def predict_classes(task_id, checkpoint, rows, feature_cache):
            """对两段各自真实类别预测正确，只测试类别覆盖差异。"""
            return [{"outputs": [{"label": label, "score": int(label == row["answer"])}
                                 for label in classes]} for row in rows]

        with patch("zhixun_sdk.monitoring.ks_drift", return_value={"is_drift": False}), \
             patch("zhixun_sdk.monitoring.analyze_visible_data", return_value={}):
            result = evidence("A", recent, [], older, "parent", classes, predict_classes)
        self.assertEqual(result["supervised"]["level"], "no_reference")
        self.assertEqual(result["supervised"]["reason"], "class_overlap")
        self.assertEqual(result["supervised"]["drop"], None)


class PublicProjectionTests(unittest.TestCase):
    """验证轮次公开投影的变化不会影响累计训练数据校验。"""

    def test_current_validation_can_change_between_rounds(self):
        """更新验证投影摘要，同时保留已下发训练行的身份检查。"""
        train_row = {"id": "train-1", "inputs": {"x": 1}, "answer": 1}
        validation_row = {"id": "validation-2", "inputs": {"x": 2}, "answer": 2}
        data = SimpleNamespace(training_rows=lambda: iter([train_row]),
                               validation_rows=lambda: iter([validation_row]))
        rnd = SimpleNamespace(dataset_key="B", round_index=2, data=data)
        _, data_module = original_modules("B")
        expected_paths, _ = data_module.flatten(train_row["inputs"])
        parent = SimpleNamespace(meta={"paths": expected_paths})
        state = {"seen": {"train-1": digest(train_row)}, "validation_sha256": "old",
                 "historical_ids": [], "trained_ids": [], "first_seen": {}}
        with patch.object(data_module, "flatten", wraps=data_module.flatten) as flatten:
            public_data = receive_public(rnd, state, {}, parent, include_validation=True)
        self.assertEqual(flatten.call_count, 1, "未变化的旧训练行不应再次展开特征")
        self.assertEqual((public_data.training_rows, public_data.validation_rows,
                          public_data.newly_arrived_rows, public_data.pending_training_rows),
                         ([train_row], [validation_row], [], [train_row]))
        self.assertEqual(state["validation_sha256"], digest([validation_row]))

        changed_row = {**train_row, "answer": 3}
        changed_data = SimpleNamespace(training_rows=lambda: iter([changed_row]),
                                       validation_rows=lambda: iter([validation_row]))
        changed_round = SimpleNamespace(dataset_key="B", round_index=2, data=changed_data)
        with self.assertRaisesRegex(ValueError, "删除或修改"):
            receive_public(changed_round, state, {}, parent, include_validation=True)

    def test_default_projection_does_not_read_validation(self):
        """正式默认路径即使提供验证接口，也不读取其未知来源样本。"""
        train_row = {"id": "new-1", "inputs": {"x": 1}, "answer": 1}
        data = SimpleNamespace(training_rows=lambda: iter([train_row]),
                               validation_rows=lambda: (_ for _ in ()).throw(AssertionError("不应读取 validation")))
        rnd = SimpleNamespace(dataset_key="B", round_index=1, data=data)
        _, data_module = original_modules("B")
        expected_paths, _ = data_module.flatten(train_row["inputs"])
        parent = SimpleNamespace(meta={"paths": expected_paths})
        state = {"seen": {}, "historical_ids": [], "trained_ids": [], "first_seen": {}}
        public_data = receive_public(rnd, state, {}, parent)
        self.assertEqual(public_data.validation_rows, [])
        self.assertIsNone(state["validation_sha256"])

    def test_cached_features_match_original_prediction(self):
        """同一样本重复预测只展开一次，结果与未缓存的预测完全一致。"""
        baseline_root = baseline_fixture_root("B")
        checkpoint = baseline_root / "checkpoint.npz"
        with (baseline_root / "public" / "validation.jsonl").open(encoding="utf-8") as stream:
            original_row = json.loads(next(line for line in stream if line.strip()))
        row = {key: original_row[key] for key in ("id", "inputs", "answer")}
        feature_cache = FeatureCache(load_model("B", str(checkpoint)).meta["paths"])
        _, data_module = original_modules("B")
        with patch.object(data_module, "flatten", wraps=data_module.flatten) as flatten:
            first = predict_rows("B", checkpoint, [row], feature_cache)
            repeated = predict_rows("B", checkpoint, [row], feature_cache)
            self.assertEqual(flatten.call_count, 1)
            original = predict_rows("B", checkpoint, [row])
        self.assertEqual(first, repeated)
        self.assertEqual(first, original)


class SimulatedModelTests(unittest.TestCase):
    """只验证模拟宿主对真实模型请求的封装，不触发网络调用。"""

    def test_fallback_message_without_system_prompt_is_accepted(self):
        """早期错误的保留路径只发送 user 消息，宿主仍须返回调用回执。"""
        platform = object.__new__(SimulatedPlatform)
        platform.model_action = "NoTrain"
        platform.history = []
        frame = {"type": "model_request", "id": 1,
                 "messages": [{"role": "user", "content": "本轮工业数据处理失败。"}]}
        reply = platform._model(frame, {})
        self.assertEqual(reply["call_id"], "mock-1-1")
        self.assertEqual(reply["response"]["choices"][0]["message"]["content"], "已收到")

    def test_pytrio_reply_binds_prompt_and_keeps_provider_id(self):
        """两种模型都只附加一次官方提示，并保留可追溯调用号。"""
        platform = object.__new__(SimulatedPlatform)
        frame = {"type": "model_request", "id": 2,
                 "messages": [{"role": "system", "content": "选手规则"},
                              {"role": "user", "content": "本轮证据"}],
                 "max_tokens": 32, "temperature": 0}
        start = {"prompt": "官方任务", "run_id": "local", "dataset_key": "A"}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *_):
                return False

            def read(self):
                return b'{"id":"request-1","choices":[{"message":{"role":"assistant","content":"{}"}}]}'

        with patch.dict(os.environ, {"PYTRIO_API_KEY": "test-only-key"}):
            with patch("simulator.host.urllib.request.urlopen", return_value=FakeResponse()) as urlopen:
                for model_id in PYTRIO_MODEL_IDS:
                    with self.subTest(model_id=model_id):
                        platform.model_name = model_id
                        reply = platform._pytrio_response(frame, start)
                        sent = json.loads(urlopen.call_args.args[0].data)
                        self.assertEqual(sent["model"], model_id)
                        self.assertEqual(sent["messages"][0]["content"].count("官方任务"), 1)
                        self.assertTrue(sent["messages"][0]["content"].endswith("选手规则"))
                        self.assertEqual(sent["messages"][1]["content"], "本轮证据")
                        self.assertEqual(reply["call_id"], "pytrio-request-1")

    def test_pytrio_model_selection_is_limited_to_allowed_ids(self):
        """启动参数确定 SDK 所见模型名，模拟回复不能误用真实模型参数。"""
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            with patch.dict(os.environ, {"PYTRIO_API_KEY": "test-only-key"}):
                platform = SimulatedPlatform("A", [], [], Path(temporary) / "platform",
                                             model_action="PyTRiO", model_id="Qwen/Qwen3.5-4B")
                self.assertEqual(platform.model_name, "Qwen/Qwen3.5-4B")
                with self.assertRaisesRegex(ValueError, "允许的 PyTRiO 列表"):
                    SimulatedPlatform("A", [], [], Path(temporary) / "invalid",
                                      model_action="PyTRiO", model_id="unlisted/model")
            with self.assertRaisesRegex(ValueError, "仅真实 PyTRiO 模式"):
                SimulatedPlatform("A", [], [], Path(temporary) / "mock",
                                  model_action="NoTrain", model_id=PYTRIO_MODEL_ID)


class LocalAuditTests(unittest.TestCase):
    """逐轮审阅只观察模拟运行，不能改变平台确认或模型选择。"""

    @staticmethod
    def _public_rows(task: str) -> tuple[list[dict], list[dict]]:
        """首轮只下发第一批新行，默认没有基线旧验证投影。"""
        stream_dir = SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1"
        snapshots, validation = prepare_snapshots(task, stream_dir, 1)
        return snapshots[0], validation

    def test_no_train_round_produces_readable_and_structured_audit(self):
        """真实 SDK 帧走完后，平台确认和模型保留分别写入报告。"""
        train, validation = self._public_rows("A")
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("A", [train], validation, root, model_action="NoTrain")
            with patch.dict(os.environ, {"PYTRIO_API_KEY": "test-only-secret",
                                       "ZHIXUN_STAGED_DECISION": "0"}):
                result = platform.run_round(1)
            logs = root / "round-01" / "logs"
            summary = json.loads((logs / "summary.json").read_text(encoding="utf-8"))
            review = (logs / "review.md").read_text(encoding="utf-8")
            events = (logs / "events.jsonl").read_text(encoding="utf-8")
            self.assertEqual(result["selected_artifact_id"], "baseline")
            self.assertEqual(summary["platform_status"], "confirmed")
            self.assertEqual(summary["model_action"], "NoTrain")
            self.assertEqual(summary["decision"]["result"], "保留父模型")
            self.assertGreater(summary["monitoring"]["monitor_rows"], 0)
            self.assertEqual(summary["model_replies"][0]["purpose"], "首次方案")
            self.assertEqual(summary["plan_audit"]["attempts"][0]["validation"], "accepted")
            state = json.loads((root / "round-01" / "saved_state" / "zhixun_state.json").read_text(encoding="utf-8"))
            self.assertEqual(state["plan_traces"][0]["plan_requests"][0]["attempts"][0]["call_id"],
                             "mock-1-1")
            transcript = json.loads((logs / summary["model_replies"][0]["file"]).read_text(encoding="utf-8"))
            self.assertIn('"action": "NoTrain"',
                          transcript["response"]["choices"][0]["message"]["content"])
            self.assertIn("本轮新增", review)
            self.assertIn("## 模型回复", review)
            self.assertIn("model_calls/001.md", review)
            readable_reply = (logs / summary["model_replies"][0]["readable_file"]).read_text(encoding="utf-8")
            self.assertIn('"action": "NoTrain"', readable_reply)
            self.assertNotIn("决定依据：本轮不训练", review)
            self.assertIn("本轮及历史新数据留出", review)
            self.assertIn("保留父模型", (root / "review.md").read_text(encoding="utf-8"))
            self.assertNotIn("test-only-secret", events + review)
            self.assertNotIn("test-only-secret", json.dumps(transcript, ensure_ascii=False))
            self.assertNotIn("官方任务", events)

    def test_program_threshold_blocks_train_and_keeps_parent(self):
        """首轮无历史参照时，SDK 仍确认 Train 被拦截后的父模型决定。"""
        train, validation = self._public_rows("B")
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"  # 本测试的独立模拟平台目录。
            platform = SimulatedPlatform("B", [train], validation, root, model_action="Train")
            with patch.dict(os.environ, {"ZHIXUN_TRAIN_TRIGGER_POLICY": "performance-drift"}), \
                    patch("zhixun_sdk.runner.MIN_B_RECENT_GATE_ROWS", 1):
                result = platform.run_round(1)
            state = json.loads((root / "round-01" / "saved_state" /
                                "zhixun_state.json").read_text(encoding="utf-8"))
            event = state["events"][0]  # SDK 已提交并继承的首轮事实。
            self.assertEqual(result["selected_artifact_id"], "baseline")
            self.assertEqual(event["plan"]["action"], "Train")
            self.assertEqual(event["decision"], "Keep")
            self.assertEqual(event["trial_results"], [])
            self.assertEqual(event["training_permission"]["policy"], "performance-drift")
            self.assertFalse(event["training_permission"]["allowed"])
            self.assertIn("程序训练门槛未通过", event["reason"])

    def test_missing_platform_wall_seconds_still_trains_and_finishes(self):
        """官方 start 帧可不含 wall_seconds；训练与完成帧仍要正常走完。"""
        train, validation = self._public_rows("A")
        original_start = Round.start  # 保留 SDK 原入口，只模拟平台省略可选的时限字段。

        def start_without_wall_seconds(reader, writer):
            """让本轮 SDK 对象与真实缺字段帧一样返回 None。"""
            rnd = original_start(reader, writer)
            rnd.wall_seconds = None
            return rnd

        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("A", [train], validation, root, model_action="Train")
            with patch.object(Round, "start", side_effect=start_without_wall_seconds):
                result = platform.run_round(1)
            state = json.loads((root / "round-01" / "saved_state" /
                                "zhixun_state.json").read_text(encoding="utf-8"))
            self.assertEqual(round_time_budget(SimpleNamespace(wall_seconds=None))["source"],
                             "harness_default")
            self.assertEqual(result["configuration"]["action"], "Train")
            self.assertNotEqual(state["events"][-1]["decision"], "FallbackKeep")
            self.assertTrue(state["events"][-1]["trial_results"])

    def test_invalid_plan_keeps_both_raw_replies(self):
        """首次无效回复和格式修复回复逐次保存，最终方案仍显示为无。"""
        train, validation = self._public_rows("A")
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("A", [train], validation, root, model_action="InvalidPlan")
            with patch.dict(os.environ, {"ZHIXUN_STAGED_DECISION": "0"}):
                platform.run_round(1)
            logs = root / "round-01" / "logs"
            summary = json.loads((logs / "summary.json").read_text(encoding="utf-8"))
            self.assertIsNone(summary["plan"])
            self.assertEqual([item["purpose"] for item in summary["model_replies"]],
                             ["首次方案", "格式修复", "经验诊断"])
            self.assertEqual(len(summary["model_call_ids"]), 3)
            self.assertEqual([item["validation"] for item in summary["plan_audit"]["attempts"]],
                             ["rejected", "rejected"])
            for item in summary["model_replies"][:2]:
                transcript = json.loads((logs / item["file"]).read_text(encoding="utf-8"))
                self.assertEqual(transcript["response"]["choices"][0]["message"]["content"],
                                 "不是有效的方案 JSON")
                self.assertIn("不是有效的方案 JSON",
                              (logs / item["readable_file"]).read_text(encoding="utf-8"))

    def test_model_reply_files_redact_environment_key(self):
        """模型正文或失败信息回显密钥时，所有审阅文件都只能包含遮蔽文本。"""
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            logs = Path(temporary) / "logs"
            audit = RoundAudit(logs, task="A", round_index=1, model_name="mock",
                               model_action="NoTrain", parent_artifact_id="baseline",
                               cumulative_rows=1, newly_visible_rows=1, validation_rows=1)
            with patch.dict(os.environ, {"PYTRIO_API_KEY": "test-only-secret"}):
                audit.model_request({"id": 1, "messages": [{"role": "user", "content": "测试"}]})
                audit.model_response({"id": 1, "call_id": "mock-call",
                                      "response": {"choices": [{"message": {"content": "test-only-secret"}}]}})
                audit.save(audit.failed(RuntimeError("test-only-secret unavailable")))
            for path in logs.rglob("*"):
                if path.is_file():
                    self.assertNotIn("test-only-secret", path.read_text(encoding="utf-8"))

    def test_audit_write_error_does_not_change_round_decision(self):
        """本地磁盘日志异常时，SDK 的 round_ack 和父模型保留仍正常完成。"""
        train, validation = self._public_rows("A")
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            platform = SimulatedPlatform("A", [train], validation, Path(temporary) / "platform",
                                         model_action="NoTrain")
            with patch("simulator.host.RoundAudit.save", side_effect=OSError("audit unavailable")):
                result = platform.run_round(1)
            self.assertEqual(result["selected_artifact_id"], "baseline")
            self.assertEqual(platform.history[0]["selected_artifact_id"], "baseline")

    def test_failed_round_keeps_error_log_without_exposing_key(self):
        """模拟模型调用失败时，审阅日志保存原因且不泄露环境密钥。"""
        train, validation = self._public_rows("A")
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("A", [train], validation, root, model_action="NoTrain")
            with patch.dict(os.environ, {"PYTRIO_API_KEY": "test-only-secret"}):
                with patch.object(platform, "_model", side_effect=RuntimeError("test-only-secret unavailable")):
                    with self.assertRaisesRegex(RuntimeError, "test-only-secret unavailable"):
                        platform.run_round(1)
            summary_text = (root / "round-01" / "logs" / "summary.json").read_text(encoding="utf-8")
            summary = json.loads(summary_text)
            self.assertEqual(summary["platform_status"], "failed")
            self.assertEqual(summary["error"]["type"], "RuntimeError")
            self.assertNotIn("test-only-secret", summary_text)
            self.assertEqual(platform.parent_id, "baseline")

    def test_gate_rejection_keeps_parent_after_platform_confirmation(self):
        """候选已上传但开发 gate 拒绝时，审阅报告明确记录两种不同结果。"""
        train, validation = self._public_rows("B")
        arrivals = [{"id": f"audit-new-{index}", "inputs": row["inputs"], "answer": row["answer"]}
                    for index, row in enumerate(train[:50])]
        rejected_gate = {"accepted": False, "metric": "rmse", "parent": 1.0,
                         "candidate": 2.0, "gain": -1.0,
                         "forgotten_classes": [], "reason": "测试门控拒绝"}
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("B", [train, train + arrivals], validation, root,
                                         model_action="Train")
            platform.run_round(1)
            parent_before_second_round = platform.parent_id  # 首轮也可能采纳候选，第二轮应保留其真实父模型。
            with patch("zhixun_sdk.verifier.local_gate", return_value=rejected_gate):
                result = platform.run_round(2)
            summary = json.loads((root / "round-02" / "logs" / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(result["selected_artifact_id"], parent_before_second_round)
            self.assertEqual(summary["platform_status"], "confirmed")
            self.assertEqual(summary["decision"]["result"], "保留父模型")
            self.assertFalse(summary["gate"]["local"]["accepted"])
            self.assertIsNotNone(summary["gate"]["candidate_artifact_id"])
            self.assertIsNotNone(summary["training"])

    def test_rejected_trial_is_revised_from_same_parent(self):
        """首个候选被拒后，模型读到失败反馈并从同一父检查点再试一次。"""
        train, validation = self._public_rows("B")
        original_gate = local_gate
        attempts = []  # 记录本轮门控被调用次数；第一回只模拟拒绝。

        def reject_once(*args, **kwargs):
            """首个候选返回可审阅拒绝，第二个候选使用真实指标判断。"""
            result = original_gate(*args, **kwargs)
            attempts.append(result)
            return {**result, "accepted": False, "reason": "测试首次拒绝"} if len(attempts) == 1 else result

        def revise_after_rejection(frame, start):
            """模拟训练师看到首败后改变学习率，形成真正不同的第二个候选。"""
            reply = original_model(frame, start)
            user_text = next(item["content"] for item in reversed(frame["messages"])
                             if item["role"] == "user")
            try:
                context = json.loads(user_text)
            except json.JSONDecodeError:
                return reply
            if "previous_trial" in context and "base_training" in context:
                proposal = json.loads(reply["response"]["choices"][0]["message"]["content"])
                proposal["learning_rate"] /= 2
                proposal["reason"] = "首个候选未通过，降低学习率再试"
                reply["response"]["choices"][0]["message"]["content"] = json.dumps(proposal)
            return reply

        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("B", [train], validation, root, model_action="Train")
            original_model = platform._model
            with patch("zhixun_sdk.runner.MIN_B_RECENT_GATE_ROWS", 1), \
                    patch("zhixun_sdk.verifier.MIN_B_RECENT_GATE_ROWS", 1), \
                    patch.object(platform, "_model", side_effect=revise_after_rejection), \
                    patch("zhixun_sdk.verifier.local_gate", side_effect=reject_once):
                result = platform.run_round(1)
            state = json.loads((root / "round-01" / "saved_state" /
                                "zhixun_state.json").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(attempts), 2)
            self.assertEqual(result["selected_artifact_id"], "candidate-1-2")
            self.assertEqual(len(state["events"][-1]["trial_results"]), 2)
            self.assertEqual(len(state["plan_traces"][-1]["plan_requests"]), 2)
            reports = list((root / "round-01" / "workspace").glob("zhixun-*/trial-*/candidate/training.json"))
            parent_hashes = {json.loads(path.read_text(encoding="utf-8"))["parent_checkpoint_sha256"]
                             for path in reports}
            self.assertEqual(len(parent_hashes), 1)

    def test_duplicate_candidate_is_skipped_within_and_across_rounds(self):
        """同一父模型、训练池和参数在本轮与下一轮都只执行一次续训。"""
        train, validation = self._public_rows("A")
        actual_gate = local_gate

        def reject_candidate(*args, **kwargs):
            """保留真实门控指标，只强制拒绝以复核下一次同方案是否跳过训练。"""
            return {**actual_gate(*args, **kwargs), "accepted": False,
                    "reason": "测试门控拒绝"}

        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary) / "platform"
            platform = SimulatedPlatform("A", [train, train], validation, root,
                                         model_action="Train")
            with patch("zhixun_sdk.verifier.local_gate", side_effect=reject_candidate):
                first = platform.run_round(1)
                second = platform.run_round(2)
            first_state = json.loads((root / "round-01" / "saved_state" /
                                      "zhixun_state.json").read_text(encoding="utf-8"))
            second_state = json.loads((root / "round-02" / "saved_state" /
                                       "zhixun_state.json").read_text(encoding="utf-8"))
            first_trials = first_state["events"][-1]["trial_results"]
            second_trials = second_state["events"][-1]["trial_results"]
            self.assertEqual(first["selected_artifact_id"], "baseline")
            self.assertEqual(second["selected_artifact_id"], "baseline")
            self.assertEqual([trial.get("status") for trial in first_trials],
                             [None, "duplicate_candidate", "duplicate_candidate"], first_trials)
            self.assertEqual([trial["status"] for trial in second_trials],
                             ["duplicate_candidate"] * 3)
            self.assertTrue(all(trial["duplicate_of"] == {"round": 1, "attempt": 1}
                                for trial in second_trials))
            reports = list(root.glob("round-*/workspace/zhixun-*/trial-*/candidate/training.json"))
            self.assertEqual(len(reports), 1)


class SourceIdentityTests(unittest.TestCase):
    """本地运行必须能指出实际源码，并在混用项目副本时提前拒绝。"""

    def test_current_sources_have_a_reproducible_fingerprint(self):
        """清单记录选手入口与源码哈希，不依赖全局 PYTHONPATH。"""
        loaded = verify_local_sources(SDK_ROOT)
        manifest = source_manifest()
        self.assertEqual(manifest["loaded_modules"], loaded)
        self.assertEqual(Path(manifest["sdk_root"]), SDK_ROOT)
        self.assertIn("submission/contest_submission.py", manifest["source_sha256"])
        self.assertIn("simulator/host.py", manifest["source_sha256"])
        self.assertEqual(len(manifest["source_fingerprint"]), 64)

    def test_wrong_workspace_root_is_rejected(self):
        """误从原项目启动脚本时，显式工作区路径能立即发现错误。"""
        with self.assertRaisesRegex(RuntimeError, "错误的 SDK 副本"):
            verify_local_sources(SDK_ROOT.parent / "other-sdk")

    def test_foreign_submission_module_is_rejected(self):
        """即使入口正确，也不能从旧项目导入选手实现。"""
        foreign_file = SDK_ROOT.parent / "other-sdk" / "submission" / "contest_submission.py"
        with patch("simulator.host.contest_submission.__file__", str(foreign_file)):
            with self.assertRaisesRegex(RuntimeError, "contest_submission 从另一份项目加载"):
                verify_local_sources(SDK_ROOT)


class TrainingExtensionTests(unittest.TestCase):
    """核验新旧选样比例、AdamW 计算及 KL 续训的真实执行。"""

    def test_candidate_fingerprint_uses_effective_training_inputs_for_all_tasks(self):
        """三任务都按父权重、有序训练行与有效参数去重，文字理由不影响结果。"""
        rows = [{"id": "row-1", "answer": 1}, {"id": "row-2", "answer": 2}]
        plan = {"epochs": 5, "learning_rate": .001, "batch_size": 16,
                "optimizer": "AdamW", "weight_decay": .01,
                "regularization": "none", "regularization_strength": 0,
                "normalization_blend": 0, "reason": "首次方案"}
        with patch.dict(os.environ, {}, clear=True):
            for task_id in ("A", "B", "C"):
                with self.subTest(task=task_id):
                    signature = candidate_fingerprint(task_id, "parent-a", rows, plan)
                    self.assertEqual(signature, candidate_fingerprint(
                        task_id, "parent-a", rows,
                        {**plan, "reason": "换一种说法", "next_train_fraction": .5,
                         "requested_epochs": 999}))
                    self.assertEqual(signature, candidate_fingerprint(
                        task_id, "parent-a", rows,
                        {**plan, "pool_mode": "recent-three", "old_new_ratio": 1.0}))
                    self.assertNotEqual(signature, candidate_fingerprint(
                        task_id, "parent-b", rows, plan))
                    self.assertNotEqual(signature, candidate_fingerprint(
                        task_id, "parent-a", list(reversed(rows)), plan))
                    self.assertNotEqual(signature, candidate_fingerprint(
                        task_id, "parent-a", rows, {**plan, "learning_rate": .0005}))
            plain_b_signature = candidate_fingerprint("B", "parent-a", rows, plan)
            with patch.dict(os.environ, {"ZHIXUN_B_SEQUENCE_LENGTH": "5"}):
                self.assertNotEqual(plain_b_signature,
                                    candidate_fingerprint("B", "parent-a", rows, plan))

    def test_adaptive_normalization_keeps_parent_predictions_before_training(self):
        """三任务换算归一化后保留父预测、步数和可重载的优化器状态。"""
        features = np.asarray([[index / 5, (index % 4) / 3]
                               for index in range(16)], dtype=np.float64)
        for task_id in ("A", "B", "C"):
            with self.subTest(task=task_id):
                module, _ = original_modules(task_id)
                classification = task_id == "A"
                labels = (np.asarray([index % 2 for index in range(len(features))])
                          if classification else np.arange(len(features), dtype=np.float64) + 10)
                model = module.Model(
                    "classification" if classification else "regression",
                    ["feature-a", "feature-b"], ["gas-a", "gas-b"] if classification else [],
                    features, labels, hidden=4, seed=42, learning_rate=.01, batch_size=8)
                model.fit(features, labels, 1)
                parent_predictions = model.predict(features).copy()
                parent_steps = model.meta["steps"]
                new_features = features + np.asarray([.4, -.2])
                new_labels = labels if classification else labels + 3
                update = model.adapt_normalization(new_features, new_labels, .5)
                np.testing.assert_allclose(model.predict(features), parent_predictions, atol=1e-12)
                self.assertEqual(model.meta["steps"], parent_steps)
                self.assertEqual(model.meta["optimizer_reset_step"], parent_steps)
                self.assertTrue(update["optimizer_restarted"])
                self.assertTrue(all(not np.any(moment) for moment in model.first.values()))
                with tempfile.TemporaryDirectory(dir=SDK_ROOT) as directory:
                    checkpoint = Path(directory) / "checkpoint.npz"
                    model.save(checkpoint)
                    restored = module.Model.load(checkpoint)
                    np.testing.assert_allclose(restored.predict(features), parent_predictions, atol=1e-12)
                    restored.fit(new_features, new_labels, 1)
                    self.assertGreater(restored.meta["steps"], parent_steps)
                    self.assertTrue(np.isfinite(restored.predict(new_features)).all())

    def test_pool_ratio_selects_only_visible_old_and_new_rows(self):
        """旧/新比为 1 时精确回放对应数量，重新执行得到相同 ID。"""
        old = [{"id": f"old-{index}"} for index in range(20)]
        new = [{"id": f"new-{index}"} for index in range(10)]
        state = {"historical_ids": [row["id"] for row in old],
                 "first_seen": {row["id"]: 2 for row in new}, "events": []}
        plan = {"pool_mode": "all-untrained", "new_data_fraction": .5,
                "old_new_ratio": 1.0}
        first, summary = build_training_pool(old + new, new, state, plan, 2, "parent")
        second, _ = build_training_pool(old + new, new, state, plan, 2, "parent")
        self.assertEqual((summary["selected_old"], summary["selected_new"]), (5, 5))
        self.assertEqual([row["id"] for row in first], [row["id"] for row in second])
        self.assertFalse({row["id"] for row in first} - {row["id"] for row in old + new})

    def test_b_sequence_pool_selects_contiguous_old_and_new_segments(self):
        """部分回放跨轴承和寿命阶段取连续段，且只选合法已下发行。"""
        old = [{"id": f"xjtu_Bearing{bearing}_5_s{index:06d}"}
               for bearing in (1, 2) for index in range(1, 16)]
        new = [{"id": f"xjtu_Bearing{bearing}_5_s{index:06d}"}
               for bearing in (1, 2) for index in range(21, 36)]
        state = {"historical_ids": [row["id"] for row in old],
                 "first_seen": {row["id"]: 2 for row in new}}
        plan = {"pool_mode": "all-untrained", "new_data_fraction": .5,
                "old_new_ratio": 1.0}
        settings = {"ZHIXUN_B_CONTIGUOUS_REPLAY": "1", "ZHIXUN_B_SEQUENCE_LENGTH": "5"}
        with patch.dict(os.environ, settings):
            pool, summary = build_training_pool(old + new, new, state, plan, 2, "parent", task_id="B")
            repeated, _ = build_training_pool(list(reversed(old + new)), list(reversed(new)),
                                              state, plan, 2, "parent", task_id="B")
            full, full_summary = build_training_pool(
                old + new, new, state,
                {**plan, "new_data_fraction": 1, "old_new_ratio": None},
                2, "parent", task_id="B")
        self.assertEqual((summary["selected_old"], summary["selected_new"]), (15, 15))
        self.assertEqual((summary["old_sampling"], summary["new_sampling"]),
                         ("bearing-contiguous", "bearing-contiguous"))
        self.assertEqual({row["id"] for row in pool}, {row["id"] for row in repeated})
        for selected in (pool[:15], pool[15:]):
            for bearing in (1, 2):
                snapshots = sorted(int(row["id"].rsplit("_s", 1)[1]) for row in selected
                                   if f"Bearing{bearing}_5" in row["id"])
                longest = current = 0  # 最长连续快照数，用来确认有效的五步窗口。
                previous = None
                for snapshot in snapshots:
                    current = current + 1 if previous is not None and snapshot == previous + 1 else 1
                    longest = max(longest, current)
                    previous = snapshot
                self.assertGreaterEqual(longest, 5)
        self.assertEqual(full, old + new)
        self.assertEqual((full_summary["old_sampling"], full_summary["new_sampling"]),
                         ("all", "all"))

        with patch.dict(os.environ, settings):
            no_old, no_old_summary = build_training_pool(
                old + new, new, state, {**plan, "old_new_ratio": 0},
                2, "parent", task_id="B")
        self.assertEqual(len(no_old), 15)
        self.assertEqual(no_old_summary["old_sampling"], "none")

    def test_b_sequence_pool_falls_back_for_opaque_ids(self):
        """平台 ID 不含轴承编号时仍按旧哈希规则选样，不推测设备身份。"""
        old = [{"id": f"opaque-old-{index}"} for index in range(12)]
        new = [{"id": f"opaque-new-{index}"} for index in range(12)]
        state = {"historical_ids": [row["id"] for row in old],
                 "first_seen": {row["id"]: 2 for row in new}}
        plan = {"pool_mode": "all-untrained", "new_data_fraction": .5,
                "old_new_ratio": 1.0}
        with patch.dict(os.environ, {"ZHIXUN_B_CONTIGUOUS_REPLAY": "1",
                                 "ZHIXUN_B_SEQUENCE_LENGTH": "5"}):
            fallback, summary = build_training_pool(old + new, new, state, plan, 2,
                                                    "parent", task_id="B")
            other_task, other_summary = build_training_pool(old + new, new, state, plan, 2,
                                                            "parent", task_id="A")
        self.assertEqual(fallback, other_task)
        self.assertEqual((summary["old_sampling"], summary["new_sampling"]),
                         ("hash-unrecognized-id", "hash-unrecognized-id"))
        self.assertEqual(other_summary["old_sampling"], "hash")

    def test_adamw_decay_and_kl_fit_use_parent_state(self):
        """AdamW 只在权重上增加解耦衰减，KL 候选保留真实父模型继续训练。"""
        model_module, _ = original_modules("A")
        x = np.asarray([[index / 10, (index % 3) / 3] for index in range(12)], dtype=np.float64)
        y = np.asarray([index % 2 for index in range(12)], dtype=np.int64)

        def fresh_model():
            """产生相同初始参数和随机种子的两份工业模型。"""
            return model_module.Model("classification", ["a", "b"], ["gas-a", "gas-b"],
                                      x, y, hidden=4, seed=42, learning_rate=.01, batch_size=12)

        adam, adamw, teacher = fresh_model(), fresh_model(), fresh_model()
        original_weight = adam.params["w1"].copy()
        adam.meta.update(optimizer="Adam", weight_decay=0)
        adamw.meta.update(optimizer="AdamW", weight_decay=.1)
        adam.fit(x, y, 1)
        adamw.fit(x, y, 1)
        np.testing.assert_allclose(adamw.params["w1"] - adam.params["w1"],
                                   -.01 * .1 * original_weight, atol=1e-12)
        np.testing.assert_allclose(adamw.params["b1"], adam.params["b1"], atol=1e-12)
        teacher.meta.update(optimizer="AdamW", weight_decay=.01,
                            regularization="kl", regularization_strength=.5)
        teacher.fit(x, y, 1, parent_model=fresh_model())
        self.assertTrue(np.isfinite(teacher.predict(x)).all())

    def test_experience_does_not_claim_missing_class_improved(self):
        """gate 不含某类时，回流经验只能说明无法评估该类。"""
        evaluation = {"metric": "macro_f1", "parent": .4, "candidate": .7,
                      "gain": .3, "parent_metrics": {"accuracy": .5},
                      "candidate_metrics": {"accuracy": .8,
                                            "class_f1": {"gas-a": .9, "gas-b": 0},
                                            "class_support": {"gas-a": 10}}}
        event = {"round": 2, "trial_results": [{"attempt": 1, "accepted": True,
                                                 "evaluation": evaluation}],
                 "decision": "CandidateAccepted", "supervised_level": "no_reference"}

        def model(messages, **kwargs):
            """只选择程序列出的可核对线索。"""
            return SimpleNamespace(text=json.dumps({"hypothesis_codes": ["missing_gate_class"],
                                                    "next_adjustments": []}), call_id="mock-summary")

        summary, trace = summarize_round(SimpleNamespace(model=model, max_output_tokens=512), event)
        self.assertEqual(trace["validation"], "accepted")
        self.assertTrue(any("无法判断该类是否改善" in fact for fact in summary["observations"]))
        self.assertFalse(any("修复" in fact for fact in summary["observations"]))


class StrategyIsolationTests(unittest.TestCase):
    """旧状态也必须先过滤，才能进入后续轮次的模型提示。"""

    def test_b_prompt_identifies_last_real_trial_after_empty_rounds(self):
        """B 连续空轮之后仍引用真实完成的候选，不虚构上一轮 gate 失败。"""
        trial = {"attempt": 1, "candidate_artifact_id": "candidate-1",
                 "plan": {"action": "Train", "epochs": 50},
                 "evaluation": {"metric": "rmse", "parent": 100.0,
                                "candidate": 90.0, "gain": .1},
                 "recent_gate_check": {"status": "tested", "rows": 20,
                                       "gain": .08, "accepted": True}}
        events = [{"round": 1, "decision": "CandidateAccepted", "trial_results": [trial]}]
        events.extend({"round": number, "decision": "Keep", "trial_results": []}
                      for number in (2, 3, 4))
        rnd = SimpleNamespace(dataset_key="B", round_index=5, wall_seconds=600,
                              max_output_tokens=1024)
        evidence = {"supervised": {"level": "insufficient"},
                    "input_ks": {"is_drift": None}, "data_roles": {"mode": "structure-aware"},
                    "b_arrival_evidence": {"can_check_recent_gate": False}}
        context = build_context(rnd, evidence, events,
                                {"learning_rate": .001, "batch_size": 128}, {})
        self.assertEqual(context["last_completed_trial"]["round"], 1)
        self.assertEqual(context["last_completed_trial"]["trial"]["gate"]["gain"], .1)
        self.assertNotIn("candidate-1", json.dumps(context["recent_experience"], ensure_ascii=False))

    def test_gate_result_in_old_event_is_absent_from_model_context(self):
        """只回流显式的候选结果摘要，不回流旧事件中任意塞入的明细。"""
        previous_event = {"round": 1, "parent_sha256": "old-parent", "new_rows": 30,
                          "supervised_level": "warning", "ks_alarm": True,
                          "plan": {"action": "Train", "reason": "监测到性能下降"},
                          "selection_gain": -0.2, "decision": "Keep",
                          "reason": "GATE_PRIVATE_RESULT", "gate_metrics": {"rmse": 12345}}
        evidence = {"supervised": {"level": "insufficient"},
                    "input_ks": {"is_drift": False}, "parent_sha256": "current-parent"}
        rnd = SimpleNamespace(dataset_key="B", round_index=2, wall_seconds=600,
                              max_output_tokens=1024)
        context = build_context(rnd, evidence, [previous_event],
                                {"learning_rate": 0.001, "batch_size": 32}, {})
        visible = context["recent_experience"][0]
        self.assertEqual(set(visible), {"round", "new_rows", "supervised_level", "ks_alarm",
                                        "plan", "selection_gain", "decision", "execution",
                                        "trial_results"})
        self.assertNotIn("GATE_PRIVATE_RESULT", json.dumps(context, ensure_ascii=False))
        self.assertNotIn("12345", json.dumps(context, ensure_ascii=False))

    def test_blocked_train_is_not_returned_as_completed_training(self):
        """把被程序拦截的方案标成未执行，避免下一轮误认权重已更新。"""
        blocked_event = {"round": 1, "new_rows": 25, "supervised_level": "no_reference",
                         "ks_alarm": None, "plan": {"action": "Train", "normalization_blend": .5},
                         "decision": "Keep", "trial_results": [],
                         "training_permission": {"policy": "performance-drift", "allowed": False}}
        summary = model_experience([blocked_event])[0]  # 给下一轮模型的过滤后历史。
        self.assertEqual(summary["plan"]["action"], "Train")
        self.assertEqual(summary["execution"], {
            "status": "blocked_by_program", "attempts": 0,
            "completed_candidates": 0, "skipped_duplicates": 0,
            "model_promoted": False})
        self.assertEqual(summary["trial_results"], [])

        def model(messages, **kwargs):
            """让经验诊断仅返回空的合法原因选择。"""
            return SimpleNamespace(text='{"hypothesis_codes":[],"next_adjustments":[]}',
                                   call_id="blocked-summary")

        diagnosis, _ = summarize_round(SimpleNamespace(model=model, max_output_tokens=512),
                                       blocked_event)
        self.assertTrue(any("没有执行续训" in fact for fact in diagnosis["observations"]))

    def test_experience_prompt_keeps_results_without_repeating_long_reasons(self):
        """长理由留在审计事件，模型提示只接收参数、结果和最差设备。"""
        long_reason = "训练理由" * 1500
        trial = {"attempt": 1, "plan": {"action": "Train", "epochs": 50,
                                         "reason": long_reason},
                 "pool": {"selected_new": 100, "selected_old": 20},
                 "evaluation": {"metric": "rmse", "parent": 100.0,
                                "candidate": 95.0, "gain": .05},
                 "group_check": {"status": "tested", "group_macro_gain": .02,
                                 "worst_group_gain": -.08,
                                 "groups": {f"device-{index}": {"gain": -.01 * index}
                                            for index in range(20)}},
                 "verifier_review": {"action": "accept", "reason": long_reason},
                 "candidate_artifact_id": "candidate-1", "accepted": True}
        event = {"round": 1, "plan": trial["plan"], "decision": "CandidateAccepted",
                 "trial_results": [trial],
                 "analysis": {"observations": [long_reason],
                              "likely_causes": [{"code": "candidate_improved",
                                                 "evidence": "gate.rmse: 100 -> 95"}],
                              "next_adjustments": []}}
        compact = model_experience([event])[0]
        payload = json.dumps(compact, ensure_ascii=False)
        self.assertLess(len(payload), 1200)
        self.assertEqual(compact["trial_results"][0]["gate"]["candidate"], 95.0)
        self.assertEqual(len(compact["trial_results"][0]["group_check"]["worst_groups"]), 3)
        self.assertNotIn(long_reason, payload)

    def test_many_trials_keep_best_and_latest_in_prompt(self):
        """一轮有多项候选时保留最优与末次反馈，全部结果仍留在事件中。"""
        trials = [{"attempt": index, "plan": {"action": "Train", "epochs": index},
                   "evaluation": {"metric": "rmse", "gain": gain}}
                  for index, gain in enumerate((-.2, .04, -.1, -.3), start=1)]
        event = {"round": 1, "decision": "Keep", "trial_results": trials}
        short = model_experience([event])[0]
        self.assertEqual([item["attempt"] for item in short["trial_results"]], [2, 4])
        self.assertEqual(short["omitted_trials"], 2)
        self.assertEqual(short["execution"]["attempts"], 4)
        self.assertEqual(len(event["trial_results"]), 4)

    def test_inherited_state_redacts_local_api_key(self):
        """方案原文即使回显本地密钥，也不能把密钥带进下一轮状态。"""
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            work_dir = Path(temporary)

            def state_workspace(path):
                """模拟 SDK 为本轮状态建立可写副本目录。"""
                path.mkdir(parents=True)
                return path

            rnd = SimpleNamespace(state_workspace=state_workspace, save_state=lambda path: None)
            state = {"plan_traces": [{"raw_text": "local-test-secret"}],
                     "events": [{"reason": "local-test-secret"}]}
            with patch.dict(os.environ, {"PYTRIO_API_KEY": "local-test-secret"}):
                save_state(rnd, state, work_dir)
            stored = (work_dir / "state" / "zhixun_state.json").read_text(encoding="utf-8")
            self.assertNotIn("local-test-secret", stored)
            self.assertIn("[已隐藏密钥]", stored)

    def test_ks_alarm_alone_does_not_trigger_training(self):
        """K-S 与监督分级不作为 Train 的代码前置门槛。"""
        plan = {"action": "Train", "reason": "尝试修复弱类", "epochs": 2,
                "learning_rate": .003, "batch_size": 32, "pool_mode": "all-untrained"}
        for level, alarm in (("safe", False), ("drift", True), ("no_reference", None)):
            evidence = {"supervised": {"level": level}, "input_ks": {"is_drift": alarm},
                        "data_roles": {"pending_train": 10, "gate": 5}}
            self.assertEqual(validate_plan(plan, evidence, {"task": "classification"})["action"], "Train")

    def test_plan_accepts_explicit_full_replay_and_matching_version(self):
        """模型回显版本并用 JSON null 表示完整旧池时，仍得到可执行方案。"""
        plan = {"version": "sdk-plan-v3", "action": "Train", "reason": "继续适应本批",
                "epochs": 3, "learning_rate": .001, "batch_size": 32,
                "pool_mode": "all-untrained", "old_new_ratio": None}
        evidence = {"data_roles": {"pending_train": 10, "gate": 4}}
        result = validate_plan(plan, evidence, {"task": "regression"})
        self.assertEqual(result["version"], "sdk-plan-v3")
        self.assertEqual(result["normalization_blend"], 0.0)
        self.assertIsNone(result["old_new_ratio"])
        plan["normalization_blend"] = .25
        self.assertEqual(validate_plan(plan, evidence, {"task": "regression"})["normalization_blend"], .25)
        plan["normalization_blend"] = 1.1
        with self.assertRaisesRegex(ValueError, "normalization_blend"):
            validate_plan(plan, evidence, {"task": "regression"})
        plan["normalization_blend"] = .25
        plan["version"] = "unknown-plan"
        with self.assertRaisesRegex(ValueError, "version 只能"):
            validate_plan(plan, evidence, {"task": "regression"})

    def test_optional_null_and_adam_decay_do_not_discard_first_plan(self):
        """4B 回显可选 null 或给 Adam 写衰减时，保留训练动作和原始建议。"""
        plan = {"action": "Train", "reason": "从父模型续训并检查 gate",
                "epochs": 10, "learning_rate": .002, "batch_size": 256,
                "pool_mode": "all-untrained", "optimizer": "Adam",
                "weight_decay": .01, "next_train_fraction": None}
        evidence = {"data_roles": {"pending_train": 100, "gate": 30}}
        result = validate_plan(plan, evidence, {"profile": "C", "task": "regression"})
        self.assertEqual(result["action"], "Train")
        self.assertNotIn("next_train_fraction", result)
        self.assertEqual(result["optimizer"], "Adam")
        self.assertEqual(result["weight_decay"], 0)
        self.assertEqual(result["requested_weight_decay"], .01)

    def test_b_structure_comparison_fixes_normalization_from_training_pool(self):
        """B 结构对照记录模型原建议，并在实际训练方案中使用固定比例。"""
        proposed = {"action": "Train", "reason": "检验训练池归一化", "epochs": 2,
                    "learning_rate": .001, "batch_size": 32, "pool_mode": "all-untrained",
                    "normalization_blend": 0}
        evidence = {"data_roles": {"pending_train": 10, "gate": 4}}
        with patch.dict(os.environ, {"ZHIXUN_B_FIXED_NORMALIZATION_BLEND": "1"}):
            result = validate_plan(proposed, evidence, {"profile": "B", "task": "regression"})
        self.assertEqual(result["normalization_blend"], 1.0)
        self.assertEqual(result["requested_normalization_blend"], 0.0)

    @patch.dict(os.environ, {"ZHIXUN_C_TRAIN_POLICY": "standard"})
    def test_c_standard_training_preserves_epoch_request(self):
        """C 常规模式保留训练器合法范围内的请求，与 A/B 一致。"""
        proposed = {"action": "Train", "reason": "比较跨设备误差", "epochs": 4500,
                    "learning_rate": .001, "batch_size": 128, "pool_mode": "all-untrained"}
        evidence = {"data_roles": {"pending_train": 20, "gate": 10}}
        c_plan = validate_plan(proposed, evidence, {"profile": "C", "task": "regression"})
        self.assertEqual(c_plan["epochs"], 4500)
        self.assertNotIn("requested_epochs", c_plan)
        self.assertEqual(proposed["epochs"], 4500)
        for task_id, task_type in (("A", "classification"), ("B", "regression")):
            result = validate_plan(proposed, evidence, {"profile": task_id, "task": task_type})
            self.assertEqual(result["epochs"], 4500)
            self.assertNotIn("requested_epochs", result)
        rnd = SimpleNamespace(dataset_key="C", round_index=1, wall_seconds=600,
                              max_output_tokens=1024)
        context = build_context(rnd, evidence, [],
                                {"profile": "C", "task": "regression",
                                 "learning_rate": .001, "batch_size": 128}, {})
        self.assertIn("1..10000", context["plan_options"]["epochs"])
        self.assertFalse(any("500 epoch" in item for item in context["decision_requirements"]))
        earlier_failure = {"round": 1, "trial_results": [{
            "attempt": 2, "plan": {"epochs": 500},
            "evaluation": {"metric": "rmse", "gain": -0.02,
                           "parent": 50.0, "candidate": 51.0}}]}
        later_rounds = [{"round": number, "trial_results": []} for number in (2, 3, 4)]
        remembered = build_context(rnd, evidence, [earlier_failure, *later_rounds],
                                   {"profile": "C", "task": "regression",
                                    "learning_rate": .001, "batch_size": 128}, {})
        self.assertNotIn("epoch_limit_feedback", remembered)

    def test_optional_b_epoch_limit_matches_prompt_and_actual_plan(self):
        """只在显式启用 B 实验开关时，把超额请求截到 500 并记录原请求。"""
        proposed = {"action": "Train", "reason": "比较单候选训练预算", "epochs": 800,
                    "learning_rate": .001, "batch_size": 128, "pool_mode": "all-untrained"}
        evidence = {"data_roles": {"pending_train": 20, "gate": 10}}
        task_config = {"profile": "B", "task": "regression",
                       "learning_rate": .001, "batch_size": 128}
        rnd = SimpleNamespace(dataset_key="B", round_index=1, wall_seconds=600,
                              max_output_tokens=1024)
        with patch.dict(os.environ, {}, clear=True):
            self.assertEqual(validate_plan(proposed, evidence, task_config)["epochs"], 800)
            self.assertNotIn("最多 500", build_context(rnd, evidence, [], task_config,
                                                      {})["plan_options"]["epochs"])
            with patch.dict(os.environ, {"ZHIXUN_B_MAX_EPOCHS": "500"}):
                capped = validate_plan(proposed, evidence, task_config)
                context = build_context(rnd, evidence, [], task_config, {})
                self.assertEqual((capped["epochs"], capped["requested_epochs"]), (500, 800))
                self.assertIn("最多 500", context["plan_options"]["epochs"])
                self.assertTrue(any("500 epoch" in text for text in context["decision_requirements"]))
                self.assertEqual(validate_plan(proposed, evidence,
                                               {**task_config, "profile": "A"})["epochs"], 800)
            with patch.dict(os.environ, {"ZHIXUN_B_MAX_EPOCHS": "0"}):
                with self.assertRaisesRegex(ValueError, "ZHIXUN_B_MAX_EPOCHS"):
                    validate_plan(proposed, evidence, task_config)

    def test_no_reference_asks_model_to_decide_and_allows_checked_training(self):
        """新父模型首个新批没有退化参照，但监督样本充分时可提交受门控的候选。"""
        round_evidence = {"new_rows": 30, "supervised": {"level": "no_reference"},
                          "data_roles": {"pending_train": 20, "gate": 10}}
        proposed_plan = {"action": "Train", "reason": "本批误差较高，尝试一次续训并交由门控核验",
                         "epochs": 1, "learning_rate": .003, "batch_size": 128,
                         "pool_mode": "all-untrained"}
        task_config = {"task": "classification", "learning_rate": .003, "batch_size": 128}
        self.assertEqual(validate_plan(proposed_plan, round_evidence, task_config)["action"], "Train")
        round_evidence["supervised"]["level"] = "insufficient"
        self.assertEqual(validate_plan(proposed_plan, round_evidence, task_config)["action"], "Train")
        round_evidence["data_roles"]["gate"] = 0
        with self.assertRaisesRegex(ValueError, "没有可训练新行或可评估"):
            validate_plan(proposed_plan, round_evidence, task_config)

    def test_failed_repair_keeps_first_reply_in_plan_trace(self):
        """修复调用失败后仍保存首次原文及其真实调用号。"""
        attempts = []  # 测试用调用顺序，用于让第二次模型请求发生确定性超时。

        def model(messages, **kwargs):
            """第一次返回非法方案，第二次模拟模型网关异常。"""
            attempts.append(messages)
            if len(attempts) == 2:
                raise TimeoutError("repair timeout")
            return SimpleNamespace(text="非法方案", call_id="real-call-1")

        rnd = SimpleNamespace(model=model, model_name="mock", dataset_key="B",
                              round_index=2, max_output_tokens=1024,
                              prompt_version="test-v1", wall_seconds=600)
        round_evidence = {"new_rows": 30, "supervised": {"level": "safe"},
                          "input_ks": {"is_drift": False}, "parent_sha256": "parent"}
        result = request_plan(rnd, round_evidence, [],
                              {"task": "regression", "learning_rate": .001, "batch_size": 32}, {})
        self.assertIsNone(result.plan)
        first_system_message = attempts[0][0]["content"]  # 首次模型请求实际发送的系统说明。
        first_user_context = json.loads(attempts[0][1]["content"])  # 同轮序列化后的结构化证据。
        self.assertIn("K-S 和监督指标是参考证据", first_system_message)
        self.assertIn("next_train_fraction", first_user_context["plan_options"])
        self.assertEqual(first_user_context["objective"]["metric"], "rmse")
        self.assertEqual(result.trace["strategy_version"], STRATEGY_VERSION)
        self.assertEqual(result.trace["attempts"][0]["raw_text"], "非法方案")
        self.assertEqual(result.trace["attempts"][0]["call_id"], "real-call-1")
        self.assertEqual(result.trace["attempts"][1]["validation"], "call_failed")


class GateCalibrationTests(unittest.TestCase):
    """检验等权设备收益能识别被总体 RMSE 掩盖的退化。"""

    def test_default_gate_does_not_use_unknown_platform_validation(self):
        """默认模式只凭新数据 gate 晋升，平台返回的相反分数只供留档。"""
        labels = [f"gas-{index}" for index in range(6)]
        gate_rows = [{"id": f"new-{index}", "answer": labels[index // 2]}
                     for index in range(12)]
        parent_checkpoint = Path("parent.npz")
        candidate_checkpoint = Path("candidate.npz")
        candidate = SimpleNamespace(directory=Path("candidate"), checkpoint=candidate_checkpoint,
                                    training_report={"training_seconds": 1},
                                    pool_summary={"training_ids": ["new-train"]},
                                    pool_sha256="sha256:test")
        round_data = RoundData([], [], [], [], gate_rows,
                               {"mode": "stable-three-way", "selection": 2, "gate": 12})
        rnd = SimpleNamespace(dataset_key="A", wall_seconds=600,
                              frame={"current_validation": {"metrics": {"macro_f1": 1.0}}},
                              submit_candidate=lambda *args, **kwargs: {
                                  "artifact_id": "candidate", "summary": {"metrics": {"macro_f1": 0.0}}})

        def predict_for_gate(task_id, checkpoint, rows, feature_cache):
            """候选对新数据全部预测正确，父模型逐类预测错误。"""
            return [{"outputs": [{"label": label, "score": float(label ==
                        (row["answer"] if checkpoint == candidate_checkpoint else
                         labels[(labels.index(row["answer"]) + 1) % len(labels)]))}
                        for label in labels]} for row in rows]

        with patch("zhixun_sdk.verifier.predict_rows", side_effect=predict_for_gate):
            result = verify_candidate(rnd, candidate, round_data, parent_checkpoint,
                                      {"classes": labels, "seed": 42},
                                      {"action": "Train", "reason": "测试"}, "sha256:parent", [])
        self.assertTrue(result.accepted)
        self.assertEqual(result.platform_result["status"], "record_only")
        self.assertEqual(result.platform_result["candidate"], 0.0)

    def test_bearing_macro_guard_rejects_large_group_masking_small_group(self):
        """大轴承改善而小轴承退化时，总体收益不能替代等权组收益。"""
        rows = [{"id": f"xjtu_Bearing1_4_s{index:06d}", "answer": 0} for index in range(20)]
        rows += [{"id": f"xjtu_Bearing3_4_s{index:06d}", "answer": 0} for index in range(100)]
        parent = [{"outputs": {"value": 10}} for _ in rows]
        candidate = [{"outputs": {"value": 12 if index < 20 else 8}}
                     for index in range(len(rows))]
        result = group_guard("B", rows, parent, candidate)
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(result["group_macro_gain"], 0)

    def test_group_guard_rejects_severe_loss_despite_positive_mean(self):
        """两组收益不能抵消另一根轴承超过一成的退化。"""
        rows = [{"id": f"xjtu_Bearing{bearing}_4_s{index:06d}", "answer": 0}
                for bearing in (1, 2, 3) for index in range(20)]
        parent = [{"outputs": {"value": 10}} for _ in rows]
        candidate = [{"outputs": {"value": 8 if index < 40 else 12}}
                     for index in range(len(rows))]
        result = group_guard("B", rows, parent, candidate)
        self.assertGreater(result["group_macro_gain"], .01)
        self.assertFalse(result["accepted"])
        self.assertAlmostEqual(result["worst_group_gain"], -.2)

    def test_group_guard_uses_all_available_conditions(self):
        """C 的不同 FD 工况都改善时，等权检查应放行。"""
        rows = [{"id": f"fd{condition:03d}_train_u0001_c{cycle:05d}", "answer": 0}
                for condition in (1, 2) for cycle in range(20)]
        parent = [{"outputs": {"value": 10}} for _ in rows]
        candidate = [{"outputs": {"value": 9}} for _ in rows]
        result = group_guard("C", rows, parent, candidate)
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["group_macro_gain"], .1)

    def test_regression_gate_requires_material_gain(self):
        """低于百分之一的 RMSE 收益不足以单独晋升回归候选。"""
        rows = [{"id": f"sample-{index}", "answer": 0} for index in range(30)]
        parent = [{"outputs": {"value": 10}} for _ in rows]
        small_gain = [{"outputs": {"value": 9.95}} for _ in rows]
        result = local_gate("B", rows, parent, small_gain, [], {"training_seconds": 1}, 600)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["required_gain"], .01)

    def test_opaque_group_ids_do_not_block_aggregate_gate(self):
        """隐藏任务若不暴露设备编号，分组检查明确记为不可用。"""
        rows = [{"id": f"private-{index}", "answer": 0} for index in range(40)]
        outputs = [{"outputs": {"value": 10}} for _ in rows]
        result = group_guard("B", rows, outputs, outputs)
        self.assertEqual(result["status"], "unavailable")
        self.assertTrue(result["accepted"])

    def test_rotated_scoring_groups_are_disjoint(self):
        """十一份随机折按样本或设备隔离，不把封存行再次下发。"""
        for task in ("A", "B", "C"):
            scoring_groups = []
            for score_fold in (0, 1):
                _, _, available, scoring = load_public(task, score_fold)
                selected = {row["id"] for row in scoring}
                self.assertFalse(selected & {row["id"] for row in available})
                scoring_groups.append(selected)
            self.assertFalse(scoring_groups[0] & scoring_groups[1])

    def test_task_grouped_score_and_ten_arrivals_do_not_overlap(self):
        """整组封存时，十轮只包含剩余行；C 每轮均有四工况的完整发动机。"""
        expected_groups = {"A": 8, "B": 3, "C": 11}
        for task in ("A", "B", "C"):
            _, _, available, scoring = load_public(task, 1, 20261123, "task-grouped")
            group_names = score_group_names(task, available + scoring)
            arrivals = grouped_arrival_batches(task, available, 20261123, 1)
            self.assertEqual(len(group_names), expected_groups[task])
            self.assertEqual(len(arrivals), 10)
            self.assertTrue(all(arrivals))
            self.assertEqual({row["id"] for batch in arrivals for row in batch},
                             {row["id"] for row in available})
            self.assertFalse({row["id"] for row in scoring} &
                             {row["id"] for batch in arrivals for row in batch})
            if task in ("A", "B"):
                self.assertEqual({_group(task, row) for row in scoring}, {group_names[1]})
            else:
                scored_engines = {_group(task, row) for row in scoring}
                self.assertFalse(scored_engines & {_group(task, row) for row in available})
                for batch in arrivals:
                    self.assertEqual({_group(task, row).split(":")[0] for row in batch},
                                     {"fd001", "fd002", "fd003", "fd004"})

    def test_b_platform_sparse_arrivals_preserve_device_time_and_sealing(self):
        """B 的 1/5/8 轮模拟仅下发可见新行，后续片段不早于同轴承的先前片段。"""
        _, _, available, scoring = load_public("B", 0, 20261123, "task-grouped")
        arrivals = b_platform_sparse_batches(available)
        self.assertEqual([number for number, batch in enumerate(arrivals, 1) if batch],
                         [1, 5, 8])
        self.assertEqual(len(arrivals[4]), 9)
        self.assertEqual(len(arrivals[7]), 54)
        self.assertEqual({row["id"] for batch in arrivals for row in batch},
                         {row["id"] for row in available})
        self.assertFalse({row["id"] for row in scoring} &
                         {row["id"] for batch in arrivals for row in batch})
        for bearing in {_group("B", row) for row in available}:
            previous_time = 0
            for batch in arrivals:
                times = [int(row["id"].rsplit("_s", 1)[1]) for row in batch
                         if _group("B", row) == bearing]
                if times:
                    self.assertGreater(min(times), previous_time)
                    previous_time = max(times)

    def test_device_trajectory_arrivals_keep_whole_devices(self):
        """B/C 非空轮只含一台完整设备；未选中的设备不进入十轮或封存集。"""
        for task, fold in (("B", 1), ("C", 6)):
            _, _, available, scoring = load_public(task, fold, 20261123, "task-grouped")
            arrivals, undelivered = device_trajectory_batches(task, available, 20261123)
            released = [row for batch in arrivals for row in batch]
            released_ids = {row["id"] for row in released}
            self.assertEqual(len(arrivals), 10)
            self.assertTrue(all(len({_group(task, row) for row in batch}) <= 1
                                for batch in arrivals))
            self.assertEqual(len(released_ids), len(released))
            self.assertFalse(released_ids & {row["id"] for row in scoring + undelivered})
            self.assertEqual(released_ids | {row["id"] for row in undelivered},
                             {row["id"] for row in available})
            for device in {_group(task, row) for row in released}:
                self.assertEqual({row["id"] for row in released if _group(task, row) == device},
                                 {row["id"] for row in available if _group(task, row) == device})

    def test_first_complete_engine_waits_for_independent_gate(self):
        """首台 C 发动机全部用于训练角色，第二台才可整体进入独立 gate。"""
        first = [{"id": f"fd001_train_u0001_c{cycle:05d}"} for cycle in range(1, 21)]
        second = [{"id": f"fd002_train_u0001_c{cycle:05d}"} for cycle in range(1, 21)]
        first_roles = assign_structured_roles("C", first)
        second_roles = assign_structured_roles("C", second,
                                               prior_engine_roles={"fd001:0001": "train"})
        self.assertEqual(set(first_roles.values()), {"train"})
        self.assertEqual(set(second_roles.values()), {"gate"})

    def test_device_isolated_roles_survive_cumulative_redelivery(self):
        """无设备编号时仍按到达轮次隔离整机，累计重发不改训练和 gate 身份。"""
        for task in ("B", "C"):
            first = [{"id": f"opaque-first-{index}"} for index in range(20)]
            second = [{"id": f"opaque-second-{index}"} for index in range(30)]
            state = {}
            with patch.dict(os.environ, {"ZHIXUN_SPLIT_MODE": "device-isolated"}):
                round_one = split_round(task, 1, state,
                                        PublicData(first, [], first, first), [])
                round_two = split_round(task, 2, state,
                                        PublicData(first + second, [], second,
                                                   first + second), [])
                round_three = split_round(task, 3, state,
                                          PublicData(first + second, [], [],
                                                     first + second), [])
            self.assertEqual(len(round_one.training_rows), 20)
            self.assertFalse(round_one.gate_rows)
            self.assertEqual(len(round_two.training_rows), 20)
            self.assertEqual(len(round_two.pending_training_rows), 20)
            self.assertEqual(len(round_two.gate_rows), 30)
            self.assertFalse(round_two.monitor_rows)
            self.assertEqual(len(round_three.training_rows), 20)
            self.assertEqual(len(round_three.gate_rows), 30)
            self.assertEqual(state["arrival_device_roles"], {"1": "train", "2": "gate"})

    def test_gate_only_arrival_exposes_pending_training_opportunity(self):
        """新设备全留给 gate 时，方案输入仍明确指出此前带标签行尚未训练。"""
        rnd = SimpleNamespace(dataset_key="B", round_index=5, wall_seconds=600,
                              max_output_tokens=1024)
        evidence = {"data_roles": {"mode": "device-isolated", "pending_train": 114,
                                   "gate": 52, "new_train": 0, "new_gate": 52}}
        task = {"profile": "B", "task": "regression", "learning_rate": .001,
                "batch_size": 128}
        context = build_context(rnd, evidence, [], task, {})
        opportunity = context["device_training_opportunity"]
        self.assertTrue(opportunity["can_test_candidate_now"])
        self.assertFalse(opportunity["parent_has_trained_pending_rows"])
        self.assertEqual(opportunity["pending_labeled_rows"], 114)
        self.assertTrue(any("首次可用独立设备" in item
                            for item in context["decision_requirements"]))


class ChunkedUploadTests(unittest.TestCase):
    """核对模拟平台按 SDK 1.0.5 接收文件块并拒绝损坏内容。"""

    def test_file_size_offset_and_digest_are_checked(self):
        """正确块可完成上传；错误偏移和错误摘要不得进入候选处理。"""
        content = b"checkpoint"
        manifest = [{"path": "checkpoint.npz", "size_bytes": len(content),
                     "sha256": "sha256:" + hashlib.sha256(content).hexdigest()}]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            upload = _ChunkedUpload("candidate", manifest, root / "valid")
            with self.assertRaisesRegex(ValueError, "偏移"):
                upload.append("checkpoint.npz", 1, base64.b64encode(content).decode())
            self.assertEqual(upload.append("checkpoint.npz", 0,
                                           base64.b64encode(content).decode()), len(content))
            upload.finish()
            self.assertTrue(upload.complete)
            corrupted = _ChunkedUpload("candidate", manifest, root / "corrupted")
            corrupted.append("checkpoint.npz", 0,
                             base64.b64encode(b"wrong-data").decode())
            with self.assertRaisesRegex(ValueError, "SHA"):
                corrupted.finish()


if __name__ == "__main__":
    unittest.main()
