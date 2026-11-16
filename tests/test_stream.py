"""用临时工业包和可控预测器检验规则轮次、回滚及提交恢复。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from zhixun_harness.common import digest_file, read_json, write_once
from zhixun_harness.core.stream import run_local_stream
from zhixun_harness.data.pool import select_history_rows
from zhixun_harness.integrations.local_platform import LocalPlatform


def _save(path, value):
    """在测试临时目录写 JSON 任务文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _rows(path, rows):
    """写入当前累计的轴承任务样本。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _row(sample_id, bearing, answer):
    """构造带设备标识、34 项数值特征和分钟 RUL 的样本。"""
    return {"id": sample_id, "inputs": {"features": [0.0] * 34},
            "answer": float(answer), "meta": {"bearing": bearing}}


def _fixture(root):
    """建立只供测试的最小 B 任务包，避免读写真实基线。"""
    package = root / "baselines" / "bearing"
    (package / "baselines" / "configs").mkdir(parents=True)
    for name in ("model.py", "data.py", "train.py", "predict.py"):
        (package / "baselines" / name).write_text("# test fixture\n", encoding="utf-8")
    checkpoint = package / "checkpoint.npz"
    checkpoint.write_bytes(b"test-parent")
    _save(package / "baselines" / "configs" / "B.json",
          {"profile": "B", "task": "regression", "classes": [], "target_unit": "minutes",
           "learning_rate": 0.003, "batch_size": 128, "epochs": 15})
    _save(package / "baseline-info.json", {"checkpoint_sha256": digest_file(checkpoint),
                                           "dataset_key": "B", "target_unit": "minutes"})
    train = [_row(f"{bearing}-{index}", bearing, 10) for bearing in ("t1", "t2") for index in (1, 2)]
    validation = [_row(f"{bearing}-{index}", bearing, 10)
                  for bearing in ("v1", "v2", "v3") for index in (1, 2)]
    _rows(package / "public" / "train.jsonl", train)
    _rows(package / "public" / "validation.jsonl", validation)
    config = root / "configs"
    _save(config / "tasks" / "B.json", {"task_id": "B", "package": "bearing",
                                         "task": "regression", "feature_count": 34,
                                         "unit": "minutes", "metric": "rmse", "classes": [],
                                         "checkpoint_sha256": digest_file(checkpoint)})
    return root / "baselines", config, checkpoint


def _predict(spec, checkpoint, rows, output_path):
    """以检查点身份返回可预测的父/候选输出，保留真实 JSONL 产物。"""
    value = 10.0 if Path(checkpoint).parent.name == "candidate" else 0.0
    result = [{"outputs": {"value": value}} for _ in rows]
    data = "".join(json.dumps({"id": row["id"], **output}) + "\n"
                   for row, output in zip(rows, result)).encode("utf-8")
    write_once(output_path, data)
    return result


def _train(spec, parent, train_path, selection_path, output_dir, plan, checked):
    """模拟完成一次候选训练，仅供轮次路由与晋升测试。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = output_dir / "checkpoint.npz"
    checkpoint.write_bytes(b"test-candidate")
    report = {"checkpoint_sha256": digest_file(checkpoint),
              "profile_sha256": checked["source_sha256"]["baselines/configs/B.json"],
              "configuration": {"requested_epochs": plan["epochs"]},
              "source_sha256": checked["source_sha256"],
              "parent_checkpoint_sha256": digest_file(parent), "training_seconds": 1.0,
              "validation_before": {"rmse": 10.0}, "validation_after": {"rmse": 0.0}}
    _save(output_dir / "training.json", report)
    return report, True


class StreamTests(unittest.TestCase):
    """验证累计流在四种决定和关键恢复点上的可执行行为。"""

    def test_train_then_no_train_preserves_promoted_champion(self):
        """首轮指标退化触发训练和晋升；历史重发的下一轮不再训练。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            snapshot = root / "batch-1.jsonl"
            new = [_row(f"{bearing}-{index}", bearing, 100)
                   for bearing in ("n1", "n2") for index in (1, 2)]
            _rows(snapshot, new)
            LocalPlatform.create(root / "platform", "B", [snapshot, snapshot])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual([item["decision"]["kind"] for item in result["rounds"]],
                             ["GateDecision", "NoTrain"])
            self.assertTrue(result["rounds"][0]["decision"]["accepted"])
            state = read_json(root / "runs" / "state" / "B.json")
            self.assertEqual(state["champion"]["checkpoint_sha256"], result["champion_sha256"])
            self.assertEqual(len(state["snapshot"]["row_sha256"]), 4)

    def test_drift_window_uses_promoted_training_pool(self):
        """晋升后从新父模型训练池开始比较，只监测后续到达的 train 样本。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            first, second = root / "first.jsonl", root / "second.jsonl"
            old = [_row(f"n1-{index}", "n1", 100) for index in (1, 2)]
            old += [_row(f"n2-{index}", "n2", 100) for index in (1, 2)]
            recent = [_row(f"n3-{index}", "n3", 100) for index in (1, 2)]
            recent += [_row(f"n4-{index}", "n4", 100) for index in (1, 2)]
            _rows(first, old)
            _rows(second, old + recent)
            LocalPlatform.create(root / "platform", "B", [first, second])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertTrue(result["rounds"][0]["decision"]["accepted"])
            evidence = read_json(Path(result["rounds"][1]["run_dir"]) / "evidence.json")
            self.assertEqual(evidence["ks_drift"]["reference_rows"], 8)
            self.assertEqual(evidence["ks_drift"]["monitor_rows"], 4)
            self.assertEqual(evidence["new_rows"], 4)

    def test_sampled_old_history_does_not_become_new_after_promotion(self):
        """抽掉的旧行保留在合法历史中，累计重发时不冒充新样本。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            package = baseline / "bearing"
            old = []
            for bearing in ("t1", "t2"):
                for index in range(1, 51):
                    row = _row(f"{bearing}-{index}", bearing, 10)
                    row["meta"]["snapshot"] = index
                    old.append(row)
            _rows(package / "public" / "train.jsonl", old)
            first = [_row(f"n1-{index}", "n1", 100) for index in (1, 2)]
            first += [_row(f"n2-{index}", "n2", 100) for index in (1, 2)]
            second = [_row(f"n3-{index}", "n3", 100) for index in (1, 2)]
            second += [_row(f"n4-{index}", "n4", 100) for index in (1, 2)]
            for index, row in enumerate(first + second, 1):
                row["meta"]["snapshot"] = index
            paths = [root / "first.jsonl", root / "second.jsonl"]
            _rows(paths[0], first)
            _rows(paths[1], first + second)
            LocalPlatform.create(root / "platform", "B", paths)
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                          decision_mode="always-train", history_mode="sampled")
            self.assertTrue(result["rounds"][0]["decision"]["accepted"])
            first_pool = read_json(Path(result["rounds"][0]["run_dir"]) / "pool.json")
            self.assertEqual(first_pool["eligible_old_rows"], 100)
            self.assertEqual(first_pool["selected_old_rows"], 60)
            second_dir = Path(result["rounds"][1]["run_dir"])
            history = read_json(second_dir / "legal_history.json")
            self.assertEqual((history["eligible_old_rows"], history["pending_new_rows"]), (104, 4))
            evidence = read_json(second_dir / "evidence.json")
            self.assertEqual(evidence["new_rows"], 4)
            self.assertEqual(evidence["ks_drift"]["reference_rows"], 64)
            second_pool = read_json(second_dir / "pool.json")
            self.assertEqual(second_pool["new_ids"], [row["id"] for row in second])
            self.assertEqual(second_pool["eligible_old_rows"], 104)

    def test_history_replay_modes_keep_distinct_old_pool_sizes(self):
        """三种旧池规则从同一合法历史取样，抽样结果可重复。"""
        old = []
        for bearing in ("t1", "t2"):
            for index in range(1, 101):
                row = _row(f"{bearing}-{index}", bearing, 10)
                row["meta"]["snapshot"] = index
                old.append(row)
        spec = {"task_id": "B"}
        sizes = {"full": 200, "sampled": 60, "sampled-half": 100}
        for mode, size in sizes.items():
            with self.subTest(mode=mode):
                selected, details = select_history_rows(spec, old, old, 4, mode)
                repeated, _ = select_history_rows(spec, old, old, 4, mode)
                self.assertEqual(len(selected), size)
                self.assertEqual([row["id"] for row in selected],
                                 [row["id"] for row in repeated])
                self.assertEqual(details["eligible_old_rows"], 200)
                self.assertEqual(details["selected_old_rows"], size)
                self.assertEqual({row["meta"]["bearing"] for row in selected}, {"t1", "t2"})

    def test_rejected_candidate_keeps_accumulated_drift_window(self):
        """门控拒绝没有更换父模型，监测窗口仍包含之前到达的 train 行。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            first, second = root / "first.jsonl", root / "second.jsonl"
            old = [_row(f"n1-{index}", "n1", 100) for index in (1, 2)]
            old += [_row(f"n2-{index}", "n2", 100) for index in (1, 2)]
            recent = [_row(f"n3-{index}", "n3", 100) for index in (1, 2)]
            recent += [_row(f"n4-{index}", "n4", 100) for index in (1, 2)]
            _rows(first, old)
            _rows(second, old + recent)
            LocalPlatform.create(root / "platform", "B", [first, second])

            def unchanged_predict(spec, checkpoint, rows, output_path):
                """父/候选预测相同，让两轮候选都无法通过 gate。"""
                outputs = [{"outputs": {"value": 0.0}} for _ in rows]
                write_once(output_path, "".join(json.dumps({"id": row["id"], **output}) + "\n"
                                                for row, output in zip(rows, outputs)).encode())
                return outputs

            with patch("zhixun_harness.core.stream.predict_rows", side_effect=unchanged_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertFalse(result["rounds"][0]["decision"]["accepted"])
            evidence = read_json(Path(result["rounds"][1]["run_dir"]) / "evidence.json")
            self.assertEqual(evidence["ks_drift"]["reference_rows"], 4)
            self.assertEqual(evidence["ks_drift"]["monitor_rows"], 8)
            self.assertEqual(evidence["new_rows"], 4)

    def test_ks_window_excludes_selection_and_gate_roles(self):
        """本地角色清单中的 selection/gate 行不能进入漂移检测。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            snapshot = root / "snapshot.jsonl"
            train = [_row(f"n1-{index}", "n1", 100) for index in range(4)]
            selection = [_row(f"s1-{index}", "s1", 100) for index in range(4)]
            gate = [_row(f"g1-{index}", "g1", 100) for index in range(4)]
            _rows(snapshot, train + selection + gate)
            LocalPlatform.create(root / "platform", "B", [snapshot])
            roles = root / "roles.json"
            _save(roles, {"format": "zhixun.public-stream.v1", "task_id": "B",
                          "roles": {"bearing:n1": "train", "bearing:s1": "selection",
                                    "bearing:g1": "gate"},
                          "snapshots": [{"round_id": "round-01", "sha256": digest_file(snapshot)}]})
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                          roles_path=roles)
            evidence = read_json(Path(result["rounds"][0]["run_dir"]) / "evidence.json")
            self.assertEqual(evidence["ks_drift"]["monitor_rows"], len(train))
            self.assertEqual(evidence["new_rows"], len(train))

    def test_restarting_with_changed_roles_keeps_parent(self):
        """角色清单改变时，旧 gate 组不能在后续轮次被改作训练。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            first, second = root / "first.jsonl", root / "second.jsonl"
            train = [_row(f"n1-{index}", "n1", 10) for index in range(4)]
            gate = [_row(f"g1-{index}", "g1", 10) for index in range(4)]
            _rows(first, train + gate)
            _rows(second, train + gate)
            LocalPlatform.create(root / "platform", "B", [first, second])
            roles = root / "roles.json"
            manifest = {"format": "zhixun.public-stream.v1", "task_id": "B",
                        "roles": {"bearing:n1": "train", "bearing:g1": "gate"},
                        "snapshots": [{"round_id": f"round-{index:02d}", "sha256": digest_file(path)}
                                      for index, path in enumerate((first, second), start=1)]}
            _save(roles, manifest)
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict):
                run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                 roles_path=roles, max_rounds=1)
                manifest["roles"] = {"bearing:n1": "gate", "bearing:g1": "train"}
                _save(roles, manifest)
                result = run_local_stream("B", root / "platform", baseline, config,
                                          root / "runs", roles_path=roles)
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "FallbackKeep")
            self.assertEqual(result["champion_sha256"], digest_file(checkpoint))

    def test_training_pool_unites_recent_warning_batches(self):
        """轻度警告后发生明确退化时，只把连续警告批次并入父池。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            package = baseline / "bearing"
            initial = [_row(f"t{group}-{index}", f"t{group}", 10)
                       for group in (1, 2) for index in range(20)]
            _rows(package / "public" / "train.jsonl", initial)
            warning = [_row(f"n1-{index}", "n1", 10.7) for index in range(20)]
            drift = [_row(f"n2-{index}", "n2", 100) for index in range(20)]
            first, second = root / "first.jsonl", root / "second.jsonl"
            _rows(first, warning)
            _rows(second, warning + drift)
            LocalPlatform.create(root / "platform", "B", [first, second])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "NoTrain")
            run_dir = Path(result["rounds"][1]["run_dir"])
            plan = read_json(run_dir / "plan.json")
            pool = read_json(run_dir / "pool.json")
            self.assertEqual(plan["warning_round_ids"], ["round-01", "round-02"])
            self.assertEqual(pool["rows"], 80)
            self.assertEqual(pool["per_round_rows"], {"round-01": 20, "round-02": 20})

    def test_safe_batch_closes_previous_warning_zone(self):
        """中间批次恢复安全后，旧警告批次不进入新的候选训练池。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            package = baseline / "bearing"
            _rows(package / "public" / "train.jsonl",
                  [_row(f"t{group}-{index}", f"t{group}", 10)
                   for group in (1, 2) for index in range(20)])
            warning = [_row(f"n1-{index}", "n1", 10.7) for index in range(20)]
            safe = [_row(f"n2-{index}", "n2", 10) for index in range(20)]
            drift = [_row(f"n3-{index}", "n3", 100) for index in range(20)]
            paths = [root / f"round-{index}.jsonl" for index in (1, 2, 3)]
            for path, rows in zip(paths, (warning, warning + safe, warning + safe + drift)):
                _rows(path, rows)
            LocalPlatform.create(root / "platform", "B", paths)
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            run_dir = Path(result["rounds"][2]["run_dir"])
            self.assertEqual(read_json(run_dir / "plan.json")["warning_round_ids"], ["round-03"])
            pool_rows = [json.loads(line) for line in (run_dir / "training_pool.jsonl").read_text().splitlines()]
            self.assertEqual(len(pool_rows), 60)
            self.assertFalse(any(row["id"].startswith(("n1-", "n2-")) for row in pool_rows))

    def test_ablation_pool_uses_all_untrained_rows_with_fixed_parameters(self):
        """关闭检测器后仍用原验证集门控，并累计未被采纳的新行。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            first = [_row(f"n1-{index}", "n1", 10) for index in range(4)]
            second = [_row(f"n2-{index}", "n2", 10) for index in range(4)]
            paths = [root / "first.jsonl", root / "second.jsonl"]
            _rows(paths[0], first)
            _rows(paths[1], first + second)
            for pool_mode in ("all-untrained", "warning-window"):
                LocalPlatform.create(root / f"platform-{pool_mode}", "B", paths)

            def unchanged_predict(spec, checkpoint, rows, output_path):
                """父/候选预测相同，让门控拒绝并保留未训累计窗口。"""
                outputs = [{"outputs": {"value": 0.0}} for _ in rows]
                write_once(output_path, "".join(json.dumps({"id": row["id"], **item}) + "\n"
                                                for row, item in zip(rows, outputs)).encode())
                return outputs

            for pool_mode, expected_rows in (("all-untrained", 12), ("warning-window", 8)):
                with self.subTest(pool_mode=pool_mode), \
                     patch("zhixun_harness.core.stream.predict_rows", side_effect=unchanged_predict), \
                     patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                    result = run_local_stream("B", root / f"platform-{pool_mode}", baseline, config,
                                              root / f"runs-{pool_mode}", decision_mode="always-train",
                                              pool_mode=pool_mode)
                self.assertEqual([item["decision"]["kind"] for item in result["rounds"]],
                                 ["GateDecision", "GateDecision"])
                run_dir = Path(result["rounds"][1]["run_dir"])
                evidence = read_json(run_dir / "evidence.json")
                self.assertEqual(evidence["batch_ks_drift"]["status"], "disabled")
                self.assertIsNone(evidence["mean_feature_shift"])
                self.assertEqual(read_json(run_dir / "pool.json")["rows"], expected_rows)
                self.assertEqual(read_json(run_dir / "training_plan.json")["epochs"], 1)

    def test_ablation_mode_cannot_change_after_a_committed_round(self):
        """恢复运行时拒绝把另一种消融模式接到既有 Champion 后面。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            snapshot = root / "snapshot.jsonl"
            _rows(snapshot, [_row(f"n-{index}", "n1", 10) for index in range(4)])
            LocalPlatform.create(root / "platform", "B", [snapshot, snapshot])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                 max_rounds=1, decision_mode="always-train")
            with self.assertRaisesRegex(ValueError, "decision mode changed"):
                run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                 decision_mode="performance-only")
            with self.assertRaisesRegex(ValueError, "pool mode changed"):
                run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                 decision_mode="always-train", pool_mode="warning-window")
            with self.assertRaisesRegex(ValueError, "history mode changed"):
                run_local_stream("B", root / "platform", baseline, config, root / "runs",
                                 decision_mode="always-train", history_mode="sampled")

    def test_training_failure_keeps_original_champion_and_submits(self):
        """候选训练失败仍结算 FallbackKeep，并保持原检查点和配置。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            snapshot = root / "batch.jsonl"
            _rows(snapshot, [_row(f"{bearing}-{index}", bearing, 100)
                             for bearing in ("n1", "n2") for index in (1, 2)])
            LocalPlatform.create(root / "platform", "B", [snapshot])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=RuntimeError("training failed")):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "FallbackKeep")
            self.assertEqual(result["champion_sha256"], digest_file(checkpoint))
            self.assertEqual(LocalPlatform(root / "platform").receive_round(), None)

    def test_gate_rejection_keeps_original_champion(self):
        """候选虽训练成功但 gate 无增益时，旧检查点与配置保持活跃。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            snapshot = root / "batch.jsonl"
            _rows(snapshot, [_row(f"{bearing}-{index}", bearing, 100)
                             for bearing in ("n1", "n2") for index in (1, 2)])
            LocalPlatform.create(root / "platform", "B", [snapshot])

            def unhelpful_predict(spec, model, rows, output_path):
                """让候选与父模型给出相同预测，故 gate 无改进。"""
                result = [{"outputs": {"value": 0.0}} for _ in rows]
                write_once(output_path, "".join(json.dumps({"id": row["id"], **item}) + "\n"
                                                for row, item in zip(rows, result)).encode())
                return result

            with patch("zhixun_harness.core.stream.predict_rows", side_effect=unhelpful_predict), \
                 patch("zhixun_harness.core.stream.train_candidate", side_effect=_train):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "GateDecision")
            self.assertFalse(result["rounds"][0]["decision"]["accepted"])
            state = read_json(root / "runs" / "state" / "B.json")
            self.assertEqual(state["champion"]["checkpoint_sha256"], digest_file(checkpoint))
            self.assertNotIn("configuration", state["champion"])

    def test_initial_training_rows_are_not_new_evidence(self):
        """首次累计快照重发初始训练行，不把已见标签当作新退化证据。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            snapshot = root / "batch.jsonl"
            original_rows = [json.loads(line) for line in
                             (baseline / "bearing" / "public" / "train.jsonl").read_text().splitlines()]
            _rows(snapshot, original_rows)
            LocalPlatform.create(root / "platform", "B", [snapshot])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch("zhixun_harness.core.stream.train_candidate") as train:
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "NoTrain")
            train.assert_not_called()
            self.assertEqual(result["champion_sha256"], digest_file(checkpoint))
            manifest = read_json(Path(result["rounds"][0]["run_dir"]) / "snapshot.json")
            self.assertEqual(len(manifest["initial_seen_ids"]), len(original_rows))

    def test_changed_initial_training_row_falls_back(self):
        """快照沿用初始 ID 却修改标签时不允许进入训练池。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            snapshot = root / "batch.jsonl"
            _rows(snapshot, [_row("t1-1", "t1", 99)])
            LocalPlatform.create(root / "platform", "B", [snapshot])
            result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["rounds"][0]["decision"]["kind"], "FallbackKeep")
            self.assertEqual(result["champion_sha256"], digest_file(checkpoint))

    def test_revised_historical_row_falls_back(self):
        """旧 ID 标签变化后不训练、不覆盖原快照，并提交保留决定。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, checkpoint = _fixture(root)
            first, second = root / "first.jsonl", root / "second.jsonl"
            _rows(first, [_row("n1-1", "n1", 10)])
            _rows(second, [_row("n1-1", "n1", 11)])
            LocalPlatform.create(root / "platform", "B", [first, second])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual([item["decision"]["kind"] for item in result["rounds"]],
                             ["NoTrain", "FallbackKeep"])
            self.assertEqual(result["champion_sha256"], digest_file(checkpoint))
            state = read_json(root / "runs" / "state" / "B.json")
            self.assertEqual(state["snapshot"]["row_sha256"],
                             read_json(Path(result["rounds"][0]["run_dir"]) / "snapshot.json")["row_sha256"])

    def test_lost_submit_response_is_reconciled_before_continuing(self):
        """平台已收决定但响应丢失，重启只补回执，不重复当前轮工作。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            snapshot = root / "batch.jsonl"
            _rows(snapshot, [_row("n1-1", "n1", 10)])
            LocalPlatform.create(root / "platform", "B", [snapshot])
            original = LocalPlatform.submit_decision
            failed = [False]

            def lose_response(platform, decision):
                receipt = original(platform, decision)
                if not failed[0]:
                    failed[0] = True
                    raise RuntimeError("response lost")
                return receipt

            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict), \
                 patch.object(LocalPlatform, "submit_decision", lose_response):
                with self.assertRaisesRegex(RuntimeError, "response lost"):
                    run_local_stream("B", root / "platform", baseline, config, root / "runs")
            result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(result["status"], "completed")
            self.assertEqual(result["rounds"], [])
            round_dir = next((root / "runs" / "B").iterdir())
            self.assertTrue((round_dir / "platform_receipt.json").is_file())

    def test_recovery_rejects_changed_submission(self):
        """结算后平台提交物被修改，重启核对事件摘要并阻止推进。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            snapshot = root / "batch.jsonl"
            _rows(snapshot, [_row("n1-1", "n1", 10)])
            LocalPlatform.create(root / "platform", "B", [snapshot])
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict):
                result = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            submission = Path(result["rounds"][0]["run_dir"]) / "submission.json"
            changed = read_json(submission)
            changed["reason"] = "altered"
            _save(submission, changed)
            with self.assertRaisesRegex(ValueError, "submission changed"):
                run_local_stream("B", root / "platform", baseline, config, root / "runs")


if __name__ == "__main__":
    unittest.main()
