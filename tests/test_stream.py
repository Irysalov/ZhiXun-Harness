"""用临时工业包和可控预测器检验规则轮次、回滚及提交恢复。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from zhixun_harness.common import digest_file, read_json, write_once
from zhixun_harness.core.stream import run_local_stream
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
