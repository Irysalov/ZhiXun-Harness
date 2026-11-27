"""验证 B 时间候选的父模型迁移、因果窗口和官方逐行预测入口。"""

from __future__ import annotations

from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

import contest_submission  # noqa: E402
from contest_harness.predict import serve_predictions  # noqa: E402
from zhixun_sdk.industrial import (original_modules, predict_rows,
                                   reset_online_prediction_state)  # noqa: E402


BASELINE = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
PACKAGE = SDK_ROOT / "submission/industrial_models/cpu-b-rul-20261110-v1"
STREAM = SDK_ROOT.parents[0].parent / "_datasets/processed/monitor-stream-v1/B/round-10.jsonl"
TRAINER_ENV = {**os.environ, "PYTHONPATH": str(SDK_ROOT / "submission") + os.pathsep +
               os.environ.get("PYTHONPATH", "")}  # 与 Harness 启动镜像内训练子进程的模块路径一致。


class BearingSequenceTests(unittest.TestCase):
    """使用赛事真实 B 父检查点和公开新数据做短时协议回归。"""

    @staticmethod
    def _rows():
        """读取公开 A 包新流；每条数据仍保留原始数值和标签。"""
        return [json.loads(line) for line in STREAM.read_text(encoding="utf-8").splitlines()
                if line.strip()]

    def test_parent_migration_preserves_outputs_and_lineage(self):
        """时间分支初值为零，保存再加载后仍保留父权重与步数。"""
        model_module, data_module = original_modules("B")
        model = model_module.Model.load(BASELINE)
        rows = self._rows()[:8]
        inputs = np.asarray([data_module.flatten(row["inputs"])[1] for row in rows])
        before = model.predict(inputs)
        parent_steps = model.meta["steps"]
        self.assertTrue(model.enable_temporal_window(5))
        windows = data_module.bearing_windows([row["id"] for row in rows], inputs, 5)
        np.testing.assert_array_equal(model.predict(inputs, windows), before)
        self.assertEqual(model.meta["steps"], parent_steps)
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            checkpoint = Path(temporary) / "checkpoint.npz"
            model.save(checkpoint)
            restored = model_module.Model.load(checkpoint)
            np.testing.assert_array_equal(restored.predict(inputs, windows), before)
            self.assertEqual(restored.meta["steps"], parent_steps)

    def test_thirty_step_window_keeps_parent_and_causal_prediction(self):
        """30 步从父检查点续训，交付模型逐行预测只依赖当前及过去数据。"""
        model_module, data_module = original_modules("B")
        model = model_module.Model.load(BASELINE)
        all_rows = self._rows()  # 公开 B 数据同时提供训练样例与逐行预测样例。
        rows = all_rows[:35]
        inputs = np.asarray([data_module.flatten(row["inputs"])[1] for row in rows])
        original_predictions = model.predict(inputs)
        self.assertTrue(model.enable_temporal_window(30))
        self.assertEqual(model.params["temporal_w"].shape, (34 * 29, 1))
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary)
            checkpoint = root / "migrated.npz"
            model.save(checkpoint)
            restored = model_module.Model.load(checkpoint)
            np.testing.assert_array_equal(restored.predict(inputs), original_predictions)
            prefix = predict_rows("B", checkpoint, rows[:12])
            full = predict_rows("B", checkpoint, rows)
            self.assertEqual(prefix, full[:12])

            train_rows = [row for row in all_rows if "Bearing1_5" in row["id"]][:40]
            validation_rows = [row for row in all_rows if "Bearing2_5" in row["id"]][:20]
            for name, selected in (("train.jsonl", train_rows), ("validation.jsonl", validation_rows)):
                (root / name).write_text("".join(json.dumps(row, ensure_ascii=False) + "\n"
                                                      for row in selected), encoding="utf-8")
            output = root / "candidate"
            command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "B",
                       "--train", str(root / "train.jsonl"),
                       "--validation", str(root / "validation.jsonl"),
                       "--resume", str(BASELINE), "--output", str(output),
                       "--epochs", "1", "--sequence-length", "30",
                       "--bearing-weighting", "sample", "--history-mode", "none"]
            completed = subprocess.run(command, cwd=PACKAGE, env=TRAINER_ENV, capture_output=True,
                                       text=True, encoding="utf-8", timeout=90, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(report["temporal_window"]["length"], 30)
            self.assertEqual(report["history_support"]["mode"], "none")
            self.assertGreater(report["final_steps"], report["initial_steps"])
            trained = model_module.Model.load(output / "checkpoint.npz")
            self.assertEqual(trained.params["temporal_w"].shape, (34 * 29, 1))
            expected = predict_rows("B", output / "checkpoint.npz", validation_rows)
            self.assertEqual(predict_rows("B", output / "checkpoint.npz", validation_rows[:12]),
                             expected[:12])
            reset_online_prediction_state()
            requests = "".join(json.dumps({"task": "regression", "inputs": row["inputs"]}) + "\n"
                               for row in validation_rows)
            reader, writer = io.StringIO(requests), io.StringIO()
            with patch("contest_harness.predict.model_dir", return_value=output), \
                 patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(output / "checkpoint.npz"),
                                      "CONTEST_DATASET_KEY": "B"}), redirect_stdout(io.StringIO()):
                serve_predictions(contest_submission.predict, reader, writer)
            received = [json.loads(line) for line in writer.getvalue().splitlines()]
            for actual, wanted in zip(received, expected):
                self.assertAlmostEqual(actual["outputs"]["value"], wanted["outputs"]["value"])

    def test_degradation_bank_preserves_parent_and_normalization(self):
        """新退化特征零权重继承父预测，非零权重在统计量换算后保持预测。"""
        model_module, _ = original_modules("B")
        model = model_module.Model.load(BASELINE)
        current = np.stack((model.mean + model.scale * 0.10,
                            model.mean - model.scale * 0.10))
        windows = np.repeat(current[:, None, :], 5, axis=1)
        windows[:, 0, :] += model.scale * 0.03
        windows[:, 1, :] -= model.scale * 0.02
        parent_prediction = model.predict(current)
        parent_steps = model.meta["steps"]
        model.enable_temporal_window(5)
        self.assertTrue(model.enable_degradation_features())
        np.testing.assert_array_equal(model.predict(current, windows), parent_prediction)
        self.assertEqual(model.meta["steps"], parent_steps)
        self.assertEqual(model.degradation_features(current, windows).shape, (2, 102))
        self.assertGreater(np.count_nonzero(model.degradation_features(current, windows)), 0)
        model.params["degradation_w"][:] = 0.002
        prediction_before = model.predict(current, windows)
        targets = np.asarray([model.meta["target_mean"] - 10,
                              model.meta["target_mean"] + 10])
        model.adapt_normalization(current, targets, 0.25)
        np.testing.assert_allclose(model.predict(current, windows), prediction_before,
                                   rtol=1e-12, atol=1e-8)
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            checkpoint = Path(temporary) / "checkpoint.npz"
            model.save(checkpoint)
            restored = model_module.Model.load(checkpoint)
            np.testing.assert_allclose(restored.predict(current, windows), prediction_before,
                                       rtol=1e-12, atol=1e-8)
            self.assertFalse(restored.enable_degradation_features())

    def test_windows_do_not_cross_bearing_or_look_ahead(self):
        """不同轴承和缺失快照都从本行重新开始，不访问未来行。"""
        _, data_module = original_modules("B")
        ids = ["xjtu_Bearing1_1_s1", "xjtu_Bearing2_1_s1",
               "xjtu_Bearing1_1_s2", "xjtu_Bearing1_1_s4"]
        features = np.asarray([[1.], [20.], [2.], [4.]])
        windows = data_module.bearing_windows(ids, features, 3)
        np.testing.assert_array_equal(windows[:, :, 0],
                                      [[1, 1, 1], [20, 20, 20], [1, 1, 2], [4, 4, 4]])

    def test_bearing_equal_weights(self):
        """长轴承行权重较小，但每根轴承的总训练权重相同。"""
        _, data_module = original_modules("B")
        ids = ["xjtu_Bearing1_5_s1", "xjtu_Bearing1_5_s2",
               "xjtu_Bearing1_5_s3", "xjtu_Bearing2_5_s1"]
        weights, counts = data_module.bearing_equal_weights(ids)
        self.assertEqual(counts, {"Bearing1_5": 3, "Bearing2_5": 1})
        np.testing.assert_allclose(weights, [2 / 3, 2 / 3, 2 / 3, 2])
        self.assertAlmostEqual(weights[:3].sum(), weights[3:].sum())
        fallback, unknown_counts = data_module.bearing_equal_weights(
            ["xjtu_Bearing1_5_s1", "unknown-sample"])
        np.testing.assert_array_equal(fallback, [1.0, 1.0])
        self.assertEqual(unknown_counts, {})

    def test_bearing_weights_change_only_weighted_training(self):
        """全 1 权重与原训练等价；不同轴承权重确实改变梯度更新。"""
        model_module, data_module = original_modules("B")
        rows = self._rows()
        selected = [row for row in rows if "Bearing1_5" in row["id"]][:3]
        selected += [row for row in rows if "Bearing2_5" in row["id"]][:1]
        features = np.asarray([data_module.flatten(row["inputs"])[1] for row in selected])
        targets = np.asarray([row["answer"] for row in selected])
        weights, _ = data_module.bearing_equal_weights([row["id"] for row in selected])
        ordinary = model_module.Model.load(BASELINE)  # 原逐行等权训练作为对照。
        unit_weighted = model_module.Model.load(BASELINE)  # 显式全 1 权重不应改变行为。
        bearing_weighted = model_module.Model.load(BASELINE)  # 轴承等权应改变更新。
        ordinary.fit(features, targets, 1)
        unit_weighted.fit(features, targets, 1, sample_weights=np.ones(len(selected)))
        bearing_weighted.fit(features, targets, 1, sample_weights=weights)
        for name in ordinary.params:
            np.testing.assert_array_equal(ordinary.params[name], unit_weighted.params[name])
        self.assertGreater(np.linalg.norm(ordinary.params["w2"] - bearing_weighted.params["w2"]), 0)

    def test_normalization_update_preserves_temporal_prediction(self):
        """只换训练池统计量时，未裁剪的时间预测保持同一数值。"""
        model_module, _ = original_modules("B")
        model = model_module.Model.load(BASELINE)
        model.enable_temporal_window(5)
        model.params["temporal_w"][:] = 0.002
        # 合成特征限制在父均值附近，避免输入裁剪影响坐标换算。
        current = np.stack((model.mean + model.scale * 0.1,
                            model.mean - model.scale * 0.1))
        windows = np.repeat(current[:, None, :], 5, axis=1)
        windows[:, 0, :] += model.scale * 0.02
        before = model.predict(current, windows)
        targets = np.asarray([model.meta["target_mean"] - 10,
                              model.meta["target_mean"] + 10])
        model.adapt_normalization(current, targets, 0.25)
        after = model.predict(current, windows)
        np.testing.assert_allclose(after, before, rtol=1e-12, atol=1e-8)

    def test_trainer_and_sdk_line_protocol(self):
        """候选从官方父检查点续训，逐行输出与本地顺序预测一致。"""
        rows = self._rows()
        train_rows = [row for row in rows if "Bearing1_5" in row["id"]][:30]
        train_rows += [row for row in rows if "Bearing2_5" in row["id"]][:10]
        validation_rows = [row for row in rows if "Bearing3_5" in row["id"]][:8]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary)
            train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
            for path, selected in ((train_path, train_rows), (validation_path, validation_rows)):
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
                                encoding="utf-8")
            output = root / "candidate"
            command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "B",
                       "--train", str(train_path), "--validation", str(validation_path),
                       "--resume", str(BASELINE), "--output", str(output),
                       "--epochs", "1", "--sequence-length", "5",
                       "--degradation-features", "--bearing-weighting", "bearing-equal"]
            completed = subprocess.run(command, cwd=PACKAGE, env=TRAINER_ENV, capture_output=True,
                                       text=True, encoding="utf-8", timeout=90, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "training.json").read_text(encoding="utf-8"))
            self.assertGreater(report["final_steps"], report["initial_steps"])
            self.assertTrue(report["temporal_window"]["migrated_from_parent"])
            self.assertEqual(report["temporal_window"]["length"], 5)
            self.assertEqual(report["temporal_window"]["degradation_features"],
                             ["positive_excess", "negative_excess", "window_spread"])
            self.assertEqual(report["bearing_weighting"],
                             {"mode": "bearing-equal",
                              "requested_mode": "bearing-equal",
                              "bearing_counts": {"Bearing1_5": 30, "Bearing2_5": 10}})
            model_module, _ = original_modules("B")
            trained = model_module.Model.load(output / "checkpoint.npz")
            self.assertGreater(np.linalg.norm(trained.params["degradation_w"]), 0)
            self.assertGreater(np.linalg.norm(trained.first["degradation_w"]), 0)
            self.assertGreater(np.linalg.norm(trained.second["degradation_w"]), 0)

            reset_online_prediction_state()
            requests = "".join(json.dumps({"task": "regression", "inputs": row["inputs"]}) + "\n"
                               for row in validation_rows)
            reader, writer = io.StringIO(requests), io.StringIO()
            with patch("contest_harness.predict.model_dir", return_value=output), \
                 patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(output / "checkpoint.npz"),
                                      "CONTEST_DATASET_KEY": "B"}), redirect_stdout(io.StringIO()):
                serve_predictions(contest_submission.predict, reader, writer)
            actual = [json.loads(line) for line in writer.getvalue().splitlines()]
            expected = predict_rows("B", output / "checkpoint.npz", validation_rows)
            self.assertEqual(len(actual), len(validation_rows))
            for received, wanted in zip(actual, expected):
                self.assertAlmostEqual(received["outputs"]["value"], wanted["outputs"]["value"])

    def test_opaque_ids_train_single_cnn_with_weighting_fallback(self):
        """B 的公开行只有不透明 ID 时，CNN 与可选轴承等权仍能完成训练。"""
        rows = [json.loads(json.dumps(row)) for row in self._rows()[:24]]
        for index, row in enumerate(rows):
            row["id"] = f"opaque-{index:03d}"
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as directory:
            work = Path(directory)
            train_path = work / "train.jsonl"
            validation_path = work / "validation.jsonl"
            train_path.write_text("".join(json.dumps(row) + "\n" for row in rows[:20]),
                                  encoding="utf-8")
            validation_path.write_text("".join(json.dumps(row) + "\n" for row in rows[20:]),
                                       encoding="utf-8")
            output = work / "candidate"
            command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "B",
                       "--train", str(train_path), "--validation", str(validation_path),
                       "--resume", str(BASELINE), "--output", str(output), "--epochs", "1",
                       "--sequence-length", "10", "--cnn-mode", "single",
                       "--cnn-initialization", "fresh", "--single-architecture", "3x32-mean-12",
                       "--normalization-blend", "1", "--bearing-weighting", "bearing-equal"]
            completed = subprocess.run(command, cwd=PACKAGE, env=TRAINER_ENV,
                                       capture_output=True, text=True, encoding="utf-8",
                                       timeout=90, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(report["bearing_weighting"],
                             {"mode": "sample", "requested_mode": "bearing-equal",
                              "bearing_counts": {}})
            self.assertEqual(report["temporal_window"]["continuity_threshold"], 0.0)

    def test_history_modes_keep_causal_sdk_predictions(self):
        """两种历史候选从官方父模型续训，参考库只含训练轴承且逐行预测一致。"""
        rows = self._rows()
        train_rows = [row for row in rows if "Bearing1_5" in row["id"]][:40]
        train_rows += [row for row in rows if "Bearing2_5" in row["id"]][:40]
        validation_rows = [row for row in rows if "Bearing3_5" in row["id"]][:30]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as temporary:
            root = Path(temporary)
            train_path, validation_path = root / "train.jsonl", root / "validation.jsonl"
            for path, selected in ((train_path, train_rows), (validation_path, validation_rows)):
                path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in selected),
                                encoding="utf-8")
            for mode in ("long-history", "trajectory-similarity"):
                with self.subTest(mode=mode):
                    output = root / mode
                    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "B",
                               "--train", str(train_path), "--validation", str(validation_path),
                               "--resume", str(BASELINE), "--output", str(output),
                               "--epochs", "1", "--sequence-length", "5", "--history-mode", mode]
                    completed = subprocess.run(command, cwd=PACKAGE, env=TRAINER_ENV, capture_output=True,
                                               text=True, encoding="utf-8", timeout=90, check=False)
                    self.assertEqual(completed.returncode, 0, completed.stderr)
                    report = json.loads((output / "training.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["history_support"]["mode"], mode)
                    self.assertIn("history.py", report["source_sha256"])
                    model_module, _ = original_modules("B")
                    checkpoint = output / "checkpoint.npz"
                    model = model_module.Model.load(checkpoint)
                    self.assertEqual(model.meta["history_support"]["mode"], mode)
                    if mode == "trajectory-similarity":
                        bearings = {segment["bearing"] for segment in model.meta["history_support"]["segments"]}
                        self.assertTrue(bearings <= {"Bearing1_5", "Bearing2_5"})
                    prefix = predict_rows("B", checkpoint, validation_rows[:15])
                    full = predict_rows("B", checkpoint, validation_rows)
                    self.assertEqual(prefix, full[:15])
                    reset_online_prediction_state()
                    requests = "".join(json.dumps({"task": "regression", "inputs": row["inputs"]}) + "\n"
                                       for row in validation_rows)
                    reader, writer = io.StringIO(requests), io.StringIO()
                    with patch("contest_harness.predict.model_dir", return_value=output), \
                         patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(checkpoint),
                                              "CONTEST_DATASET_KEY": "B"}), redirect_stdout(io.StringIO()):
                        serve_predictions(contest_submission.predict, reader, writer)
                    received = [json.loads(line) for line in writer.getvalue().splitlines()]
                    for actual, expected in zip(received, full):
                        self.assertAlmostEqual(actual["outputs"]["value"], expected["outputs"]["value"])

    def test_similarity_uses_recent_history_when_reference_is_shorter(self):
        """目标历史长于合法参考段时仍比较最近的可匹配片段。"""
        from zhixun_sdk.industrial import bearing_history_module

        support = {"feature_indices": [0, 1, 2, 3], "feature_center": [0.0] * 4,
                   "feature_scale": [1.0] * 4,
                   "segments": [{"bearing": "Bearing1_5", "values": [[0.0] * 4] * 8,
                                 "rul": [float(80 - index) for index in range(8)]}]}
        history = [np.zeros(34, dtype=np.float64) for _ in range(20)]
        matched, blend = bearing_history_module()._similar_rul(history, support, 100.0)
        self.assertEqual(matched, 73.0)
        self.assertGreater(blend, 0)


if __name__ == "__main__":
    unittest.main()
