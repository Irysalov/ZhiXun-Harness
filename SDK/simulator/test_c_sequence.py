"""核对 C 因果时间模型的父权重迁移、设备隔离与预测入口。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))

from zhixun_sdk.industrial import (original_modules, predict_one, predict_rows,
                                   reset_online_prediction_state)  # noqa: E402


PARENT = SDK_ROOT / "industrial_baselines" / "cpu-c-guide-20261110-v1" / "checkpoint.npz"
PUBLIC = SDK_ROOT / "industrial_baselines" / "cpu-c-guide-20261110-v1" / "public" / "train.jsonl"


class CSequenceTests(unittest.TestCase):
    """使用原始 C 父检查点核实续训前预测不变及新增权重可持久化。"""

    def test_migration_and_online_prediction(self):
        """迁移时预测与父模型相同，训练和重载后仍能逐行预测。"""
        model_module, data_module = original_modules("C")
        with PUBLIC.open(encoding="utf-8") as stream:
            rows = [json.loads(next(stream)) for _ in range(8)]
        features = np.asarray([data_module.flatten(row["inputs"])[1] for row in rows])
        labels = np.asarray([row["answer"] for row in rows], dtype=np.float64)
        parent = model_module.Model.load(PARENT)
        model = model_module.Model.load(PARENT)
        self.assertTrue(model.enable_temporal_window(5))
        self.assertTrue(model.enable_degradation_features())
        windows = data_module.detected_engine_windows(
            [row["id"] for row in rows], features, 5, model.scale, 1e6)
        np.testing.assert_array_equal(model.predict(features, windows), parent.predict(features))
        self.assertEqual(model.meta["parameter_count"], parent.meta["parameter_count"] + 24 * 7)
        model.meta.update(optimizer="AdamW", weight_decay=.01)
        model.fit(features, labels, 1, windows=windows)
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as directory:
            checkpoint = Path(directory) / "checkpoint.npz"
            model.save(checkpoint)
            restored = model_module.Model.load(checkpoint)
            self.assertEqual(restored.meta["steps"], parent.meta["steps"] + 1)
            self.assertEqual(len(predict_rows("C", checkpoint, rows)), len(rows))

    def test_windows_stop_at_engine_boundary(self):
        """训练窗口不跨发动机，也不跨缺失的循环编号。"""
        _, data_module = original_modules("C")
        ids = ["fd001_train_u001_c001", "fd001_train_u001_c002",
               "fd001_train_u002_c001", "fd001_train_u002_c003"]
        features = np.asarray([[1.0] * 24, [2.0] * 24,
                               [3.0] * 24, [4.0] * 24])
        windows = data_module.detected_engine_windows(ids, features, 3,
                                                      np.ones(24), 1e6)
        np.testing.assert_array_equal(windows[1, -2:], features[:2])
        np.testing.assert_array_equal(windows[2], np.repeat(features[2:3], 3, axis=0))
        np.testing.assert_array_equal(windows[3], np.repeat(features[3:4], 3, axis=0))

    def test_continuity_policy_uses_only_training_pairs(self):
        """可选门槛只改变训练池配对的分位数，不改变默认严格模式。"""
        _, data_module = original_modules("C")
        ids = [f"fd001_train_u{engine:04d}_c{cycle:05d}"
               for engine in range(1, 5) for cycle in range(1, 13)]
        features = np.asarray([[float(cycle) + engine * .01] * 24
                               for engine in range(1, 5) for cycle in range(1, 13)])
        with patch.dict(os.environ, {"ZHIXUN_C_CONTINUITY_POLICY": "strict"}):
            strict, strict_report = data_module.continuity_threshold(
                ids, features, np.ones(24))
        with patch.dict(os.environ, {"ZHIXUN_C_CONTINUITY_POLICY": "negative-10"}):
            relaxed, relaxed_report = data_module.continuity_threshold(
                ids, features, np.ones(24))
        self.assertEqual(strict_report["policy"], "strict")
        self.assertEqual(relaxed_report["policy"], "negative-10")
        self.assertGreaterEqual(relaxed, strict)
        with patch.dict(os.environ, {"ZHIXUN_C_CONTINUITY_POLICY": "unknown"}):
            with self.assertRaisesRegex(ValueError, "strict 或 negative-10"):
                data_module.continuity_threshold(ids, features, np.ones(24))

    def test_causal_smoothing_matches_online_history(self):
        """十八点均值不读未来行，训练与逐行预测共用同样的历史变换。"""
        _, data_module = original_modules("C")
        ids = [f"fd001_train_u0001_c{cycle:05d}" for cycle in range(1, 4)]
        ids += ["fd001_train_u0002_c00001", "fd001_train_u0002_c00003"]
        features = np.asarray([[float(index)] * 24 for index in range(1, 6)])
        scale = np.ones(24)
        raw_windows = data_module.detected_engine_windows(ids, features, 27, scale, 1e6)
        preprocessing = {"smoothing_length": 18,
                         "selected_feature_indices": list(range(24))}
        smoothed = data_module.transform_raw_window(raw_windows, preprocessing)
        self.assertAlmostEqual(smoothed[1, -1, 0], (17 + 2) / 18)
        np.testing.assert_array_equal(smoothed[3], np.repeat(features[3:4], 10, axis=0))
        np.testing.assert_array_equal(smoothed[4], np.repeat(features[4:5], 10, axis=0))
        altered = features.copy()
        altered[2] += 1000
        earlier = data_module.detected_engine_windows(ids, altered, 27, scale, 1e6)
        np.testing.assert_array_equal(
            data_module.transform_raw_window(earlier, preprocessing)[:2], smoothed[:2])
        model = SimpleNamespace(meta={"temporal_window_length": 10,
                                      "continuity_threshold": 1e6,
                                      "input_preprocessing": {**preprocessing,
                                                               "raw_scale": scale.tolist()}},
                                scale=scale)
        stream = data_module.model_input_stream(model)
        for index in range(3):
            current, window = data_module.prepare_model_input(model, stream.push(features[index]))
            np.testing.assert_array_equal(window, smoothed[index])
            np.testing.assert_array_equal(current, smoothed[index, -1])

    def test_sensor_selection_uses_training_trajectories(self):
        """按训练发动机的时间相关性选九个传感器，并保留三个工况输入。"""
        _, data_module = original_modules("C")
        with PUBLIC.open(encoding="utf-8") as source:
            paths, _ = data_module.flatten(json.loads(next(source))["inputs"])
        ids = [f"fd001_train_u{engine:04d}_c{cycle:05d}"
               for engine in (1, 2) for cycle in range(1, 21)]
        features = np.zeros((len(ids), 24), dtype=np.float64)
        features[:, 23] = 100.0
        for row, identity in enumerate(ids):
            cycle = int(identity.rsplit("_c", 1)[1])
            features[row, :9] = cycle
            features[row, 9:21] = 5.0
        raw_windows = data_module.detected_engine_windows(
            ids, features, 10, np.ones(24), 1e6)
        preprocessing = data_module.build_preprocessing(
            "select", ids, raw_windows, paths, np.ones(24), "sha256:training-only")
        self.assertEqual(preprocessing["selected_feature_indices"],
                         list(range(9)) + [21, 22, 23])
        self.assertEqual(preprocessing["selection_train_sha256"], "sha256:training-only")
        self.assertEqual(preprocessing["selection_diagnostics"]["usable_engines"], 2)
        screened = data_module.transform_raw_window(raw_windows, preprocessing)
        np.testing.assert_array_equal(screened[:, :, 9:21], 0.0)

    def test_unknown_engine_ids_keep_all_sensor_features(self):
        """没有可识别发动机轨迹时，筛选请求回退为全部特征。"""
        _, data_module = original_modules("C")
        with PUBLIC.open(encoding="utf-8") as source:
            row = json.loads(next(source))
        paths, values = data_module.flatten(row["inputs"])
        features = np.asarray([values, values], dtype=np.float64)
        ids = ["opaque-1", "opaque-2"]
        windows = data_module.detected_engine_windows(
            ids, features, 10, np.ones(len(paths)), 1e6)
        preprocessing = data_module.build_preprocessing(
            "select", ids, windows, paths, np.ones(len(paths)), "sha256:training-only")
        self.assertEqual(preprocessing["selected_feature_indices"], list(range(len(paths))))
        self.assertEqual(preprocessing["selection_diagnostics"]["status"],
                         "skipped_no_engine_ids")
        np.testing.assert_array_equal(windows[0], np.repeat(features[:1], 10, axis=0))

    def test_opaque_ids_train_single_cnn_with_selection_fallback(self):
        """C 的训练行没有发动机编号时，CNN 仍能完成传感器筛选分支。"""
        baseline_root = SDK_ROOT / "submission/industrial_models/cpu-c-guide-20261110-v1"
        with PUBLIC.open(encoding="utf-8") as source:
            rows = [json.loads(next(source)) for _ in range(24)]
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
            command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "C",
                       "--train", str(train_path), "--validation", str(validation_path),
                       "--resume", str(PARENT), "--output", str(output), "--epochs", "1",
                       "--sequence-length", "10", "--cnn-mode", "single",
                       "--cnn-initialization", "fresh", "--normalization-blend", "1",
                       "--input-preprocessing", "select"]
            environment = {**os.environ, "PYTHONPATH": str(SDK_ROOT / "submission") +
                           os.pathsep + os.environ.get("PYTHONPATH", "")}
            completed = subprocess.run(command, cwd=baseline_root,
                                       env=environment, capture_output=True, text=True,
                                       encoding="utf-8", timeout=90, check=False)
            self.assertEqual(completed.returncode, 0, completed.stderr)
            report = json.loads((output / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(report["preprocessing"]["selection_diagnostics"]["status"],
                             "skipped_no_engine_ids")

    def test_preprocessing_train_and_prediction_entries_agree(self):
        """三种新模式能训练、保存，并在批量与 SDK 逐行入口给出同一预测。"""
        baseline_root = SDK_ROOT / "submission/industrial_models/cpu-c-guide-20261110-v1"
        with PUBLIC.open(encoding="utf-8") as source:
            rows = [json.loads(next(source)) for _ in range(32)]
        cloned = [json.loads(json.dumps(row)) for row in rows[:24]]  # 第二台训练发动机用于标定非零接续门槛。
        for row in cloned:
            row["id"] = row["id"].replace("_u0001_", "_u0999_")
            row["inputs"]["sensors"] = [value + 10 for value in row["inputs"]["sensors"]]
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as directory:
            work = Path(directory)
            training = work / "train.jsonl"
            validation = work / "validation.jsonl"
            training.write_text("".join(json.dumps(row) + "\n" for row in rows[:24] + cloned),
                                encoding="utf-8")
            validation.write_text("".join(json.dumps(row) + "\n" for row in rows[24:]), encoding="utf-8")
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(SDK_ROOT / "submission") + os.pathsep + environment.get("PYTHONPATH", "")
            environment["PYTHONIOENCODING"] = "utf-8"
            for mode in ("smooth", "select", "smooth-select"):
                with self.subTest(mode=mode):
                    output = work / mode
                    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "C",
                               "--train", str(training), "--validation", str(validation),
                               "--resume", str(PARENT), "--output", str(output),
                               "--epochs", "1", "--sequence-length", "10", "--cnn-mode", "single",
                               "--cnn-initialization", "fresh", "--normalization-blend", "1",
                               "--input-preprocessing", mode]
                    result = subprocess.run(command, cwd=baseline_root, env=environment,
                                            text=True, encoding="utf-8", errors="replace",
                                            capture_output=True, check=False)
                    self.assertEqual(result.returncode, 0, result.stderr)
                    report = json.loads((output / "training.json").read_text(encoding="utf-8"))
                    self.assertEqual(report["preprocessing"]["mode"], mode)
                    self.assertGreater(report["temporal_window"]["continuity_threshold"], 0)
                    if "select" in mode:
                        self.assertEqual(report["preprocessing"]["selection_train_sha256"],
                                         report["train_sha256"])
                    checkpoint = output / "checkpoint.npz"
                    expected = predict_rows("C", checkpoint, rows[24:])
                    reset_online_prediction_state()
                    observed = [predict_one(SimpleNamespace(dataset_key="C", artifact_id=mode,
                                                            inputs=row["inputs"]), output)
                                for row in rows[24:]]
                    for bulk, one in zip(expected, observed):
                        self.assertAlmostEqual(bulk["outputs"]["value"], one["value"])

    def test_fpt_labels_use_only_complete_training_trajectories(self):
        """完整训练发动机才重构健康期标签；门控标签与两种预测入口保持原样。"""
        baseline_root = SDK_ROOT / "submission/industrial_models/cpu-c-guide-20261110-v1"
        with PUBLIC.open(encoding="utf-8") as source:
            validation_rows = [json.loads(next(source)) for _ in range(8)]
        template = validation_rows[0]["inputs"]  # 使用真实 C 特征结构构造可辨识的训练退化轨迹。
        training_rows = []  # 一台完整轨迹和一台仍未到失效点的可见轨迹。
        for unit, length in ((999, 60), (998, 30)):
            for cycle in range(1, length + 1):
                inputs = json.loads(json.dumps(template))
                inputs["sensors"][:6] = [value + .3 * max(0, cycle - 20)
                                          for value in inputs["sensors"][:6]]
                training_rows.append({"id": f"fd001_train_u{unit:04d}_c{cycle:05d}",
                                      "inputs": inputs, "answer": 60 - cycle})
        with tempfile.TemporaryDirectory(dir=SDK_ROOT / "simulator") as directory:
            work = Path(directory)
            training = work / "train.jsonl"
            validation = work / "validation.jsonl"
            training.write_text("".join(json.dumps(row) + "\n" for row in training_rows), encoding="utf-8")
            validation.write_text("".join(json.dumps(row) + "\n" for row in validation_rows),
                                  encoding="utf-8")
            output = work / "fpt-candidate"
            environment = os.environ.copy()
            environment["PYTHONPATH"] = str(SDK_ROOT / "submission") + os.pathsep + environment.get("PYTHONPATH", "")
            environment["PYTHONIOENCODING"] = "utf-8"
            command = [sys.executable, "-B", "-m", "baselines.train", "--profile", "C",
                       "--train", str(training), "--validation", str(validation),
                       "--resume", str(PARENT), "--output", str(output),
                       "--epochs", "1", "--sequence-length", "10", "--cnn-mode", "single",
                       "--cnn-initialization", "fresh", "--normalization-blend", "1",
                       "--fpt-label-mode", "plateau"]
            result = subprocess.run(command, cwd=baseline_root, env=environment,
                                    text=True, encoding="utf-8", errors="replace",
                                    capture_output=True, check=False)
            self.assertEqual(result.returncode, 0, result.stderr)
            report = json.loads((output / "training.json").read_text(encoding="utf-8"))
            self.assertEqual(report["fpt_labels"]["engines_with_fpt"], 1)
            self.assertGreater(report["fpt_labels"]["changed_rows"], 0)
            self.assertEqual(report["fpt_labels"]["source_train_sha256"], report["train_sha256"])
            checkpoint = output / "checkpoint.npz"
            model_module, _ = original_modules("C")
            self.assertEqual(model_module.Model.load(checkpoint).meta["fpt_label_mode"], "plateau")
            expected = predict_rows("C", checkpoint, validation_rows)
            reset_online_prediction_state()
            observed = [predict_one(SimpleNamespace(dataset_key="C", artifact_id="fpt-test",
                                                    inputs=row["inputs"]), output)
                        for row in validation_rows]
            for bulk, one in zip(expected, observed):
                self.assertAlmostEqual(bulk["outputs"]["value"], one["value"])


if __name__ == "__main__":
    unittest.main()
