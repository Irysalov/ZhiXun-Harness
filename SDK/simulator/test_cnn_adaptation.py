"""核验 B/C CNN 迁移、因果输入、续训与检查点保存。"""

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))

from zhixun_sdk.industrial import original_modules, predict_rows
from zhixun_sdk.cnn_adaptation import (initialize_paper_from_scratch,
                                       paper_forward, paper_gradients,
                                       single_forward, single_gradients,
                                       SINGLE_ARCHITECTURES)
from zhixun_sdk import bearing_paper_first


class CnnAdaptationTests(unittest.TestCase):
    """使用真实赛事父检查点检查三种结构的续训语义。"""

    def test_migration_and_continuation(self):
        """迁移不改变父预测，训练后检查点可再次读取并保持相同预测。"""
        for task_id in ("B", "C"):
            model_module, _ = original_modules(task_id)
            package = "cpu-b-rul-20261110-v1" if task_id == "B" else "cpu-c-guide-20261110-v1"
            checkpoint = SDK_ROOT / "industrial_baselines" / package / "checkpoint.npz"
            for mode in ("residual", "converted", "paper"):
                with self.subTest(task=task_id, mode=mode):
                    model = model_module.Model.load(checkpoint)
                    source_steps = model.meta["steps"]  # 父优化器步数必须在迁移后保留。
                    rng = np.random.default_rng(42)
                    current = model.mean + rng.normal(0, 0.2, (12, len(model.meta["paths"]))) * model.scale
                    window_length = 10 if mode == "paper" else 5  # 论文结构实验使用 10 点历史。
                    windows = np.repeat(current[:, None, :], window_length, axis=1)
                    windows[:, :-1, :] += rng.normal(0, 0.02, windows[:, :-1, :].shape) * model.scale
                    before = model.predict(current)
                    self.assertTrue(model.enable_cnn(mode, window_length))
                    np.testing.assert_allclose(model.predict(current, windows), before, atol=1e-8, rtol=0)
                    self.assertEqual(model.meta["steps"], source_steps)
                    targets = np.linspace(50, 70, len(current))
                    model.adapt_normalization(current, targets, 0.2)
                    np.testing.assert_allclose(model.predict(current, windows), before, atol=1e-8, rtol=0)
                    model.fit(current, targets, 1, windows=windows)
                    self.assertGreater(model.meta["steps"], source_steps)
                    trained_prediction = model.predict(current, windows)  # 已学到 CNN 权重后的换算对照。
                    model.adapt_normalization(current, targets, 0.2)
                    np.testing.assert_allclose(model.predict(current, windows),
                                               trained_prediction, atol=1e-8, rtol=0)
                    with tempfile.TemporaryDirectory() as directory:
                        output = Path(directory) / "checkpoint.npz"
                        model.save(output)
                        restored = model_module.Model.load(output)
                        np.testing.assert_allclose(restored.predict(current, windows),
                                                   model.predict(current, windows), atol=1e-10, rtol=0)
                        self.assertEqual(restored.meta["cnn_mode"], mode)

    def test_paper_fresh_initialization_is_explicit_and_continues(self):
        """随机 CNN 不继承父权重或动量；保存后可从该随机模型继续训练。"""
        model_module, _ = original_modules("B")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        model = model_module.Model.load(checkpoint)
        parent_steps = model.meta["steps"]
        parent_weights = model.params["w1"].copy()
        model.enable_cnn("paper", 10)
        observations = np.repeat(model.mean[None, :], 12, axis=0)
        targets = np.linspace(20, 30, len(observations))
        model.adapt_normalization(observations, targets, 1)
        initialize_paper_from_scratch(model)
        self.assertFalse(np.array_equal(model.params["w1"], parent_weights))
        self.assertEqual(model.meta["optimizer_reset_step"], parent_steps)
        self.assertTrue(all(np.count_nonzero(value) == 0 for value in model.first.values()))
        self.assertTrue(all(np.count_nonzero(value) == 0 for value in model.second.values()))
        windows = np.repeat(observations[:, None, :], 10, axis=1)
        model.fit(observations, targets, 1, windows=windows)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "checkpoint.npz"
            model.save(output)
            restored = model_module.Model.load(output)
            self.assertEqual(restored.meta["cnn_initialization"], "fresh")
            self.assertEqual(restored.meta["steps"], model.meta["steps"])
            np.testing.assert_allclose(restored.predict(observations, windows),
                                       model.predict(observations, windows))

    def test_single_cnn_uses_only_its_own_weights(self):
        """单层网络只保存实际使用的 945 个参数，并可沿 SDK 检查点继续训练。"""
        model_module, _ = original_modules("B")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        model = model_module.Model.load(checkpoint)
        rng = np.random.default_rng(42)
        current = model.mean + rng.normal(0, .2, (12, len(model.meta["paths"]))) * model.scale
        targets = np.linspace(20, 30, len(current))
        model.adapt_normalization(current, targets, 1)
        self.assertTrue(model.enable_cnn("single", 10))
        self.assertEqual(model.meta["parameter_count"], 945)
        self.assertNotIn("w1", model.params)
        windows = np.repeat(current[:, None, :], 10, axis=1)
        model.fit(current, targets, 1, windows=windows)
        before = model.predict(current, windows)
        model.adapt_normalization(current, targets, .2)
        np.testing.assert_allclose(model.predict(current, windows), before, atol=1e-8, rtol=0)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "checkpoint.npz"
            model.save(output)
            restored = model_module.Model.load(output)
            np.testing.assert_allclose(restored.predict(current, windows), before, atol=1e-8, rtol=0)

    def test_c_single_cnn_three_channel_options(self):
        """C 的 8/16/32 通道均可从父检查点建网、训练、保存并继承。"""
        model_module, _ = original_modules("C")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-c-guide-20261110-v1/checkpoint.npz"
        for channels in (8, 16, 32):
            with self.subTest(channels=channels):
                model = model_module.Model.load(checkpoint)
                current = np.repeat(model.mean[None, :], 12, axis=0)
                current += np.linspace(-.1, .1, 12)[:, None] * model.scale
                targets = np.linspace(20, 30, len(current))
                model.adapt_normalization(current, targets, 1)
                architecture = f"3x{channels}-mean-12"  # 仅通道数变化，其余结构相同。
                self.assertTrue(model.enable_cnn("single", 10, architecture))
                self.assertNotIn("w1", model.params)
                windows = np.repeat(current[:, None, :], 10, axis=1)
                model.fit(current, targets, 1, windows=windows)
                before = model.predict(current, windows)
                model.adapt_normalization(current, targets, .2)
                np.testing.assert_allclose(model.predict(current, windows), before, atol=1e-8, rtol=0)
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "checkpoint.npz"
                    model.save(output)
                    restored = model_module.Model.load(output)
                    self.assertFalse(restored.enable_cnn("single", 10, architecture))
                    np.testing.assert_allclose(restored.predict(current, windows), before,
                                               atol=1e-8, rtol=0)

    def test_single_cnn_gradient(self):
        """单层卷积和回归头的解析梯度与有限差分一致。"""
        model_module, _ = original_modules("B")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        model = model_module.Model.load(checkpoint)
        model.enable_cnn("single", 10)
        rng = np.random.default_rng(17)
        windows = rng.normal(size=(4, 10, 34))
        output, cache = single_forward(windows, model.params)
        expected = output + .2
        gradients = single_gradients(cache, 2 * (output - expected) / len(windows), model.params)
        for name in ("single_conv_w", "single_dense_w", "single_output_w"):
            index = tuple(0 for _ in model.params[name].shape)
            original = model.params[name][index]
            model.params[name][index] = original + 1e-5
            plus = float(np.mean((single_forward(windows, model.params)[0] - expected) ** 2))
            model.params[name][index] = original - 1e-5
            minus = float(np.mean((single_forward(windows, model.params)[0] - expected) ** 2))
            model.params[name][index] = original
            self.assertAlmostEqual(float(gradients[name][index]),
                                   (plus - minus) / 2e-5, delta=1e-5)

    def test_single_architecture_variants_resume(self):
        """各单层结构只保存实际使用的张量，读取后能保持预测并继续训练。"""
        model_module, _ = original_modules("B")
        parent = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        expected_parameters = {"3x8-mean-12": 945, "3x16-mean-12": 1865,
                               "3x8-flat-12": 1617,
                               "3x8-mean-50": 1325, "3x32-mean-12": 3705,
                               "2x8-mean-12": 673}
        for architecture in SINGLE_ARCHITECTURES:
            with self.subTest(architecture=architecture):
                model = model_module.Model.load(parent)
                observations = np.repeat(model.mean[None, :], 8, axis=0)
                targets = np.linspace(20, 40, len(observations))
                model.adapt_normalization(observations, targets, 1)
                model.enable_cnn("single", 10, single_architecture=architecture)
                self.assertEqual(model.meta["parameter_count"], expected_parameters[architecture])
                windows = np.repeat(observations[:, None, :], 10, axis=1)
                model.fit(observations, targets, 2, windows=windows)
                before = model.predict(observations, windows)
                with tempfile.TemporaryDirectory() as directory:
                    checkpoint = Path(directory) / "checkpoint.npz"
                    model.save(checkpoint)
                    restored = model_module.Model.load(checkpoint)
                    np.testing.assert_allclose(restored.predict(observations, windows), before)
                    self.assertFalse(restored.enable_cnn("single", 10,
                                                         single_architecture=architecture))
                    restored.fit(observations, targets, 1, windows=windows)
                    self.assertEqual(restored.meta["epochs"], model.meta["epochs"] + 1)

    def test_flat_single_gradient(self):
        """展平后卷积与回归头的解析梯度和有限差分一致。"""
        model_module, _ = original_modules("B")
        parent = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        model = model_module.Model.load(parent)
        model.enable_cnn("single", 10, single_architecture="3x8-flat-12")
        windows = np.random.default_rng(17).normal(size=(4, 10, 34))
        output, cache = single_forward(windows, model.params, "flat")
        target = output + 0.2
        gradients = single_gradients(cache, 2 * (output - target) / len(windows), model.params)
        for name in ("single_conv_w", "single_dense_w", "single_output_w"):
            index = tuple(0 for _ in model.params[name].shape)
            value = model.params[name][index]
            model.params[name][index] = value + 1e-5
            plus = float(np.mean((single_forward(windows, model.params, "flat")[0] - target) ** 2))
            model.params[name][index] = value - 1e-5
            minus = float(np.mean((single_forward(windows, model.params, "flat")[0] - target) ** 2))
            model.params[name][index] = value
            self.assertAlmostEqual(float(gradients[name][index]),
                                   (plus - minus) / 2e-5, delta=1e-5)

    def test_paper_gradient(self):
        """对比三层 CNN 的解析梯度与有限差分，检查手写反向传播。"""
        for task_id in ("B", "C"):
            with self.subTest(task=task_id):
                model_module, _ = original_modules(task_id)
                package = "cpu-b-rul-20261110-v1" if task_id == "B" else "cpu-c-guide-20261110-v1"
                checkpoint = SDK_ROOT / "industrial_baselines" / package / "checkpoint.npz"
                model = model_module.Model.load(checkpoint)
                model.enable_cnn("paper", 10)
                rng = np.random.default_rng(7)
                windows = rng.normal(0, 0.2, (3, 10, len(model.meta["paths"])))
                # 先让新增输出路径得到非零梯度，再检查各卷积层的反向传播。
                model.params["paper_output_w"][:] = 0.01
                output, cache = paper_forward(model, windows)
                target = output + 0.2
                delta = 2 * (output - target) / len(windows)
                gradients = paper_gradients(model, cache, delta)
                for name in ("w1", "paper_lag_w", "paper_extra_w", "paper_conv2_w",
                             "paper_conv3_w", "paper_dense_w", "paper_output_w"):
                    if model.params[name].size == 0:
                        continue
                    index = tuple(0 for _ in model.params[name].shape)
                    value = model.params[name][index]
                    epsilon = 1e-5
                    model.params[name][index] = value + epsilon
                    plus = float(np.mean((paper_forward(model, windows)[0] - target) ** 2))
                    model.params[name][index] = value - epsilon
                    minus = float(np.mean((paper_forward(model, windows)[0] - target) ** 2))
                    model.params[name][index] = value
                    self.assertAlmostEqual(float(gradients[name][index]),
                                           (plus - minus) / (2 * epsilon), delta=1e-5)

    def test_paper_sdk_prediction_is_causal(self):
        """镜像预测入口按行积累历史，后续数据不能改变此前行的预测。"""
        stream_root = SDK_ROOT.parent.parent / "_datasets/processed/monitor-stream-v1"
        for task_id in ("B", "C"):
            with self.subTest(task=task_id):
                model_module, _ = original_modules(task_id)
                package = "cpu-b-rul-20261110-v1" if task_id == "B" else "cpu-c-guide-20261110-v1"
                checkpoint = SDK_ROOT / "industrial_baselines" / package / "checkpoint.npz"
                model = model_module.Model.load(checkpoint)
                model.enable_cnn("paper", 10)
                with tempfile.TemporaryDirectory() as directory:
                    candidate = Path(directory) / "checkpoint.npz"
                    model.save(candidate)
                    rows = [json.loads(line) for line in
                            (stream_root / task_id / "round-10.jsonl").read_text(encoding="utf-8").splitlines()[:12]]
                    prefix = predict_rows(task_id, candidate, rows[:6])
                    complete = predict_rows(task_id, candidate, rows)
                    self.assertEqual(prefix, complete[:6])

    def test_paper_first_variants_train_and_resume(self):
        """六种单因素设置均能从 B 父检查点初始化、训练、保存并续训。"""
        model_module, _ = original_modules("B")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        for variant in bearing_paper_first.VARIANTS:
            with self.subTest(variant=variant):
                model = model_module.Model.load(checkpoint)
                rng = np.random.default_rng(31)
                current = model.mean + rng.normal(0, .1, (12, len(model.meta["paths"]))) * model.scale
                windows = np.repeat(current[:, None, :], bearing_paper_first.HISTORY_LENGTH, axis=1)
                targets = np.linspace(20, 100, len(current))
                self.assertTrue(model.enable_cnn("paper-first", bearing_paper_first.HISTORY_LENGTH,
                                                 variant))
                normalized_rows = bearing_paper_first.scaler_rows(model, current, windows)
                model.adapt_normalization(normalized_rows, targets, 1)
                if variant == "afcm":
                    bearing_paper_first.fit_afcm(model, current, windows, targets)
                sample_ids = [f"xjtu_Bearing1_1_s{index + 1:04d}" for index in range(len(current))]
                model.fit(current, targets, 2, windows=windows, sample_ids=sample_ids)
                expected = model.predict(current, windows)
                self.assertTrue(np.all(np.isfinite(expected)))
                with tempfile.TemporaryDirectory() as directory:
                    output = Path(directory) / "checkpoint.npz"
                    model.save(output)
                    loaded = model_module.Model.load(output)
                    np.testing.assert_allclose(loaded.predict(current, windows), expected)
                    self.assertFalse(loaded.enable_cnn("paper-first", bearing_paper_first.HISTORY_LENGTH,
                                                       variant))
                    loaded.fit(current, targets, 1, windows=windows, sample_ids=sample_ids)
                    self.assertEqual(loaded.meta["epochs"], model.meta["epochs"] + 1)

    def test_paper_first_smoothing_uses_only_past(self):
        """第十个卷积时点的平滑只取该点之前的十八个输入。"""
        model_module, _ = original_modules("B")
        checkpoint = SDK_ROOT / "industrial_baselines/cpu-b-rul-20261110-v1/checkpoint.npz"
        model = model_module.Model.load(checkpoint)
        model.enable_cnn("paper-first", bearing_paper_first.HISTORY_LENGTH, "smooth")
        windows = np.arange(27, dtype=float)[None, :, None] * np.ones((1, 27, 34))
        current = windows[:, -1, :].copy()
        processed = bearing_paper_first.input_windows(model, current, windows)
        self.assertAlmostEqual(float(processed[0, 0, 0]), float(np.mean(np.arange(18))))
        self.assertAlmostEqual(float(processed[0, -1, 0]), float(np.mean(np.arange(9, 27))))


if __name__ == "__main__":
    unittest.main()
