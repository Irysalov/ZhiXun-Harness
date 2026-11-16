"""检验逐特征 K-S、校正阈值、样本不足和数据边界。"""

import unittest

from zhixun_harness.analysis.ks_drift import detect_ks_drift


def _rows(prefix, first, second):
    """生成只含 ID 和输入的样本，确认检测器不依赖标签。"""
    return [{"id": f"{prefix}-{index}", "inputs": {"features": [a, b]}}
            for index, (a, b) in enumerate(zip(first, second))]


class KSDriftTests(unittest.TestCase):
    """只验证检测器的统计接口，不把漂移告警等同训练决定。"""

    def setUp(self):
        self.spec = {"task_id": "A", "feature_count": 2}
        self.reference = _rows("reference", range(40), range(40))

    def test_shifted_feature_passes_bonferroni_threshold(self):
        """只有第一列明显变化时，返回两列统计量和校正后的阈值。"""
        current = _rows("current", range(100, 140), range(40))
        result = detect_ks_drift(self.reference, current, self.spec)
        self.assertEqual(result["status"], "tested")
        self.assertTrue(result["is_drift"])
        self.assertEqual(result["threshold"], 0.025)
        self.assertEqual(result["drifted_feature_indices"], [0])
        self.assertEqual(len(result["feature_p_values"]), 2)
        self.assertEqual(len(result["feature_distances"]), 2)

    def test_identical_distribution_does_not_alarm(self):
        """不同 ID 的同分布输入不会被判成漂移。"""
        current = _rows("current", range(40), range(40))
        result = detect_ks_drift(self.reference, current, self.spec)
        self.assertFalse(result["is_drift"])
        self.assertEqual(result["drifted_feature_indices"], [])

    def test_insufficient_rows_is_undetermined(self):
        """小样本不能被记录成确定的无漂移。"""
        result = detect_ks_drift(self.reference, _rows("new", range(4), range(4)), self.spec)
        self.assertEqual(result["status"], "insufficient_rows")
        self.assertIsNone(result["is_drift"])
        self.assertIsNone(result["feature_p_values"])

    def test_sampling_is_bounded_and_repeatable(self):
        """限量取样可复现，并保留原始及实际参与检验的样本量。"""
        current = _rows("current", range(40), range(40))
        first = detect_ks_drift(self.reference, current, self.spec, max_rows=20)
        second = detect_ks_drift(self.reference, current, self.spec, max_rows=20)
        self.assertEqual(first, second)
        self.assertEqual(first["reference_rows"], 40)
        self.assertEqual(first["reference_sampled_rows"], 20)

    def test_small_but_significant_shift_is_only_a_diagnostic(self):
        """大样本的显著 p 值仍需跨过实际分布差异门槛。"""
        reference = _rows("reference", range(2048), range(2048))
        current = _rows("current", range(150, 2198), range(2048))
        result = detect_ks_drift(reference, current, self.spec, min_distance=0.10)
        self.assertIn(0, result["statistically_significant_indices"])
        self.assertLess(result["feature_distances"][0], 0.10)
        self.assertFalse(result["is_drift"])
        self.assertEqual(result["drifted_feature_indices"], [])

    def test_overlap_and_feature_mismatch_are_rejected(self):
        """同一行不能同时进入参考与监测，特征列也不能错位。"""
        with self.assertRaisesRegex(ValueError, "IDs must be distinct"):
            detect_ks_drift(self.reference, self.reference, self.spec)
        wrong = _rows("current", range(40), range(40))
        wrong[0]["inputs"]["features"] = [1, 2, 3]
        with self.assertRaisesRegex(ValueError, "schema differs"):
            detect_ks_drift(self.reference, wrong, self.spec)


if __name__ == "__main__":
    unittest.main()
