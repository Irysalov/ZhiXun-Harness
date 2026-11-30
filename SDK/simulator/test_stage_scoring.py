"""核对阶段评分公式、validation 隔离分组和稀疏下发边界。"""

from __future__ import annotations

from pathlib import Path
import sys
import unittest

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.experiments import _group, sparse_arrival_batches  # noqa: E402
from simulator.stage_scoring import (freeze_validation_stages, score_objective,
                                     score_task, stage_gain)  # noqa: E402


class StageScoringTests(unittest.TestCase):
    """只用可手算的数字，避免把正式平台的未知参考值写进断言。"""

    def test_raw_negative_gain_is_averaged_before_clipping(self):
        """正负阶段增益先相互抵消；最差阶段独立取最低值。"""
        stages = [{"stage": index + 1, "gain": gain, "selected_metric": .6,
                   "drift_event": False}
                  for index, gain in enumerate((1.0, -1.0, 1.0, 1.0))]
        result = score_task("A", stages, [.6] * 4)
        self.assertEqual(result["stream_points"], 7.5)
        self.assertEqual(result["worst_points"], 0.0)
        self.assertEqual(result["stability_points"], 5.0)
        self.assertEqual(stage_gain("B", 100, 90, 80), .5)

    def test_recovery_counts_stages_and_uses_pre_drift_metric(self):
        """第 2 阶段漂移，第 3 阶段才恢复，得 5/2 分。"""
        stages = [{"stage": index + 1, "gain": 0.0, "selected_metric": value,
                   "drift_event": index == 1}
                  for index, value in enumerate((100, 120, 105, 100))]
        result = score_task("B", stages, [100, 120, 105, 100])
        self.assertEqual(result["recovery_points"], 2.5)
        self.assertEqual(result["recovery_events"][0]["stages_to_recover"], 2)

    def test_three_task_aggregation_and_resource_rank(self):
        """三包等权；同行效率按原始值排序，零收益不领取资源分。"""
        tasks = [{"task": task, "raw_mean_gain": gain,
                  "stream_points": 15 * max(0, gain), "worst_points": 0,
                  "recovery_points": 5, "stability_points": 5}
                 for task, gain in zip("ABC", (.6, .3, -.1))]
        result = score_objective(tasks, cpu_core_seconds=3600,
                                 settled_tokens=1_000_000,
                                 released_labels=1000,
                                 competitor_efficiencies=[.02, .01])
        self.assertAlmostEqual(result["stage_components"]["stream_points"], 4.5)
        self.assertAlmostEqual(result["resource_benefit"], .8 / 3)
        self.assertAlmostEqual(result["resource_cost"], 3)
        self.assertEqual(result["resource_points"], 5)
        self.assertIsNone(score_objective(tasks)["objective_total_35"])

    def test_validation_stages_are_disjoint_and_keep_c_engines_whole(self):
        """C 的同台发动机不会跨阶段，四个阶段恰好覆盖全部 validation。"""
        rows = [{"id": f"fd001_train_u{engine:04d}_c{cycle:05d}", "answer": 20}
                for engine in range(1, 9) for cycle in range(1, 4)]
        stages = freeze_validation_stages("C", rows, _group)
        owners = {_group("C", row): stage["stage"]
                  for stage in stages for row in stage["rows"]}
        self.assertEqual(len(owners), 8)
        self.assertEqual(sum(stage["row_count"] for stage in stages), len(rows))

    def test_sparse_schedule_preserves_c_whole_engines_and_empty_rounds(self):
        """空轮确实为空，小批按整机下发，累计集合与原十批完全相同。"""
        base = [[{"id": f"fd001_train_u{round_index * 2 + engine:04d}_c{cycle:05d}"}
                 for engine in range(2) for cycle in range(3)]
                for round_index in range(10)]
        sparse = sparse_arrival_batches("C", base)
        self.assertEqual([len(sparse[index - 1]) for index in (2, 3, 6)], [0, 0, 0])
        self.assertEqual([len(sparse[index - 1]) for index in (4, 7)], [3, 3])
        self.assertEqual({row["id"] for batch in sparse for row in batch},
                         {row["id"] for batch in base for row in batch})


if __name__ == "__main__":
    unittest.main()
