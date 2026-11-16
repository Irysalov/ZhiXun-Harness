"""核验监测专用十批下发：来源隔离、分批顺序和平台提交屏障。"""

from collections import Counter
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from zhixun_harness.common import digest_file, read_json
from zhixun_harness.__main__ import main as cli_main
from zhixun_harness.core.stream import run_local_stream
from zhixun_harness.data.public_stream import _monitor_rounds, prepare_monitor_stream
from zhixun_harness.integrations.local_platform import LocalPlatform
from test_stream import _fixture, _predict, _row, _rows


class MonitorScheduleTests(unittest.TestCase):
    """三任务只指定到达轮次，不能把未来行提前放进累计快照。"""

    def test_a_keeps_source_stage_order_and_balances_large_stages(self):
        """小批合并、大批稳定均分，且每个公开新样本仅开放一次。"""
        sizes = {3: 1586, 4: 161, 5: 197, 6: 2300, 7: 3613,
                 8: 294, 9: 470, 10: 3600}
        groups = {f"batch:{batch}": [
            {"id": f"gas_b{batch:02d}_{index:06d}", "meta": {"source_batch": batch}}
            for index in range(1, count + 1)] for batch, count in sizes.items()}
        release = _monitor_rounds("A", groups, list(groups))
        self.assertEqual([sum(number == round_id for number in release.values())
                          for round_id in range(1, 11)],
                         [1586, 358, 1150, 1150, 1806, 1807, 294, 470, 1800, 1800])
        self.assertEqual(release, _monitor_rounds("A", groups, list(groups)))

    def test_b_releases_each_bearing_in_lifecycle_order(self):
        """三根轴承同步分十段，设备身份不会变成 selection/gate 用途。"""
        groups = {f"bearing:Bearing{condition}_5": [
            {"id": f"b{condition}-{index}", "meta": {"snapshot": index}}
            for index in range(1, count + 1)]
            for condition, count in ((1, 52), (2, 339), (3, 114))}
        release = _monitor_rounds("B", groups, list(groups))
        per_round = Counter(release.values())
        self.assertEqual(len(release), 505)
        self.assertTrue(all(49 <= per_round[number] <= 52 for number in range(1, 11)))
        for rows in groups.values():
            self.assertEqual([release[row["id"]] for row in rows],
                             sorted(release[row["id"]] for row in rows))
            self.assertEqual({release[row["id"]] for row in rows}, set(range(1, 11)))

    def test_c_assigns_whole_engines_and_balances_fd_subsets(self):
        """每台发动机只在一轮到达，四个 FD 都覆盖十轮。"""
        groups = {f"{subset}:unit:{unit}": [
            {"id": f"{subset}-{unit}-{cycle}",
             "meta": {"source_subset": subset, "unit": unit}}
            for cycle in range(1, 5 + unit)]
            for subset in ("FD001", "FD002", "FD003", "FD004")
            for unit in range(1, 11)}
        release = _monitor_rounds("C", groups, list(groups))
        for group, rows in groups.items():
            self.assertEqual(len({release[row["id"]] for row in rows}), 1, group)
        for subset in ("FD001", "FD002", "FD003", "FD004"):
            self.assertEqual({release[rows[0]["id"]] for group, rows in groups.items()
                              if group.startswith(subset)}, set(range(1, 11)))
        counts = Counter(release.values())
        self.assertLessEqual(max(counts.values()) - min(counts.values()), 10)


class MonitorStreamIntegrationTests(unittest.TestCase):
    """用最小 B 包运行完整模拟平台，确认新数据不拆为验证和门控。"""

    def test_ten_cumulative_rounds_use_only_baseline_validation_for_gate(self):
        """每轮先提交决定，再开放下一快照；原验证行始终不下发。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            baseline, config, _ = _fixture(root)
            package = baseline / "bearing"
            old = [json.loads(line) for name in ("train", "validation")
                   for line in (package / "public" / f"{name}.jsonl").read_text().splitlines()]
            new = []
            for condition in (1, 2, 3):
                for index in range(1, 11):
                    row = _row(f"new-{condition}-{index}", f"Bearing{condition}_5", 10)
                    row["meta"]["snapshot"] = index
                    new.append(row)
            converted = root / "converted" / "B"
            _rows(converted / "all.jsonl", old + new)
            (converted / "manifest.json").write_text(json.dumps({
                "task_id": "B", "conversion_verified": True,
                "output_sha256": digest_file(converted / "all.jsonl")}), encoding="utf-8")
            result = prepare_monitor_stream("B", baseline, config, root / "converted",
                                            root / "monitor")
            self.assertEqual(result["monitor_rows"], len(new))
            self.assertEqual([item["new_rows"] for item in result["snapshots"]], [3] * 10)
            self.assertEqual(result, read_json(root / "monitor" / "B" / "manifest.json"))
            self.assertEqual(result, prepare_monitor_stream("B", baseline, config,
                                                             root / "converted", root / "monitor"))
            for number, item in enumerate(result["snapshots"], 1):
                rows = [json.loads(line) for line in Path(item["path"]).read_text().splitlines()]
                self.assertEqual(len(rows), number * 3)
                self.assertFalse({row["id"] for row in rows} & {row["id"] for row in old})

            command = ["zhixun_harness", "platform-prepare", "--task", "B",
                       "--platform-root", str(root / "platform"), "--stream-manifest",
                       str(root / "monitor" / "B" / "manifest.json")]
            with patch("sys.argv", command), patch("sys.stdout", new_callable=io.StringIO):
                self.assertEqual(cli_main(), 0)
            invalid = {**result, "snapshots": [dict(item) for item in result["snapshots"]]}
            invalid["snapshots"][0]["sha256"] = "0" * 64
            (root / "invalid.json").write_text(json.dumps(invalid), encoding="utf-8")
            command[5] = str(root / "invalid-platform")
            command[-1] = str(root / "invalid.json")
            with (patch("sys.argv", command), patch("sys.stderr", new_callable=io.StringIO)):
                self.assertEqual(cli_main(), 1)
            self.assertFalse((root / "invalid-platform").exists())
            platform = LocalPlatform(root / "platform")
            self.assertEqual(platform.receive_round()["round_id"], "round-01")
            with patch("zhixun_harness.core.stream.predict_rows", side_effect=_predict):
                first = run_local_stream("B", root / "platform", baseline, config,
                                         root / "runs", max_rounds=1)
                self.assertEqual(first["status"], "paused")
                self.assertEqual(platform.receive_round()["round_id"], "round-02")
                remaining = run_local_stream("B", root / "platform", baseline, config, root / "runs")
            self.assertEqual(remaining["status"], "completed")
            self.assertEqual(len(remaining["rounds"]), 9)
            self.assertTrue(all(item["decision"]["kind"] == "NoTrain"
                                for item in first["rounds"] + remaining["rounds"]))
            roles = read_json(Path(first["rounds"][0]["run_dir"]) / "data_roles.json")
            self.assertEqual((roles["train_rows"], roles["selection_rows"], roles["gate_rows"]),
                             (3, 4, 2))


if __name__ == "__main__":
    unittest.main()
