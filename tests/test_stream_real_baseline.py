"""显式启用时，用真实轴承原包验证累计流的训练、门控和结算调用。"""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from zhixun_harness.common import digest_file, read_json
from zhixun_harness.core.stream import run_local_stream
from zhixun_harness.integrations.local_platform import LocalPlatform


@unittest.skipUnless(os.environ.get("ZHIXUN_REAL_BASELINE_ROOT"), "requires read-only real baseline root")
class RealBaselineStreamTests(unittest.TestCase):
    """只验证真实 CLI 可执行；合成标签不用于评分或阈值标定。"""

    def test_independent_prediction_entrance_for_all_tasks(self):
        """三任务均可从标准输入预测，且预测请求不携带标签或来源。"""
        baseline_root = Path(os.environ["ZHIXUN_REAL_BASELINE_ROOT"])
        config_root = Path(__file__).resolve().parents[1] / "configs"
        packages = {"A": "cpu-a-guide-20261110-v1", "B": "cpu-b-rul-20261110-v1",
                    "C": "cpu-c-guide-20261110-v1"}
        for task_id, package_name in packages.items():
            with self.subTest(task=task_id):
                package = baseline_root / package_name
                with (package / "public" / "train.jsonl").open(encoding="utf-8") as stream:
                    sample = json.loads(stream.readline())
                task = "classification" if task_id == "A" else "regression"
                request = json.dumps({"task": task, "inputs": sample["inputs"]}) + "\n"
                command = [sys.executable, "-B", "-m", "zhixun_harness",
                           "--baseline-root", str(baseline_root), "--config-root", str(config_root),
                           "predict", "--task", task_id, "--checkpoint", str(package / "checkpoint.npz")]
                result = subprocess.run(command, input=request, text=True, capture_output=True,
                                        encoding="utf-8", timeout=60, check=False)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("outputs", json.loads(result.stdout.strip()))

    def test_b_training_reaches_gate_and_commits_a_decision(self):
        """用新的临时 ID/组触发训练，检查候选产物与最终提交。"""
        baseline_root = Path(os.environ["ZHIXUN_REAL_BASELINE_ROOT"])
        package = baseline_root / "cpu-b-rul-20261110-v1"
        config_root = Path(__file__).resolve().parents[1] / "configs"
        original = [json.loads(line) for line in
                    (package / "public" / "train.jsonl").read_text(encoding="utf-8").splitlines()[:4]]
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            snapshot = root / "synthetic-cumulative.jsonl"
            synthetic = []
            for index, row in enumerate(original):
                synthetic.append({"id": f"integration-fixture-{index}", "inputs": row["inputs"],
                                  "answer": 10000.0,
                                  "meta": {"bearing": f"integration-fixture-{index // 2}"}})
            snapshot.write_text("".join(json.dumps(row) + "\n" for row in synthetic), encoding="utf-8")
            LocalPlatform.create(root / "platform", "B", [snapshot])
            result = run_local_stream("B", root / "platform", baseline_root, config_root, root / "runs")
            item = result["rounds"][0]
            run_dir = Path(item["run_dir"])
            self.assertEqual(item["decision"]["kind"], "GateDecision")
            self.assertTrue((run_dir / "candidate" / "checkpoint.npz").is_file())
            self.assertTrue((run_dir / "platform_receipt.json").is_file())
            state = read_json(root / "runs" / "state" / "B.json")
            expected = (digest_file(run_dir / "candidate" / "checkpoint.npz")
                        if item["decision"]["accepted"] else digest_file(package / "checkpoint.npz"))
            self.assertEqual(state["champion"]["checkpoint_sha256"], expected)
            self.assertIsNone(LocalPlatform(root / "platform").receive_round())
