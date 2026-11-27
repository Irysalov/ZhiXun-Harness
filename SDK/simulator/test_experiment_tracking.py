"""验证 SwanLab 在线选择、密钥隔离及云端回执。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))

from zhixun_sdk import experiment_tracking as tracking


class ExperimentTrackingTests(unittest.TestCase):
    """使用假 SwanLab 客户端验证模式选择，不向云端写入实验。"""

    def test_audit_redacts_both_runtime_keys(self):
        """审计 JSON 中即使出现密钥字符串，也只保存遮蔽后的内容。"""
        with mock.patch.dict(os.environ, {"PYTRIO_API_KEY": "model-secret",
                                              "SWANLAB_API_KEY": "swan-secret"}):
            cleaned = tracking._redact({"reason": ["model-secret", "swan-secret"]})
        self.assertEqual(cleaned, {"reason": ["[已隐藏密钥]", "[已隐藏密钥]"]})

    def test_mode_requires_runtime_key_for_online(self):
        """自动模式只在运行时收到密钥后启用在线写入。"""
        self.assertEqual(tracking.tracking_mode({}), "offline")
        self.assertEqual(tracking.tracking_mode({"SWANLAB_API_KEY": "test-key"}), "online")
        self.assertEqual(tracking.tracking_mode({"SWANLAB_API_KEY": "test-key",
                                                 "ZHIXUN_SWANLAB_MODE": "offline"}), "offline")
        with self.assertRaises(ValueError):
            tracking.tracking_mode({"ZHIXUN_SWANLAB_MODE": "online"})

    def test_record_round_only_forwards_swanlab_key_when_online(self):
        """模型密钥永不进入记录子进程，离线模式也不传 SwanLab 密钥。"""
        for requested_mode, expected_mode in (("auto", "online"), ("offline", "offline")):
            with self.subTest(requested_mode=requested_mode), tempfile.TemporaryDirectory() as folder:
                work_dir = Path(folder)
                child_environment = {}  # 捕获记录子进程实际收到的环境变量。

                def fake_subprocess(argv, **kwargs):
                    """模拟记录完成，并保存待核验的子进程环境。"""
                    child_environment.update(kwargs["env"])
                    Path(argv[-1]).write_text(json.dumps({"status": "recorded",
                                                          "mode": expected_mode}) + "\n",
                                               encoding="utf-8")
                    return SimpleNamespace(returncode=0)

                environment = {"SWANLAB_API_KEY": "test-swan-key",
                               "PYTRIO_API_KEY": "test-model-key",
                               "ZHIXUN_SWANLAB_MODE": requested_mode}
                with mock.patch.dict(os.environ, environment), mock.patch.object(
                        tracking, "build_round_record", return_value={}), mock.patch.object(
                        tracking.subprocess, "run", side_effect=fake_subprocess):
                    receipt = tracking.record_round(SimpleNamespace(round_index=1), work_dir,
                                                    None, None)
                self.assertEqual(receipt["mode"], expected_mode)
                self.assertNotIn("PYTRIO_API_KEY", child_environment)
                self.assertEqual(child_environment.get("SWANLAB_API_KEY"),
                                 "test-swan-key" if expected_mode == "online" else None)
                self.assertEqual(child_environment["SWANLAB_ROOT"],
                                 str(work_dir / ".swanlab"))

    def test_online_record_returns_experiment_url(self):
        """每轮曲线、门控结果上传后，回执保存云端实验链接。"""
        calls = []  # 假客户端收到的初始化、图表和结束调用。

        def fake_init(**kwargs):
            """记录在线实验配置并返回模拟云端实验对象。"""
            calls.append(("init", kwargs))
            return SimpleNamespace(mode="online", url="https://swanlab.cn/@team/project/runs/abc")

        fake_swanlab = SimpleNamespace(init=fake_init,
                                      log=lambda metrics, step: calls.append(("log", step, metrics)),
                                      finish=lambda: calls.append(("finish",)))
        with tempfile.TemporaryDirectory() as folder:
            record_path = Path(folder) / "round_experiment.json"
            result_path = Path(folder) / "swanlab_result.json"
            record_path.write_text(json.dumps({
                "task": "C", "round": 1, "run_id": "test-run", "stage_id": "test-stage",
                "model_name": "Qwen/Qwen3.5-4B", "parent_checkpoint_sha256": "sha256:parent",
                "selected_checkpoint_sha256": "sha256:selected", "strategy_version": "test",
                "plan": {"action": "Train"}, "decision": {"result": "Promote"},
                "monitoring": {"new_rows": 30}, "gate": {"trials": []},
                "plan_attempts": [], "model_call_ids": ["test-call"],
                "training": {"report": {"training_seconds": 1.5, "validation_before":
                                        {"rmse": 5.0}, "validation_after": {"rmse": 4.0}}},
                "training_trials": [{"trial": "trial-1", "epochs": [{"loss": 2.0,
                                      "validation": {"rmse": 4.0}}]}],
            }), encoding="utf-8")
            with mock.patch.dict(os.environ, {"SWANLAB_API_KEY": "test-key",
                                              "ZHIXUN_SWANLAB_MODE": "online"}), mock.patch.dict(
                    sys.modules, {"swanlab": fake_swanlab}):
                tracking.write_swanlab(record_path, result_path)
            result = json.loads(result_path.read_text(encoding="utf-8"))
        self.assertEqual(calls[0][1]["mode"], "online")
        self.assertTrue(calls[0][1]["public"])
        self.assertEqual(calls[0][1]["on_online_error"], "offline")
        self.assertEqual(len([call for call in calls if call[0] == "log"]), 2)
        self.assertEqual(result["experiment_url"], "https://swanlab.cn/@team/project/runs/abc")


if __name__ == "__main__":
    unittest.main()
