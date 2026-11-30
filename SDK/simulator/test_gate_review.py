"""核对可选 Verifier 审查的动作边界和 A 的六类指标口径。"""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT / "submission"))
sys.path.insert(0, str(SDK_ROOT / "submission" / "industrial_models" /
                       "cpu-a-guide-20261110-v1"))

from baselines.train import metrics as training_metrics  # noqa: E402
from zhixun_sdk.verifier import (GateResult, b_recent_gate_enabled, group_guard, local_gate,
                                 recent_b_gate_guard, recent_b_gate_rows,
                                 review_gate)  # noqa: E402


class FakeRound:
    """只模拟 Verifier 所需的平台模型调用字段。"""

    dataset_key = "B"
    round_index = 2
    max_output_tokens = 512

    def __init__(self, reply: dict | None = None, failure: bool = False):
        self.reply = reply
        self.failure = failure
        self.messages = None  # 捕获 Verifier 实际送出的精简设备证据。

    def model(self, messages: list[dict], **kwargs):
        """返回模型 JSON，或模拟平台调用失败。"""
        self.messages = messages
        if self.failure:
            raise RuntimeError("模型网关暂时不可用")
        return type("Receipt", (), {"text": json.dumps(self.reply), "call_id": "mock-review"})()


def fake_gate(gain: float, accepted: bool = False) -> GateResult:
    """构造同一 gate 的父/候选汇总，独立于真实训练器。"""
    local = {"metric": "rmse", "parent": 100.0, "candidate": 100.0 * (1 - gain),
             "gain": gain, "accepted": accepted, "forgotten_classes": [],
             "accuracy_gain": None, "reason": "开发 gate 未通过"}
    groups = {"status": "tested", "group_macro_gain": .002,
              "worst_group_gain": -.03, "accepted": False}
    return GateResult({}, local, {"status": "record_only"}, groups, accepted)


class GateReviewTests(unittest.TestCase):
    """比较固定门槛与结构化审查的执行结果。"""

    def test_default_review_calls_model_for_a_and_c(self):
        """A/C 审阅候选；B 沿用固定门槛，避免额外模型调用。"""
        with patch.dict(os.environ, {}, clear=True):
            rnd = FakeRound()
            result = review_gate(rnd, fake_gate(.02, accepted=True), 1)
            self.assertEqual(result["status"], "fixed")
            self.assertIsNone(rnd.messages)
            rnd = FakeRound({"action": "accept", "basis": "overall", "reason": "同集指标改善"})
            rnd.dataset_key = "A"
            gate = fake_gate(.004)
            gate.local_result["accuracy_gain"] = 0
            result = review_gate(rnd, gate, 1)
            self.assertEqual(result["status"], "model")
            rnd = FakeRound({"action": "accept", "basis": "overall", "reason": "整体改善，个别设备退化可接受"})
            rnd.dataset_key = "C"
            result = review_gate(rnd, fake_gate(.02), 1)
        self.assertEqual(result["status"], "model")
        self.assertIsNotNone(rnd.messages)

    def test_c_may_accept_overall_gain_despite_one_worse_device(self):
        """C 的单台设备退化进入审阅证据，不自动否决整体有效的候选。"""
        gate = fake_gate(.06)
        gate.group_result.update({"group_macro_gain": .22, "worst_group_gain": -.4})
        rnd = FakeRound({"action": "accept", "basis": "overall", "reason": "多数设备改善，接受局部退化"})
        rnd.dataset_key = "C"
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "AC"}):
            result = review_gate(rnd, gate, 0)
        self.assertEqual(result["action"], "accept")
        self.assertEqual(result["status"], "model")

    def test_c_fallback_uses_pooled_and_device_average(self):
        """C 审阅服务异常时，整体和设备平均改善仍可晋升。"""
        gate = fake_gate(.06, accepted=True)
        gate.group_result.update({"group_macro_gain": .22, "worst_group_gain": -.4,
                                  "accepted": True})
        rnd = FakeRound(failure=True)
        rnd.dataset_key = "C"
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "AC"}):
            result = review_gate(rnd, gate, 0)
        self.assertEqual(result["action"], "accept")
        self.assertEqual(result["status"], "fallback")

    def test_model_may_accept_small_real_gain(self):
        """模型可采纳低于固定 1% 门槛、但确实改善的候选。"""
        reply = {"action": "accept", "basis": "overall", "reason": "整体和设备宏平均均小幅改善"}
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            result = review_gate(FakeRound(reply), fake_gate(.004), 1)
        self.assertEqual(result["action"], "accept")
        self.assertEqual(result["status"], "model")
        self.assertEqual(result["call_id"], "mock-review")

    def test_model_cannot_accept_worse_primary_metric(self):
        """回复声称可采纳时，程序仍核对真实主指标方向。"""
        reply = {"action": "accept", "basis": "overall", "reason": "候选更好"}
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            result = review_gate(FakeRound(reply), fake_gate(-.02), 1)
        self.assertEqual(result["action"], "retry")
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["trace"]["validation"], "rejected")

    def test_last_attempt_cannot_retry(self):
        """候选次数耗尽后，非法重试请求保留父模型。"""
        reply = {"action": "retry", "basis": "risk", "reason": "再试一次"}
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            result = review_gate(FakeRound(reply), fake_gate(-.02), 0)
        self.assertEqual(result["action"], "keep")
        self.assertEqual(result["status"], "fallback")

    def test_gateway_failure_uses_original_gate(self):
        """模型网关不可用时仍可完成候选判断。"""
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            result = review_gate(FakeRound(failure=True), fake_gate(.02, accepted=True), 0)
        self.assertEqual(result["action"], "accept")
        self.assertEqual(result["status"], "fallback")

    def test_b_recent_gate_catches_late_regression_hidden_by_first_batch(self):
        """首轮三百行改善不能掩盖第五、第八轮十五行的明显退化。"""
        rows = [{"id": f"sample-{index}", "answer": 0.0} for index in range(315)]
        first_seen = {row["id"]: (1 if index < 300 else 5 if index < 303 else 8)
                      for index, row in enumerate(rows)}
        parent = [{"outputs": {"value": 10.0}} for _ in rows]
        candidate = [{"outputs": {"value": 8.0 if index < 300 else 15.0}}
                     for index in range(len(rows))]
        overall = local_gate("B", rows, parent, candidate, [], {"training_seconds": 1}, 600)
        recent = recent_b_gate_rows(rows, first_seen)
        recent_result = recent_b_gate_guard(recent, parent[-15:], candidate[-15:])
        self.assertTrue(overall["accepted"])
        self.assertEqual(len(recent), 15)
        self.assertFalse(recent_result["accepted"])

    def test_b_tiny_arrival_waits_for_recent_gate(self):
        """新增约十行仅分出少量 gate 时，不能只靠首轮大 gate 晋升。"""
        rows = [{"id": f"sample-{index}", "answer": 0.0} for index in range(208)]
        first_seen = {row["id"]: 1 if index < 200 else 5 for index, row in enumerate(rows)}
        recent = recent_b_gate_rows(rows, first_seen)
        outputs = [{"outputs": {"value": 10.0}} for _ in recent]
        result = recent_b_gate_guard(recent, outputs, outputs)
        self.assertEqual(result["status"], "insufficient")
        self.assertFalse(result["accepted"])

    def test_b_recent_gate_policy_has_explicit_off_comparison(self):
        """关闭组只取消 B 的近期门控，不改变候选的累计 gate 计算。"""
        with patch.dict(os.environ, {}, clear=True):
            self.assertFalse(b_recent_gate_enabled())
        with patch.dict(os.environ, {"ZHIXUN_B_RECENT_GATE_POLICY": "off"}):
            self.assertFalse(b_recent_gate_enabled())
        with patch.dict(os.environ, {"ZHIXUN_B_RECENT_GATE_POLICY": "balanced"}):
            self.assertTrue(b_recent_gate_enabled())

    def test_model_review_cannot_override_b_recent_gate_failure(self):
        """显式启用大模型审阅时，accept 仍受 B 近期 gate 约束。"""
        base = fake_gate(.02, accepted=False)
        gate = GateResult(base.submitted_candidate, base.local_result,
                          base.platform_result, base.group_result, False,
                          {"accepted": False, "status": "tested", "rows": 15,
                           "gain": -.2, "reason": "B 近期 gate 明显退化"})
        reply = {"action": "accept", "basis": "overall", "reason": "累计 gate 改善"}
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            result = review_gate(FakeRound(reply), gate, 1)
        self.assertEqual(result["status"], "fallback")
        self.assertEqual(result["action"], "retry")

    def test_missing_classes_count_in_macro_f1(self):
        """A 的训练报告按全部六种气体计算 Macro-F1。"""
        model = type("Model", (), {
            "meta": {"task": "classification", "classes": list(range(6))},
            "predict": lambda self, x: np.tile([1, 0, 0, 0, 0, 0], (len(x), 1)),
        })()
        score = training_metrics(model, {"x": np.zeros((3, 1)),
                                         "y": np.zeros(3, dtype=int)})
        self.assertAlmostEqual(score["macro_f1"], 1 / 6)
        self.assertEqual(score["accuracy"], 1)

    def test_c_group_guard_checks_each_engine(self):
        """同一 FD 内的两台发动机分别比较，等权无收益时不回退晋升。"""
        rows = [{"id": f"fd001_train_u{unit}_c{cycle}", "answer": 0.0}
                for unit in (1, 2) for cycle in range(1, 21)]
        parent = [{"outputs": {"value": 100.0}} for _ in rows]
        candidate = [{"outputs": {"value": 80.0 if index < 20 else 120.0}}
                     for index in range(len(rows))]
        result = group_guard("C", rows, parent, candidate)
        self.assertEqual(result["status"], "tested")
        self.assertEqual(len(result["groups"]), 2)
        self.assertFalse(result["accepted"])

    def test_c_group_guard_reports_worst_engine_without_veto(self):
        """C 的设备等权收益为正时，最差发动机只提供审阅风险。"""
        rows = [{"id": f"fd001_train_u{unit}_c{cycle}", "answer": 0.0}
                for unit in (1, 2) for cycle in range(1, 21)]
        parent = [{"outputs": {"value": 100.0}} for _ in rows]
        candidate = [{"outputs": {"value": 50.0 if index < 20 else 140.0}}
                     for index in range(len(rows))]
        result = group_guard("C", rows, parent, candidate)
        self.assertTrue(result["accepted"])
        self.assertAlmostEqual(result["group_macro_gain"], .05)
        self.assertAlmostEqual(result["worst_group_gain"], -.4)
        self.assertEqual(len(result["groups"]), 2)

    def test_model_review_only_sends_worst_three_groups(self):
        """完整组明细保存在记录里，模型提示只传最差三组。"""
        gate = fake_gate(.02, accepted=True)
        gate.group_result["groups"] = {
            f"engine-{index}": {"rows": 25, "parent": 100.0,
                                 "candidate": 100.0 + index, "gain": -.01 * index}
            for index in range(8)}
        rnd = FakeRound({"action": "keep", "basis": "risk", "reason": "设备退化"})
        with patch.dict(os.environ, {"ZHIXUN_GATE_REVIEW": "model"}):
            review_gate(rnd, gate, 1)
        sent = json.loads(rnd.messages[1]["content"])["device_groups"]
        self.assertEqual(sent["group_count"], 8)
        self.assertEqual([item["name"] for item in sent["worst_groups"]],
                         ["engine-7", "engine-6", "engine-5"])
        self.assertEqual(len(gate.group_result["groups"]), 8)


if __name__ == "__main__":
    unittest.main()
