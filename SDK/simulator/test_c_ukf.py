"""检查 C UKF 只用训练角色拟合，以及 SDK 逐行预测与批量评估一致。"""

from __future__ import annotations

from collections import defaultdict
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.host import SimulatedPlatform, baseline_fixture_root  # noqa: E402
from simulator.experiments import c_platform_sparse_batches, load_public, _group  # noqa: E402
from zhixun_sdk.c_ukf import fit_extension  # noqa: E402
from zhixun_sdk.c_ukf_mixture import predict_mixture  # noqa: E402
from zhixun_sdk.c_ukf import CUKFPredictor  # noqa: E402
from zhixun_sdk.data_roles import assign_structured_roles  # noqa: E402
from zhixun_sdk.industrial import (load_model, predict_one, predict_rows,
                                   reset_online_prediction_state)  # noqa: E402


class CUKFTests(unittest.TestCase):
    """用公开 A 数据的完整发动机测试扩展交付和匿名预测入口。"""

    def test_training_roles_and_sdk_prediction_match(self):
        """封存集不参与拟合，同一候选在两种预测入口逐点一致。"""
        _, _, available, sealed = load_public("C", score_fold=0)
        arrivals = c_platform_sparse_batches(available)
        roles = assign_structured_roles("C", arrivals[0])
        grouped = defaultdict(list)  # 已获准训练的完整发动机。
        for row in arrivals[0]:
            if roles[row["id"]] == "train":
                grouped[_group("C", row)].append(row)
        selected = [row for engine in sorted(grouped)[:8] for row in grouped[engine]]
        checkpoint = baseline_fixture_root("C") / "checkpoint.npz"
        model = load_model("C", str(checkpoint))
        with tempfile.TemporaryDirectory() as folder:
            directory = Path(folder)
            shutil.copyfile(checkpoint, directory / "checkpoint.npz")
            report = fit_extension(selected, model, directory / "extension.npz")
            self.assertGreaterEqual(report["training_engines"], 4)
            small_pool = [row for engine in sorted(grouped)[:4] for row in grouped[engine]]
            small_report = fit_extension(small_pool, model, directory / "small-extension.npz")
            self.assertEqual(small_report["training_engines"], 4)
            self.assertTrue({row["id"] for row in selected}.isdisjoint(
                {row["id"] for row in sealed}))
            examples = [row for engine in sorted(grouped)[8:9] for row in grouped[engine]][:40]
            self.assertTrue(examples)
            # 队友批量公式与正式单行入口必须逐点一致；测试中禁用匿名换机以只比较滤波公式。
            with np.load(directory / "extension.npz", allow_pickle=False) as saved:
                parameters = {key: saved[key].copy() for key in saved.files if key != "metadata"}
                chosen = json.loads(str(saved["metadata"]))["chosen_config"]
            vectors = np.array([row["inputs"]["sensors"] + row["inputs"]["settings"]
                                for row in examples], dtype=float)
            settings = (vectors[:, 21:] - parameters["setting_mean"]) / parameters["setting_scale"]
            conditions = np.argmin(((settings[:, None] - parameters["centers"]) ** 2).sum(2), axis=1)
            profile = {key: parameters[key] for key in ("grid", "curve", "op_bias", "rho",
                                                     "colored", "white", "op_variance_factors",
                                                     "prior_mean", "prior_covariance")}
            forward = {key: parameters[key] for key in ("knots", "values", "offsets")}
            forward["flat_tail"] = chosen["family"] == "monotone"
            for mixture in ({"components": 1, "evidence_power": 1.},
                            {"components": 3, "evidence_power": 1.},
                            {"components": 5, "evidence_power": .2}):
                reference = predict_mixture(model.predict(vectors), conditions, profile,
                                            forward, chosen, parameters["lifetimes"], [mixture])[0]
                stream = CUKFPredictor(directory / "extension.npz", model)
                stream.mixture_config = mixture
                stream._reset()
                stream.parameters["feature_limit"] = np.array(float("inf"))
                stream.parameters["observation_limit"] = np.array(float("inf"))
                np.testing.assert_allclose([stream.predict(vector) for vector in vectors], reference,
                                           rtol=0, atol=1e-8)
            expected = predict_rows("C", directory / "checkpoint.npz", examples)
            reset_online_prediction_state()
            with patch.dict(os.environ, {"CONTEST_ARTIFACT_PATH": str(directory / "checkpoint.npz")}):
                actual = [predict_one(SimpleNamespace(dataset_key="C", artifact_id="test",
                                                      inputs=row["inputs"]), directory)
                          for row in examples]
            np.testing.assert_allclose([item["outputs"]["value"] for item in expected],
                                       [item["value"] for item in actual], rtol=0, atol=1e-10)
            self.assertTrue(np.isfinite([item["value"] for item in actual]).all())
            # 封存数据只在拟合结束后用于本地诊断，绝不传回训练函数。
            sealed_outputs = predict_rows("C", directory / "checkpoint.npz", sealed)
            truth = np.asarray([row["answer"] for row in sealed], dtype=float)
            ukf = np.asarray([item["outputs"]["value"] for item in sealed_outputs])
            baseline = np.asarray(model.predict(np.array([
                row["inputs"]["sensors"] + row["inputs"]["settings"] for row in sealed])))
            print("C UKF 独立封存 RMSE:", float(np.sqrt(np.mean((truth - ukf) ** 2))),
                  "父 MLP:", float(np.sqrt(np.mean((truth - baseline) ** 2))))

    def test_sdk_candidate_upload_includes_extension(self):
        """用 SDK 1.0.5 帧跑两轮，核对扩展上传及下一轮父产物继承。"""
        _, _, available, _ = load_public("C", score_fold=0)
        first_batch = c_platform_sparse_batches(available)[0]
        with tempfile.TemporaryDirectory() as folder:
            platform = SimulatedPlatform("C", [first_batch, []], [], Path(folder) / "platform",
                                         model_action="Train")
            original_reply = platform._model

            def choose_ukf(frame: dict, start: dict) -> dict:
                """只替换本地模拟模型的训练方案，不改变 SDK 消息格式。"""
                reply = original_reply(frame, start)
                message = reply["response"]["choices"][0]["message"]
                try:
                    plan = json.loads(message["content"])
                except json.JSONDecodeError:
                    return reply  # 经验总结等自然语言回复不属于训练方案。
                if plan.get("action") == "Train" and "epochs" in plan:
                    plan["model_type"] = "c-ukf"
                    message["content"] = json.dumps(plan, ensure_ascii=False)
                return reply

            platform._model = choose_ukf
            result = platform.run_round(1)
            candidate = next(path for identifier, (_, path) in platform.artifacts.items()
                             if identifier != "baseline")
            self.assertIn("selected_artifact_id", result)
            self.assertTrue((candidate / "checkpoint.npz").is_file())
            self.assertTrue((candidate / "extension.npz").is_file())
            next_result = platform.run_round(2)  # 空轮仍要核对父扩展的 SHA 并完成决策。
            self.assertEqual(next_result["selected_artifact_id"], result["selected_artifact_id"])


if __name__ == "__main__":
    unittest.main()
