"""复核 B 任务时间模型在整根封存轴承上的预测与窗口使用情况。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import re
import sys

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.experiments import load_public  # noqa: E402
from zhixun_sdk.industrial import bearing_history_module, original_modules, predict_rows  # noqa: E402


def _checkpoint(run_dir: Path, artifact_id: str) -> Path:
    """根据十轮摘要中的最终产物 ID 找到模拟平台保存的真实检查点。"""
    platform = run_dir / "platform"
    if artifact_id == "baseline":
        return platform / "artifacts" / "baseline" / "checkpoint.npz"
    match = re.fullmatch(r"candidate-(\d+)-\d+", artifact_id)
    if match is None:
        raise ValueError(f"无法识别的产物 ID：{artifact_id}")
    return platform / f"round-{int(match.group(1)):02d}" / artifact_id / "checkpoint.npz"


def _metrics(predicted: np.ndarray, expected: np.ndarray) -> dict:
    """以封存标签计算 RMSE 和 MAE；标签只参与本地事后评分。"""
    error = predicted - expected
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error)))}


def analyze(run_dir: Path) -> dict:
    """比较官方逐行顺序、无时间分支和已知轴承编号的事后参考结果。"""
    summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((run_dir / "protocol.json").read_text(encoding="utf-8"))
    if summary["task"] != "B" or summary["score_split"] != "task-grouped":
        raise ValueError("分析仅适用于 B 的整根轴承封存实验")
    _, _, _, heldout_rows = load_public("B", summary["score_fold"],
                                       protocol["score_seed"], "task-grouped")
    if len(heldout_rows) != summary["outer_rows"]:
        raise ValueError("封存样本数与原实验不一致")
    artifact_id = summary["records"][-1]["selected_artifact_id"]
    checkpoint = _checkpoint(run_dir, artifact_id)
    model_module, data_module = original_modules("B")
    model = model_module.Model.load(checkpoint)
    inputs = np.asarray([data_module.flatten(row["inputs"])[1]
                         for row in heldout_rows], dtype=np.float64)
    expected = np.asarray([row["answer"] for row in heldout_rows], dtype=np.float64)
    official = np.asarray([item["outputs"]["value"]
                           for item in predict_rows("B", checkpoint, heldout_rows)])
    result = {"artifact_id": artifact_id, "rows": len(heldout_rows),
              "online_order": _metrics(official, expected),
              "platform_rmse": summary["scores"][0]["after"]["rmse"],
              "temporal_window_length": model.meta.get("temporal_window_length"),
              "timing_seconds": summary.get("timing_seconds")}
    if not math.isclose(result["online_order"]["rmse"], result["platform_rmse"],
                        rel_tol=1e-9, abs_tol=1e-9):
        raise ValueError("分析结果与模拟平台逐行评分不一致")
    support = model.meta.get("history_support")  # 检查点中由训练池生成的历史状态。
    if support and support.get("mode") in ("long-history", "trajectory-similarity"):
        predictor_class = bearing_history_module().HistoryPredictor
        with_history = predictor_class(model, data_module.OnlineWindows)
        history_predictions = np.asarray([with_history.predict(row) for row in inputs])
        np.testing.assert_allclose(history_predictions, official, rtol=0, atol=1e-9)
        model.meta.pop("history_support")  # 只在内存中关闭修正，检查点文件保持原样。
        try:
            without_history = predictor_class(model, data_module.OnlineWindows)
            base_predictions = np.asarray([without_history.predict(row) for row in inputs])
        finally:
            model.meta["history_support"] = support
        result["history_diagnostics"] = {
            "mode": support["mode"], "eligible_rows": with_history.eligible,
            "adjusted_rows": with_history.adjusted,
            "without_history": _metrics(base_predictions, expected),
            "mean_absolute_adjustment": float(np.mean(np.abs(official - base_predictions))),
            "max_absolute_adjustment": float(np.max(np.abs(official - base_predictions))),
            "alpha": support.get("alpha"),
            "reference_segments": len(support.get("segments", [])),
            "reference_bearings": len({item["bearing"] for item in support.get("segments", [])})}
        identities = [re.fullmatch(r"xjtu_(Bearing\d+_\d+)_s(\d+)", row["id"])
                      for row in heldout_rows]
        if (all(identities) and len({match.group(1) for match in identities}) == 1 and
                all(int(right.group(2)) == int(left.group(2)) + 1
                    for left, right in zip(identities, identities[1:]))):
            class KnownContinuous(data_module.OnlineWindows):
                """只供事后分析：本地已知同轴承连续时，不用特征阈值切断。"""

                def __init__(self, length, scale, threshold):
                    super().__init__(length, scale, float("inf"))

            continuous = predictor_class(model, KnownContinuous)
            continuous_predictions = np.asarray([continuous.predict(row) for row in inputs])
            model.meta.pop("history_support")
            try:
                continuous_base = predictor_class(model, KnownContinuous)
                base_continuous = np.asarray([continuous_base.predict(row) for row in inputs])
            finally:
                model.meta["history_support"] = support
            result["history_diagnostics"]["known_continuous_reference"] = {
                "with_history": _metrics(continuous_predictions, expected),
                "without_history": _metrics(base_continuous, expected),
                "adjusted_rows": continuous.adjusted}
    if model.meta.get("temporal_window_length"):
        length = model.meta["temporal_window_length"]
        stream = data_module.OnlineWindows(length, model.scale,
                                           model.meta["continuity_threshold"])
        history_depths = []  # 每行正式预测真正积累的连续快照数，含当前行。
        for row in inputs:
            stream.push(row)
            history_depths.append(len(stream.history))
        # 无时间分支和已知编号只作诊断，不参与 Harness 的上线决定。
        point_only = model.predict(inputs)
        known_windows = data_module.bearing_windows(
            [row["id"] for row in heldout_rows], inputs, length)
        known_bearing = model.predict(inputs, known_windows)
        order = list(range(len(heldout_rows)))
        random.Random(42).shuffle(order)
        shuffled = predict_rows("B", checkpoint, [heldout_rows[index] for index in order])
        shuffled_predictions = np.empty(len(order), dtype=np.float64)
        for position, index in enumerate(order):
            shuffled_predictions[index] = shuffled[position]["outputs"]["value"]
        result["temporal_diagnostics"] = {
            "threshold": model.meta["continuity_threshold"],
            "continued_rows": stream.continued, "reset_rows": stream.reset,
            "max_history_depth": max(history_depths),
            "full_window_rows": sum(depth == length for depth in history_depths),
            "at_least_five_rows": sum(depth >= 5 for depth in history_depths),
            "at_least_ten_rows": sum(depth >= 10 for depth in history_depths),
            "temporal_weight_norm": float(np.linalg.norm(model.params["temporal_w"])),
            "point_only": _metrics(point_only, expected),
            "known_bearing_reference": _metrics(known_bearing, expected),
            "shuffled_order": _metrics(shuffled_predictions, expected)}
        if model.meta.get("degradation_features"):
            # 固定同一检查点与逐行顺序，只将一个时间分支的权重暂时归零。
            online_windows = data_module.OnlineWindows(length, model.scale,
                                                        model.meta["continuity_threshold"])
            causal_windows = np.asarray([online_windows.push(row) for row in inputs])
            degradation_weights = model.params["degradation_w"].copy()
            temporal_weights = model.params["temporal_w"].copy()
            model.params["degradation_w"].fill(0)
            without_degradation = model.predict(inputs, causal_windows)
            model.params["degradation_w"][:] = degradation_weights
            model.params["temporal_w"].fill(0)
            without_linear_temporal = model.predict(inputs, causal_windows)
            model.params["temporal_w"][:] = temporal_weights
            result["temporal_diagnostics"].update(
                degradation_weight_norm=float(np.linalg.norm(degradation_weights)),
                without_degradation_features=_metrics(without_degradation, expected),
                without_linear_temporal=_metrics(without_linear_temporal, expected))
    return result


def main() -> None:
    """读取已结束的实验，输出可复核 JSON，不修改模型和原始运行文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="包含 summary.json 和 platform 的实验叶目录")
    args = parser.parse_args()
    print(json.dumps(analyze(args.run_dir), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
