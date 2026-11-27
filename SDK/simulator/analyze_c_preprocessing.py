"""核验 C 任务因果平滑、训练池传感器筛选及组合的四组对照。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))

from simulator.analyze_c_single_channels import (engine_id, first_candidate_rmse,
                                                  verify_isolation)
from simulator.experiments import load_public


MODES = ("none", "smooth", "select", "smooth-select")
SCORE_GROUP = "engine-fold-06"
ARCHITECTURE = "3x16-mean-12"


def run_directory(root: Path, mode: str) -> Path:
    """定位一个预处理模式对应的十轮摘要和候选产物。"""
    return (root / mode / "benchmark" / "task-grouped" / "C" /
            f"holdout-{SCORE_GROUP}" / "uniform" / "structure-aware")


def first_report(directory: Path, summary: dict) -> tuple[dict, dict]:
    """读取首个真正完成训练的候选及其 gate 回执。"""
    for round_number, event in enumerate(summary["events"], start=1):
        for trial in event.get("trial_results", []):
            candidate_id = trial.get("candidate_artifact_id")
            if candidate_id:
                candidate = directory / "platform" / f"round-{round_number:02d}" / candidate_id
                report = json.loads((candidate / "training.json").read_text(encoding="utf-8"))
                return report, trial
    raise ValueError(f"本组没有可核验的 CNN 候选：{directory}")


def analyze(root: Path) -> list[dict]:
    """验证四组对照条件、训练池来源和封存隔离后输出结果。"""
    _, _, _, hidden_rows = load_public("C", 6, 20261123, "task-grouped")
    hidden_engines = {engine_id(row["id"]) for row in hidden_rows}
    protocols = []  # 各组的父检查点、十批下发和封存摘要。
    pool_hashes = []  # 四组首候选实际训练池的 SHA。
    first_plans = []  # 固定回放的首轮训练参数。
    results = []  # 汇总的首候选及十轮最终封存评分。
    for mode in MODES:
        directory = run_directory(root, mode)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        if (len(summary["records"]) != 10 or protocol["model_action"] != "Replay" or
                protocol["score_group"] != SCORE_GROUP or
                protocol["single_architecture"] != ARCHITECTURE or
                protocol["cnn_mode"] != "single" or
                protocol["cnn_initialization"] != "fresh" or
                protocol["c_input_preprocessing"] != mode):
            raise ValueError(f"本组数据或结构参数与实验设计不符：{directory}")
        first_rmse, pool_sha, first_plan = first_candidate_rmse(
            directory, summary, hidden_rows, ARCHITECTURE)
        report, trial = first_report(directory, summary)
        preprocessing = report["preprocessing"]  # 训练器写入的平滑窗口与九传感器来源。
        if (report["configuration"]["input_preprocessing"] != mode or
                (mode == "none") != (preprocessing is None)):
            raise ValueError(f"候选预处理回执不符：{directory}")
        if report["temporal_window"]["continuity_threshold"] <= 0:
            raise ValueError(f"候选在线历史被关闭，训练与逐行预测不一致：{directory}")
        if "select" in mode and preprocessing["selection_train_sha256"] != report["train_sha256"]:
            raise ValueError(f"传感器筛选并非来自首候选训练池：{directory}")
        selected = ([] if preprocessing is None else
                    [index + 1 for index in preprocessing["selected_feature_indices"] if index < 21])
        scores = ({} if preprocessing is None else
                  preprocessing["selection_diagnostics"].get("sensor_scores", {}))
        trials = [item for event in summary["events"]
                  for item in event.get("trial_results", []) if item.get("candidate_artifact_id")]
        protocols.append(protocol)
        pool_hashes.append(pool_sha)
        first_plans.append(first_plan)
        results.append({
            "mode": mode,
            "hidden_rows": len(hidden_rows),
            "hidden_engines": len(hidden_engines),
            "first_candidate_rmse": round(first_rmse, 2),
            "first_gate_rmse": {"parent": round(trial["evaluation"]["parent"], 2),
                                "candidate": round(trial["evaluation"]["candidate"], 2)},
            "initial_rmse": round(summary["scores"][0]["before"]["rmse"], 2),
            "final_rmse": round(summary["scores"][0]["after"]["rmse"], 2),
            "candidates": len(trials),
            "accepted_rounds": [event["round"] for event in summary["events"]
                                if any(item.get("accepted") for item in event.get("trial_results", []))],
            "selected_sensors_one_based": selected if "select" in mode else None,
            "sensors_with_correlation_at_least_0_5": (
                sum(float(value) >= .5 for value in scores.values())
                if "select" in mode else None),
            "selection_source_sha256": (preprocessing["selection_train_sha256"]
                                        if "select" in mode else None),
            "checked_files": verify_isolation(directory, hidden_engines),
            "timing_seconds": summary["timing_seconds"],
        })
    for field in ("initial_checkpoint_sha256", "arrival_sha256", "score_sha256",
                  "baseline_train_excluded_sha256", "baseline_validation_excluded_sha256"):
        if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
            raise ValueError(f"四组的 {field} 不一致")
    if len(set(pool_hashes)) != 1:
        raise ValueError("四组首候选训练池不一致")
    if len({(plan["train_rows"], plan["epochs"], plan["learning_rate"])
            for plan in first_plans}) != 1:
        raise ValueError("四组首候选训练计划不一致")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    """读取四个模拟平台目录并输出核验后的 JSON 摘要。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    arguments = parser.parse_args()
    analyze(arguments.run_root)


if __name__ == "__main__":
    main()
