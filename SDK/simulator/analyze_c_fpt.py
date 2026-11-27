"""核验 C 任务八通道 CNN 的 FPT 标签实验与无 FPT 对照。"""

from __future__ import annotations

import json
from pathlib import Path
import sys

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))

from simulator.analyze_c_preprocessing import first_report
from simulator.analyze_c_single_channels import (engine_id, first_candidate_rmse,
                                                  verify_isolation)
from simulator.experiments import load_public


SUFFIX = Path("benchmark/task-grouped/C/holdout-engine-fold-06/uniform/structure-aware")
RUNS = {
    "fixed-original": SDK_ROOT / "simulator/runs/c-single-cnn-channels-20261126/3x8-mean-12",
    "fixed-fpt": SDK_ROOT / "simulator/runs/c-fpt-8-fold06-20261127/replay",
    "4b-original": SDK_ROOT / "simulator/runs/c-single-cnn-4b-20261126/3x8-mean-12",
    "4b-fpt": SDK_ROOT / "simulator/runs/c-fpt-8-fold06-20261127/4b",
}
PLAN_FIELDS = ("requested_epochs", "learning_rate", "batch_size", "optimizer",
               "weight_decay", "regularization", "regularization_strength",
               "normalization_blend", "cnn_mode", "single_architecture",
               "cnn_initialization")


def analyze() -> list[dict]:
    """核验封存隔离、首候选同父同池同参数及训练池来源后汇总结果。"""
    _, _, _, hidden_rows = load_public("C", 6, 20261123, "task-grouped")
    hidden_engines = {engine_id(row["id"]) for row in hidden_rows}
    protocols = []  # 四组共同父检查点、到达批次及封存样本的摘要。
    comparisons = {}  # 只在固定回放或真实 4B 各自配对时比较首候选。
    results = []  # 每组首候选 gate、封存和最终继承结果。
    for name, root in RUNS.items():
        directory = root / SUFFIX
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        fpt_enabled = name.endswith("-fpt")
        model_action = "Replay" if name.startswith("fixed-") else "PyTRiO"
        if (len(summary["records"]) != 10 or protocol["model_action"] != model_action or
                protocol["score_group"] != "engine-fold-06" or
                protocol["cnn_mode"] != "single" or
                protocol["single_architecture"] != "3x8-mean-12" or
                protocol["cnn_initialization"] != "fresh" or
                protocol.get("c_fpt_label_mode", "none") !=
                ("plateau" if fpt_enabled else "none")):
            raise ValueError(f"实验配置或十轮协议不符：{directory}")
        first_rmse, pool_hash, first_plan = first_candidate_rmse(
            directory, summary, hidden_rows, "3x8-mean-12")
        training, trial = first_report(directory, summary)
        fpt = training.get("fpt_labels")  # 只允许本轮实际训练池成为标签重构来源。
        if (training["configuration"].get("fpt_label_mode", "none") !=
                ("plateau" if fpt_enabled else "none") or
                fpt_enabled and (not fpt or fpt["source_train_sha256"] != pool_hash or
                                 fpt["changed_rows"] <= 0)):
            raise ValueError(f"FPT 训练标签来源或回执不符：{directory}")
        plan = {field: training["configuration"][field] for field in PLAN_FIELDS}
        comparisons[name] = (pool_hash, plan)
        protocols.append(protocol)
        trials = [item for event in summary["events"]
                  for item in event.get("trial_results", []) if item.get("candidate_artifact_id")]
        results.append({
            "run": name,
            "hidden_rows": len(hidden_rows),
            "hidden_engines": len(hidden_engines),
            "first_plan": first_plan,
            "fpt_engines": fpt["engines_with_fpt"] if fpt else 0,
            "fpt_changed_rows": fpt["changed_rows"] if fpt else 0,
            "first_gate_rmse": round(trial["evaluation"]["candidate"], 2),
            "first_hidden_rmse": round(first_rmse, 2),
            "initial_hidden_rmse": round(summary["scores"][0]["before"]["rmse"], 2),
            "final_hidden_rmse": round(summary["scores"][0]["after"]["rmse"], 2),
            "candidates": len(trials),
            "accepted": sum(bool(item["accepted"]) for item in trials),
            "model_calls": sum(record["model_calls"] for record in summary["records"]),
            "checked_files": verify_isolation(directory, hidden_engines),
            "timing_seconds": summary["timing_seconds"],
        })
    for field in ("initial_checkpoint_sha256", "arrival_sha256", "score_sha256",
                  "baseline_train_excluded_sha256", "baseline_validation_excluded_sha256"):
        if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
            raise ValueError(f"四组的 {field} 不一致")
    for original, fpt in (("fixed-original", "fixed-fpt"), ("4b-original", "4b-fpt")):
        if comparisons[original] != comparisons[fpt]:
            raise ValueError(f"{original} 与 {fpt} 的首候选训练池或参数不一致")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    analyze()
