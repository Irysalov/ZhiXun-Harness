"""核验 B 论文首层消融的数据隔离，并比较同父同池的首个候选。"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.experiments import load_public
from zhixun_sdk.industrial import predict_rows


VARIANTS = ("baseline", "log", "smooth", "afcm", "dual", "mva")
RELATIVE_RUN = Path("benchmark/task-grouped/B/holdout-Bearing2_5/uniform/structure-aware")


def read_run(root: Path, variant: str) -> tuple[Path, dict, dict]:
    """读取一个已结束的十轮实验和模拟平台留下的协议摘要。"""
    directory = root / variant / RELATIVE_RUN
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if len(summary["records"]) != 10 or protocol["score_group"] != "Bearing2_5":
        raise ValueError(f"实验未完成十轮或封存轴承不符：{directory}")
    return directory, summary, protocol


def candidate_score(directory: Path, summary: dict, hidden_rows: list[dict]) -> tuple[float, str]:
    """只在全部轮次结束后，对第二轮同源候选计算离线封存 RMSE。"""
    trials = [entry for entry in summary["events"][1].get("trial_results", [])
              if entry.get("candidate_artifact_id")]
    if len(trials) != 1:
        raise ValueError("第二轮必须恰有一个完成训练的候选")
    artifact_id = trials[0]["candidate_artifact_id"]
    candidate = directory / "platform" / "round-02" / artifact_id
    report = json.loads((candidate / "training.json").read_text(encoding="utf-8"))
    outputs = predict_rows("B", candidate / "checkpoint.npz", hidden_rows)
    errors = [result["outputs"]["value"] - row["answer"]
              for result, row in zip(outputs, hidden_rows)]
    return math.sqrt(sum(error * error for error in errors) / len(errors)), report["train_sha256"]


def analyze(dynamic_root: Path, controlled_root: Path) -> list[dict]:
    """核对十二组相同数据来源，并汇总两种决策口径和同源候选结果。"""
    _, _, _, hidden_rows = load_public("B", 1, 20261123, "task-grouped")
    protocols = []  # 逐组核对父检查点、下发批次和封存集完全一致。
    results = []
    pool_hashes = []  # 固定方案第 2 轮训练池的文件摘要。
    for variant in VARIANTS:
        dynamic_dir, dynamic, dynamic_protocol = read_run(dynamic_root, variant)
        controlled_dir, controlled, controlled_protocol = read_run(controlled_root, variant)
        protocols.extend((dynamic_protocol, controlled_protocol))
        for directory in (dynamic_dir, controlled_dir):
            for name in ("training_pool.jsonl", "gate.jsonl"):
                for path in directory.rglob(name):
                    if "xjtu_Bearing2_5" in path.read_text(encoding="utf-8"):
                        raise ValueError(f"封存轴承混入训练或门控：{path}")
        first_rmse, pool_hash = candidate_score(controlled_dir, controlled, hidden_rows)
        pool_hashes.append(pool_hash)
        dynamic_trials = [trial for event in dynamic["events"]
                          for trial in event.get("trial_results", [])
                          if trial.get("candidate_artifact_id")]
        results.append({
            "variant": variant,
            "same_parent_candidate_rmse": round(first_rmse, 2),
            "dynamic_final_rmse": round(dynamic["scores"][0]["after"]["rmse"], 2),
            "controlled_final_rmse": round(controlled["scores"][0]["after"]["rmse"], 2),
            "dynamic_candidates": len(dynamic_trials),
            "dynamic_accepted": sum(bool(trial["evaluation"]["accepted"]) for trial in dynamic_trials),
            "dynamic_seconds": dynamic["timing_seconds"]["total"],
            "controlled_seconds": controlled["timing_seconds"]["total"],
        })
    for field in ("initial_checkpoint_sha256", "score_sha256", "arrival_sha256",
                  "baseline_train_excluded_sha256", "baseline_validation_excluded_sha256"):
        if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
            raise ValueError(f"十二组的 {field} 不一致")
    if len(set(pool_hashes)) != 1:
        raise ValueError("固定方案第 2 轮的训练池不同")
    print(json.dumps({"holdout_rows": len(hidden_rows), "same_round2_training_pool": pool_hashes[0],
                      "results": results}, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    """从命令行指定两套十轮实验目录，打印可复核的精简结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamic_root", type=Path)
    parser.add_argument("controlled_root", type=Path)
    arguments = parser.parse_args()
    analyze(arguments.dynamic_root, arguments.controlled_root)


if __name__ == "__main__":
    main()
