"""核验 B 单层 CNN 五组结构对照的数据隔离与结果。"""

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


ARCHITECTURES = ("3x8-mean-12", "3x8-flat-12", "3x8-mean-50",
                 "3x32-mean-12", "2x8-mean-12")
RUN_PATH = Path("benchmark/task-grouped/B/holdout-Bearing2_5/uniform/structure-aware")


def read_run(root: Path, architecture: str) -> tuple[Path, dict, dict]:
    """读取指定结构的十轮结果与数据协议，并确认封存轴承编号。"""
    directory = root / architecture / RUN_PATH
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if (len(summary["records"]) != 10 or protocol["score_group"] != "Bearing2_5" or
            protocol["single_architecture"] != architecture):
        raise ValueError(f"实验轮次、封存轴承或网络结构不匹配：{directory}")
    return directory, summary, protocol


def round_two_score(directory: Path, summary: dict,
                    hidden_rows: list[dict]) -> tuple[float, str]:
    """全部十轮结束后评估第二轮候选，读取该候选实际训练池摘要。"""
    trials = [trial for trial in summary["events"][1].get("trial_results", [])
              if trial.get("candidate_artifact_id")]
    if len(trials) != 1:
        raise ValueError(f"第 2 轮必须恰有一个完成训练的候选：{directory}")
    candidate = directory / "platform" / "round-02" / trials[0]["candidate_artifact_id"]
    report = json.loads((candidate / "training.json").read_text(encoding="utf-8"))
    predictions = predict_rows("B", candidate / "checkpoint.npz", hidden_rows)
    errors = [prediction["outputs"]["value"] - row["answer"]
              for prediction, row in zip(predictions, hidden_rows)]
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    return rmse, report["train_sha256"]


def analyze(dynamic_root: Path, controlled_root: Path) -> list[dict]:
    """检查十组数据来源相同、未混入封存轴承，并汇总分数与开销。"""
    _, _, _, hidden_rows = load_public("B", 1, 20261123, "task-grouped")
    protocols = []  # 逐组核对父检查点、十批到达与封存集的摘要。
    pool_hashes = []  # 固定方案第 2 轮的训练池必须完全一致。
    results = []
    for architecture in ARCHITECTURES:
        dynamic_dir, dynamic, dynamic_protocol = read_run(dynamic_root, architecture)
        controlled_dir, controlled, controlled_protocol = read_run(controlled_root, architecture)
        protocols.extend((dynamic_protocol, controlled_protocol))
        for directory in (dynamic_dir, controlled_dir):
            for name in ("training_pool.jsonl", "gate.jsonl"):
                for path in directory.rglob(name):
                    if "xjtu_Bearing2_5" in path.read_text(encoding="utf-8"):
                        raise ValueError(f"封存轴承混入训练或 gate：{path}")
        first_score, pool_hash = round_two_score(controlled_dir, controlled, hidden_rows)
        pool_hashes.append(pool_hash)
        trials = [trial for event in dynamic["events"]
                  for trial in event.get("trial_results", [])
                  if trial.get("candidate_artifact_id")]
        results.append({
            "architecture": architecture,
            "round_two_controlled_rmse": round(first_score, 2),
            "controlled_final_rmse": round(controlled["scores"][0]["after"]["rmse"], 2),
            "dynamic_final_rmse": round(dynamic["scores"][0]["after"]["rmse"], 2),
            "dynamic_candidates": len(trials),
            "dynamic_accepted": sum(bool(trial["accepted"]) for trial in trials),
            "dynamic_model_calls": sum(record["model_calls"] for record in dynamic["records"]),
            "controlled_seconds": controlled["timing_seconds"]["total"],
            "dynamic_seconds": dynamic["timing_seconds"]["total"],
        })
    for field in ("initial_checkpoint_sha256", "score_sha256", "arrival_sha256",
                  "baseline_train_excluded_sha256", "baseline_validation_excluded_sha256"):
        if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
            raise ValueError(f"十组的 {field} 不一致")
    if len(set(pool_hashes)) != 1:
        raise ValueError("固定方案第 2 轮训练池不一致")
    print(json.dumps({"holdout_rows": len(hidden_rows),
                      "same_round_two_pool_sha256": pool_hashes[0],
                      "results": results}, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    """从命令行指定 4B 与固定方案的实验目录，打印可复核结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dynamic_root", type=Path)
    parser.add_argument("controlled_root", type=Path)
    arguments = parser.parse_args()
    analyze(arguments.dynamic_root, arguments.controlled_root)


if __name__ == "__main__":
    main()
