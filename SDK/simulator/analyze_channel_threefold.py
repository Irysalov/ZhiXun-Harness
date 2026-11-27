"""核验 B 任务三折、三种 CNN 通道数的固定方案实验。"""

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


BEARINGS = ("Bearing1_5", "Bearing2_5", "Bearing3_5")
CHANNELS = (8, 16, 32)


def read_run(root: Path, bearing: str, channels: int) -> tuple[Path, dict, dict]:
    """读取十轮摘要及平台协议，确认封存对象与网络结构。"""
    architecture = f"3x{channels}-mean-12"  # 仅通道数变化，卷积核、汇聚和回归头固定。
    directory = (root / bearing / architecture / "benchmark" / "task-grouped" / "B" /
                 f"holdout-{bearing}" / "uniform" / "structure-aware")
    summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
    protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if (len(summary["records"]) != 10 or protocol["score_group"] != bearing or
            protocol["single_architecture"] != architecture or
            protocol["model_action"] != "Replay"):
        raise ValueError(f"轮次、封存轴承、结构或回放模式不符：{directory}")
    return directory, summary, protocol


def first_candidate(directory: Path, summary: dict, hidden_rows: list[dict],
                    first_round: int) -> tuple[float, str]:
    """十轮结束后评估首个同父候选，并返回它实际使用的训练池摘要。"""
    trials = [trial for trial in summary["events"][first_round - 1]["trial_results"]
              if trial.get("candidate_artifact_id")]
    if len(trials) != 1:
        raise ValueError(f"第 {first_round} 轮应恰有一个训练完成的候选：{directory}")
    candidate = (directory / "platform" / f"round-{first_round:02d}" /
                 trials[0]["candidate_artifact_id"])
    training = json.loads((candidate / "training.json").read_text(encoding="utf-8"))
    outputs = predict_rows("B", candidate / "checkpoint.npz", hidden_rows)
    errors = [prediction["outputs"]["value"] - row["answer"]
              for prediction, row in zip(outputs, hidden_rows)]
    rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
    return rmse, training["train_sha256"]


def analyze(root: Path) -> list[dict]:
    """按折比较三种通道，核验输入同源与封存轴承未进入训练或 gate。"""
    rows = []  # 每组的候选分数、最终分数、采纳次数和运行时间。
    for fold, bearing in enumerate(BEARINGS):
        _, _, _, hidden_rows = load_public("B", fold, 20261123, "task-grouped")
        protocols = []  # 同折三组的数据、父检查点及封存集摘要。
        pool_hashes = []  # 同折首个候选的实际训练池摘要。
        first_round = 2 if fold == 1 else 1
        for channels in CHANNELS:
            directory, summary, protocol = read_run(root, bearing, channels)
            protocols.append(protocol)
            for name in ("train.jsonl", "validation.jsonl", "training_pool.jsonl", "gate.jsonl"):
                for path in directory.rglob(name):
                    if f"xjtu_{bearing}" in path.read_text(encoding="utf-8"):
                        raise ValueError(f"封存轴承混入训练或 gate：{path}")
            candidate_rmse, pool_hash = first_candidate(directory, summary,
                                                        hidden_rows, first_round)
            pool_hashes.append(pool_hash)
            trials = [trial for event in summary["events"]
                      for trial in event.get("trial_results", [])
                      if trial.get("candidate_artifact_id")]
            rows.append({
                "bearing": bearing,
                "hidden_rows": len(hidden_rows),
                "channels": channels,
                "first_candidate_rmse": round(candidate_rmse, 2),
                "initial_rmse": round(summary["scores"][0]["before"]["rmse"], 2),
                "final_rmse": round(summary["scores"][0]["after"]["rmse"], 2),
                "candidates": len(trials),
                "accepted": sum(bool(trial["accepted"]) for trial in trials),
                "seconds": summary["timing_seconds"]["total"],
            })
        for field in ("initial_checkpoint_sha256", "arrival_sha256", "score_sha256",
                      "baseline_train_excluded_sha256",
                      "baseline_validation_excluded_sha256"):
            if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
                raise ValueError(f"{bearing} 的 {field} 不一致")
        if len(set(pool_hashes)) != 1:
            raise ValueError(f"{bearing} 的首个候选训练池不一致")
    print(json.dumps(rows, ensure_ascii=False, indent=2))
    return rows


def main() -> None:
    """从命令行指定九组运行的共同目录，打印核验结果。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    arguments = parser.parse_args()
    analyze(arguments.run_root)


if __name__ == "__main__":
    main()
