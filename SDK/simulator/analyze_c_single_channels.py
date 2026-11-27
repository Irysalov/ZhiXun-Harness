"""核验 C 任务三种单层 CNN 的固定回放或真实 4B 十轮实验。"""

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


CHANNELS = (8, 16, 32)
FOLD = 6
SCORE_GROUP = "engine-fold-06"


def run_directory(root: Path, channels: int) -> Path:
    """定位指定通道的十轮摘要与候选产物目录。"""
    architecture = f"3x{channels}-mean-12"  # 只改变卷积输出通道数。
    return (root / architecture / "benchmark" / "task-grouped" / "C" /
            f"holdout-{SCORE_GROUP}" / "uniform" / "structure-aware")


def engine_id(sample_id: str) -> str:
    """从公开样本 ID 提取发动机编号，以核对整机封存隔离。"""
    if "_c" not in sample_id:
        raise ValueError(f"C 样本 ID 不含循环编号：{sample_id}")
    return sample_id.rsplit("_c", 1)[0]


def verify_isolation(directory: Path, hidden_engines: set[str]) -> int:
    """扫描实际下发、训练和 gate 文件，确保封存发动机未被读取。"""
    checked = 0  # 已检查的可见数据文件数。
    for name in ("train.jsonl", "validation.jsonl", "training_pool.jsonl", "gate.jsonl"):
        for path in directory.rglob(name):
            with path.open(encoding="utf-8") as source:
                for line in source:
                    if engine_id(json.loads(line)["id"]) in hidden_engines:
                        raise ValueError(f"封存发动机混入可见数据：{path}")
            checked += 1
    if checked == 0:
        raise ValueError(f"没有找到可核验的数据文件：{directory}")
    return checked


def first_candidate_rmse(directory: Path, summary: dict, hidden_rows: list[dict],
                         architecture: str) -> tuple[float | None, str | None, dict | None]:
    """核对首个候选的随机初始化记录，再用封存行计算其 RMSE。"""
    for round_number, event in enumerate(summary["events"], start=1):
        trials = [trial for trial in event.get("trial_results", [])
                  if trial.get("candidate_artifact_id")]
        if not trials:
            continue
        candidate = (directory / "platform" / f"round-{round_number:02d}" /
                     trials[0]["candidate_artifact_id"])
        training = json.loads((candidate / "training.json").read_text(encoding="utf-8"))
        configuration = training["configuration"]  # 首候选实际执行的网络与训练参数。
        if (configuration["cnn_mode"] != "single" or
                configuration["single_architecture"] != architecture or
                configuration["cnn_initialization"] != "fresh" or
                configuration["parent_weights_reused"] or
                not training["temporal_window"]["fresh_initialized"]):
            raise ValueError(f"首候选未按指定结构随机初始化：{candidate}")
        predictions = predict_rows("C", candidate / "checkpoint.npz", hidden_rows)
        errors = [item["outputs"]["value"] - sample["answer"]
                  for item, sample in zip(predictions, hidden_rows)]
        first_rmse = math.sqrt(sum(error * error for error in errors) / len(errors))
        return first_rmse, training["train_sha256"], {
            "round": round_number,
            "train_rows": training["train_rows"],
            "epochs": training["configuration"]["requested_epochs"],
            "learning_rate": training["learning_rate"],
            "parameter_count": training["parameter_count"],
        }
    return None, None, None


def analyze(root: Path, model_action: str = "Replay") -> list[dict]:
    """按通道汇总同折成绩，验证父检查点、数据与封存隔离。"""
    _, _, _, hidden_rows = load_public("C", FOLD, 20261123, "task-grouped")
    hidden_engines = {engine_id(row["id"]) for row in hidden_rows}
    results = []  # 每种通道的首候选与最终封存成绩。
    protocols = []  # 三组的初始检查点、到达数据和封存摘要。
    pool_hashes = []  # 三组首候选实际训练池的摘要。
    for channels in CHANNELS:
        directory = run_directory(root, channels)
        summary = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        protocol = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
        architecture = f"3x{channels}-mean-12"
        if (len(summary["records"]) != 10 or
                protocol["score_group"] != SCORE_GROUP or
                protocol["model_action"] != model_action or
                protocol["single_architecture"] != architecture or
                protocol["cnn_mode"] != "single" or
                protocol["cnn_initialization"] != "fresh"):
            raise ValueError(f"轮次、封存组或网络配置不符：{directory}")
        first_rmse, pool_hash, first_plan = first_candidate_rmse(
            directory, summary, hidden_rows, architecture)
        pool_hashes.append(pool_hash)
        protocols.append(protocol)
        trials = [trial for event in summary["events"]
                  for trial in event.get("trial_results", [])
                  if trial.get("candidate_artifact_id")]
        results.append({
            "channels": channels,
            "hidden_rows": len(hidden_rows),
            "hidden_engines": len(hidden_engines),
            "first_candidate_rmse": round(first_rmse, 2) if first_rmse is not None else None,
            "first_candidate_plan": first_plan,
            "initial_rmse": round(summary["scores"][0]["before"]["rmse"], 2),
            "final_rmse": round(summary["scores"][0]["after"]["rmse"], 2),
            "candidates": len(trials),
            "accepted": sum(bool(trial["accepted"]) for trial in trials),
            "model_calls": sum(record["model_calls"] for record in summary["records"]),
            "checked_files": verify_isolation(directory, hidden_engines),
            "timing_seconds": summary["timing_seconds"],
        })
    for field in ("initial_checkpoint_sha256", "arrival_sha256", "score_sha256",
                  "baseline_train_excluded_sha256", "baseline_validation_excluded_sha256"):
        if any(protocol[field] != protocols[0][field] for protocol in protocols[1:]):
            raise ValueError(f"三组的 {field} 不一致")
    if model_action == "Replay" and len(set(pool_hashes)) != 1:
        raise ValueError("三组首候选使用的训练池不一致")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


def main() -> None:
    """读取三个运行目录，输出核验后的结果 JSON。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("--model-action", choices=("Replay", "PyTRiO"), default="Replay",
                        help="核对固定方案回放或真实模型决策实验")
    arguments = parser.parse_args()
    analyze(arguments.run_root, arguments.model_action)


if __name__ == "__main__":
    main()
