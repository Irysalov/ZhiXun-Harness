"""C 高置信度纠偏的十轮整机下发隔离实验。

每轮仅使用此前及本轮已到的完整设备。训练设备拟合纠偏器，独立设备
用于上线 gate；封存发动机只在本轮决定完成后评分。不调用大模型，
不修改官方 SDK 帧、提交入口或工业模型检查点。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys
import time

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler

SDK_ROOT = Path(__file__).resolve().parents[1]  # 当前 SDK 工程根目录。
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_health_signal_experiment import (HealthIndicator, correct, device_weights,  # noqa: E402
                                                   fit_probe, gate_decision, prepare,
                                                   probe_probability, score_regression)
from simulator.c_kalman_experiment import engine_key  # noqa: E402
from simulator.experiments import device_trajectory_batches, load_public  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.industrial import load_model  # noqa: E402


MIN_TRAIN_DEVICES = 2  # 至少两台已到设备才拟合跨设备纠偏器。
MIN_GATE_DEVICES = 2  # 至少两台完全独立的设备才判断上线。
MIN_GATE_GAIN = 0.1  # 本次研究的 RMSE 最小改善量，单位为循环。
MAX_GATE_DEVICE_DROP = 1.0  # 任一 gate 设备最多恶化一循环。
ROLLBACK_MARGIN = 0.1  # 新 gate 显示活跃纠偏比原父模型差时回退。


class HighConfidenceCorrector:
    """从当前累计训练设备构造健康指标、分类器与受限残差模型。"""

    def __init__(self, parent, training_rows: list[dict]):
        """仅读取本轮获准训练的已到设备和监督标签。"""
        started = time.perf_counter()
        training = prepare(training_rows, parent)
        labels = np.asarray([row["answer"] for row in training_rows], dtype=float)
        weights = device_weights(training_rows)
        if not np.any(labels >= 150.0) or not np.any(labels < 150.0):
            raise ValueError("当前训练设备尚不足以学习高寿命分类")
        self.health = HealthIndicator().fit(training, labels)
        features = np.column_stack((training["history"], self.health.transform(training)))
        self.probe = fit_probe(features, labels >= 150.0, weights)
        self.scaler = StandardScaler().fit(features)
        self.residual = Ridge(alpha=100.0).fit(
            self.scaler.transform(features), labels - training["prediction"],
            sample_weight=weights)
        self.training_seconds = time.perf_counter() - started
        self.training_rows = len(training_rows)

    def predict(self, prepared: dict) -> np.ndarray:
        """只凭当前与已见历史输出有界、高置信度的正向纠偏。"""
        features = np.column_stack((prepared["history"],
                                    self.health.transform(prepared)))
        residual = self.residual.predict(self.scaler.transform(features))
        high_probability = probe_probability(self.probe, features)
        return correct(prepared, residual, high_probability, mode="high-confidence")


def score_rmse(rows: list[dict], prediction: np.ndarray) -> float:
    """用本地 gate 或封存标签计算 RMSE，不把标签送入预测器。"""
    return score_regression(rows, prediction)["all"]["rmse"]


def run_fold(fold: int, score_seed: int, harness_run: Path | None = None) -> dict:
    """按十轮下发设备；可逐轮读取真实 4B Harness 已选中的父检查点。"""
    _, _, available, hidden = load_public("C", fold, score_seed, "task-grouped")
    arrival_seed = (score_seed if harness_run is not None else score_seed + fold * 1009)
    # 读取 Harness 产物时，抽签种子必须与模拟平台十轮运行完全一致。
    arrivals, undelivered = device_trajectory_batches(
        "C", available, arrival_seed, paired_fd=True)
    role_devices = {"train": set(), "gate": set(),
                    "hidden": {engine_key(row["id"]) for row in hidden},
                    "undelivered": {engine_key(row["id"]) for row in undelivered}}
    train_rows, gate_rows = [], []  # 仅累计本轮及此前已到达的合法行。
    seen_per_condition = defaultdict(int)  # 每种 FD 工况已到达的设备数量。
    parent = load_model("C", str(baseline_fixture_root("C") / "checkpoint.npz"))
    hidden_prepared = prepare(hidden, parent)
    baseline_hidden = score_rmse(hidden, hidden_prepared["prediction"])
    active = None  # 下一轮继承的活跃纠偏器；空值表示保持官方父模型。
    last_harness_artifact_id = "baseline"  # 4B 更换父模型后旧纠偏器不再适用。
    last_attempt_train_devices = 0  # 上次已尝试拟合时的训练设备数量。
    records = []  # 每轮到达、训练、门控和封存评分的紧凑记录。
    total_training_seconds = 0.0
    started = time.perf_counter()

    for round_number, batch in enumerate(arrivals, 1):
        new_device = None  # 本轮新到设备及其分配用途。
        new_role = None
        if batch:
            devices = {engine_key(row["id"]) for row in batch}
            if len(devices) != 1:
                raise ValueError("本轮必须恰好下发一台完整发动机")
            new_device = next(iter(devices))
            condition = new_device[0]
            new_role = "train" if seen_per_condition[condition] == 0 else "gate"
            seen_per_condition[condition] += 1
            role_devices[new_role].add(new_device)
            (train_rows if new_role == "train" else gate_rows).extend(batch)

        harness_artifact_id = "baseline"  # 本轮 4B 实际选中的工业模型产物。
        if harness_run is not None:
            summary_path = harness_run / f"round-{round_number:02d}" / "logs" / "summary.json"
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            harness_artifact_id = summary["decision"]["selected_artifact_id"]
            logged_roles = (summary.get("monitoring") or {}).get("roles")
            if (summary["platform_status"] != "confirmed" or
                    summary["model_name"] != "Qwen/Qwen3.5-4B" or
                    summary["data"]["cumulative_train"] != len(train_rows) + len(gate_rows) or
                    (logged_roles is not None and
                     (logged_roles["train"] != len(train_rows) or
                      logged_roles["gate"] != len(gate_rows)))):
                raise ValueError(f"第 {round_number} 轮 4B 下发数据或整机角色与纠偏实验不一致")
            if harness_artifact_id != last_harness_artifact_id:
                checkpoints = (list((harness_run / "artifacts").glob(
                    f"{harness_artifact_id}/checkpoint.npz")) if harness_artifact_id == "baseline"
                    else list(harness_run.glob(
                        f"round-*/{harness_artifact_id}/checkpoint.npz")))
                if len(checkpoints) != 1:
                    raise ValueError(f"4B 选中产物的检查点数量异常：{harness_artifact_id}")
                checkpoint = checkpoints[0]
                parent = load_model("C", str(checkpoint))
                if parent.meta.get("model_type", "baseline-mlp") != "baseline-mlp":
                    raise ValueError("当前纠偏器只支持父 MLP，不能复用其他网络的隐层特征")
                hidden_prepared = prepare(hidden, parent)
                active = None
                last_attempt_train_devices = 0
                last_harness_artifact_id = harness_artifact_id

        gate_prepared = prepare(gate_rows, parent) if gate_rows else None
        rollback = False  # 新 gate 到来后，活跃模型是否回退到官方父模型。
        if new_role == "gate" and active is not None:
            active_gate = active.predict(gate_prepared)
            rollback = (score_rmse(gate_rows, active_gate) >
                        score_rmse(gate_rows, gate_prepared["prediction"]) + ROLLBACK_MARGIN)
            if rollback:
                active = None

        trial = None  # 本轮只允许一份新训练候选，未满足条件时为空。
        enough_devices = (len(role_devices["train"]) >= MIN_TRAIN_DEVICES and
                          len(role_devices["gate"]) >= MIN_GATE_DEVICES)
        if enough_devices and len(role_devices["train"]) > last_attempt_train_devices:
            last_attempt_train_devices = len(role_devices["train"])
            candidate = HighConfidenceCorrector(parent, train_rows)
            total_training_seconds += candidate.training_seconds
            candidate_gate = candidate.predict(gate_prepared)
            parent_gate = (active.predict(gate_prepared) if active is not None else
                           gate_prepared["prediction"])
            decision = gate_decision(gate_rows, parent_gate, candidate_gate, MIN_GATE_GAIN)
            promoted = bool(decision["accepted"] and
                            decision["worst_device_drop"] <= MAX_GATE_DEVICE_DROP)
            trial = {"training_rows": candidate.training_rows,
                     "training_seconds": round(candidate.training_seconds, 3),
                     "gate_parent_rmse": decision["parent_rmse"],
                     "gate_candidate_rmse": decision["candidate_rmse"],
                     "worst_gate_device_drop": decision["worst_device_drop"],
                     "promoted": promoted}
            if promoted:
                active = candidate

        # 封存标签只在本轮选择完成后用于报告；不参与后续训练或 gate。
        selected_prediction = (active.predict(hidden_prepared) if active is not None else
                               hidden_prepared["prediction"])
        records.append({"round": round_number, "new_rows": len(batch),
                        "new_device": new_device, "new_role": new_role,
                        "harness_artifact_id": harness_artifact_id,
                        "train_devices": len(role_devices["train"]),
                        "gate_devices": len(role_devices["gate"]),
                        "rollback": rollback, "trial": trial,
                        "selected": "corrected" if active is not None else "baseline",
                        "harness_sealed_rmse": score_rmse(hidden, hidden_prepared["prediction"]),
                        "sealed_rmse": score_rmse(hidden, selected_prediction)})

    for left, left_name in enumerate(role_devices):
        for right_name in list(role_devices)[left + 1:]:
            if role_devices[left_name] & role_devices[right_name]:
                raise ValueError("训练、gate、封存或未下发设备交叉")
    return {"fold": fold, "arrival_seed": arrival_seed,
            "baseline_hidden_rmse": baseline_hidden,
            "harness_final_hidden_rmse": records[-1]["harness_sealed_rmse"],
            "final_hidden_rmse": records[-1]["sealed_rmse"],
            "final_selected": records[-1]["selected"],
            "training_seconds": total_training_seconds,
            "total_seconds": time.perf_counter() - started,
            "device_counts": {role: len(devices) for role, devices in role_devices.items()},
            "rounds": records}


def main() -> None:
    """运行预定整机折并保存逐轮证据，不生成提交镜像。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=(0, 4, 6))
    parser.add_argument("--score-seed", type=int, default=20261123)
    parser.add_argument("--harness-run", type=Path,
                        help="已完成的 4B 模拟平台目录；逐轮读取其已确认产物")
    parser.add_argument("--output", type=Path,
                        default=SDK_ROOT.parents[1] / "_experiments" /
                                "c-health-signals" / "ten-round-results.json")
    args = parser.parse_args()
    if args.harness_run is not None and len(args.folds) != 1:
        parser.error("一份 4B Harness 产物只对应一个封存折")
    results = {"design": "C complete-device ten-round causal replay",
               "score_seed": args.score_seed, "min_gate_gain": MIN_GATE_GAIN,
               "max_gate_device_drop": MAX_GATE_DEVICE_DROP,
               "minimum_train_devices": MIN_TRAIN_DEVICES,
               "minimum_gate_devices": MIN_GATE_DEVICES,
               "harness_run": str(args.harness_run) if args.harness_run else None,
               "folds": []}
    for fold in args.folds:
        result = run_fold(fold, args.score_seed, args.harness_run)
        results["folds"].append(result)
        print(f"折 {fold:02d}：基线 {result['baseline_hidden_rmse']:.2f}，"
              f"4B {result['harness_final_hidden_rmse']:.2f}，"
              f"第十轮 {result['final_hidden_rmse']:.2f}，"
              f"最终 {result['final_selected']}", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n",
                           encoding="utf-8")
    print(f"结果：{args.output}", flush=True)


if __name__ == "__main__":
    main()
