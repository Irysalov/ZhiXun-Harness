"""诊断 C 任务的工况误差与匿名时间窗口损失；封存标签只用于离线评分。"""

from __future__ import annotations

from collections import defaultdict
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.analyze_c_single_channels import engine_id, verify_isolation
from simulator.experiments import load_public
from zhixun_sdk.industrial import load_model, original_modules, predict_rows
from zhixun_sdk.target import train_from_parent
from zhixun_sdk.verifier import group_guard, local_gate


RUN_ROOT = (SDK_ROOT / "simulator/runs/c-single-cnn-channels-20261126/3x16-mean-12/"
            "benchmark/task-grouped/C/holdout-engine-fold-06/uniform/structure-aware")
GRID_ROOT = SDK_ROOT / "simulator/runs/c-diagnosis-20261127/candidate-grid"


def _rmse(errors: list[float]) -> float:
    """计算一组预测误差的均方根，单位为发动机循环。"""
    return math.sqrt(sum(error * error for error in errors) / len(errors))


def _engine_windows(rows: list[dict], values: np.ndarray, model, threshold: float) -> np.ndarray:
    """用模拟平台保存的发动机编号构造诊断窗口；此编号不进入正式预测。"""
    _, data = original_modules("C")
    return data.detected_engine_windows(
        [row["id"] for row in rows], values, model.meta["temporal_window_length"],
        model.scale, threshold)


def _evaluate(checkpoint: Path, rows: list[dict]) -> dict:
    """在同一检查点上测量匿名流、单点和已知发动机连续轨迹的差异。"""
    model = load_model("C", str(checkpoint))
    _, data = original_modules("C")
    values = np.asarray([data.flatten(row["inputs"])[1] for row in rows], dtype=np.float64)
    actual = np.asarray([row["answer"] for row in rows], dtype=np.float64)
    anonymous = np.asarray([item["outputs"]["value"] for item in predict_rows("C", checkpoint, rows)])
    predictions = {"anonymous": anonymous}
    if model.meta.get("temporal_window_length"):
        length = model.meta["temporal_window_length"]
        single = np.repeat(values[:, None, :], length, axis=1)
        predictions["single_row"] = model.predict(values, single)
        predictions["known_engine_same_threshold"] = model.predict(
            values, _engine_windows(rows, values, model, model.meta["continuity_threshold"]))
        predictions["known_engine_full_history"] = model.predict(
            values, _engine_windows(rows, values, model, float("inf")))
    groups = defaultdict(list)  # FD001–FD004 的行号；只用于分组汇总。
    engines = defaultdict(list)  # 每台封存发动机的行号；只用于误差分析。
    for index, row in enumerate(rows):
        groups[row["id"].split("_", 1)[0].upper()].append(index)
        engines[engine_id(row["id"])].append(index)
    scores = {}  # 每种输入方式的整体、各 FD 和各发动机 RMSE。
    stages = {"early_over_100": np.flatnonzero(actual > 100),
              "middle_31_to_100": np.flatnonzero((actual > 30) & (actual <= 100)),
              "late_0_to_30": np.flatnonzero(actual <= 30)}  # 真实 RUL 分段，仅用于离线诊断。
    for name, result in predictions.items():
        error = result - actual
        scores[name] = {
            "all": round(_rmse(error.tolist()), 3),
            "by_rul_stage": {stage: {"rows": len(indices),
                                     "rmse": round(_rmse(error[indices].tolist()), 3),
                                     "bias": round(float(np.mean(error[indices])), 3)}
                             for stage, indices in stages.items() if len(indices)},
            "by_fd": {group: {"rows": len(indices), "rmse": round(_rmse(error[indices].tolist()), 3)}
                      for group, indices in sorted(groups.items())},
            "by_engine": {group: round(_rmse(error[indices].tolist()), 3)
                          for group, indices in sorted(engines.items())},
        }
    result = {"checkpoint": str(checkpoint), "format": model.meta["format"],
              "rows": len(rows), "engines": len(engines), "scores": scores}
    if model.meta.get("temporal_window_length"):
        threshold = model.meta["continuity_threshold"]  # 训练池标定的匿名接续门槛。
        true_pairs = []  # 同机相邻循环在该门槛下的接续情况。
        for indices in engines.values():
            ordered = sorted(indices, key=lambda index: int(rows[index]["id"].rsplit("_c", 1)[1]))
            for left, right in zip(ordered, ordered[1:]):
                cycle_left = int(rows[left]["id"].rsplit("_c", 1)[1])
                cycle_right = int(rows[right]["id"].rsplit("_c", 1)[1])
                if cycle_right == cycle_left + 1:
                    distance = float(np.median(np.abs((values[right] - values[left]) / model.scale)))
                    true_pairs.append(distance <= threshold)
        result["continuity"] = {"threshold": threshold, "true_pairs": len(true_pairs),
                                "true_pair_accepted_fraction": round(float(np.mean(true_pairs)), 3)}
    return result


def analyze() -> list[dict]:
    """核对封存隔离，读取父模型及候选检查点，并输出诊断报告。"""
    _, _, _, hidden = load_public("C", 6, 20261123, "task-grouped")
    verify_isolation(RUN_ROOT, {engine_id(row["id"]) for row in hidden})
    summary = json.loads((RUN_ROOT / "summary.json").read_text(encoding="utf-8"))
    checkpoints = [("baseline", RUN_ROOT / "platform/round-01/previous/checkpoint.npz")]
    for event in summary["events"]:
        for trial in event.get("trial_results", []):
            artifact = trial.get("candidate_artifact_id")
            if artifact:
                checkpoints.append((f"round-{event['round']}-candidate-{artifact}",
                                    RUN_ROOT / "platform" / f"round-{event['round']:02d}" /
                                    artifact / "checkpoint.npz"))
    report = [{"name": name, **_evaluate(path, hidden)} for name, path in checkpoints]
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return report


def _read_rows(path: Path) -> list[dict]:
    """读取第一轮原样保存的合法训练池或 gate JSONL。"""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def candidate_grid() -> list[dict]:
    """固定首轮候选参数，从相同父模型和训练池续训并按正式 gate 规则比较。"""
    import os

    os.environ.update(ZHIXUN_C_SEQUENCE_LENGTH="10", ZHIXUN_C_CNN_MODE="single",
                      ZHIXUN_C_CNN_INITIALIZATION="fresh",
                      ZHIXUN_C_SINGLE_ARCHITECTURE="3x16-mean-12",
                      ZHIXUN_C_INPUT_PREPROCESSING="none", ZHIXUN_C_FPT_LABEL_MODE="none")
    workspace = next((RUN_ROOT / "platform/round-01/workspace").glob("zhixun-C-*"))
    trial = workspace / "trial-01"
    pool_path = trial / "training_pool.jsonl"  # 第一轮原样训练行，含公开标签。
    gate_path = trial / "gate.jsonl"  # 第一轮留出行，只供候选比较。
    parent_path = RUN_ROOT / "platform/round-01/previous/checkpoint.npz"
    gate_rows = _read_rows(gate_path)
    _, _, _, hidden = load_public("C", 6, 20261123, "task-grouped")
    verify_isolation(RUN_ROOT, {engine_id(row["id"]) for row in hidden})
    parent_outputs = predict_rows("C", parent_path, gate_rows)
    grid = ((50, .0002), (100, .0002), (200, .0002),
            (50, .0005), (100, .0005), (200, .0005),
            (50, .001), (100, .001), (200, .001))  # 在看 gate 分数之前固定的方案。
    results = []  # 每个候选在相同 gate 上的逐项判定。
    for index, (epochs, learning_rate) in enumerate(grid, 1):
        work_dir = GRID_ROOT / f"trial-{index:02d}-e{epochs}-lr{learning_rate}"
        work_dir.mkdir(parents=True, exist_ok=True)
        plan = {"epochs": epochs, "learning_rate": learning_rate, "batch_size": 256,
                "optimizer": "AdamW", "weight_decay": .01, "regularization": "l2",
                "regularization_strength": .001, "normalization_blend": 1.0}
        candidate = work_dir / "candidate/checkpoint.npz"
        if not candidate.is_file():
            train_from_parent("C", parent_path, pool_path, gate_path, work_dir,
                              plan, 1, index)
        report = json.loads((candidate.parent / "training.json").read_text(encoding="utf-8"))
        if (report["parent_checkpoint_sha256"] !=
                json.loads((RUN_ROOT / "protocol.json").read_text(encoding="utf-8"))[
                    "initial_checkpoint_sha256"] or
                report["train_sha256"] !=
                json.loads((RUN_ROOT / "platform/round-01/candidate-1-1/training.json").read_text(
                    encoding="utf-8"))["train_sha256"]):
            raise ValueError("候选不来自相同父检查点和训练池")
        candidate_outputs = predict_rows("C", candidate, gate_rows)
        gate = local_gate("C", gate_rows, parent_outputs, candidate_outputs, [], report, None)
        group = group_guard("C", gate_rows, parent_outputs, candidate_outputs)
        results.append({"epochs": epochs, "learning_rate": learning_rate,
                        "gate_parent_rmse": round(gate["parent"], 3),
                        "gate_candidate_rmse": round(gate["candidate"], 3),
                        "group_gain": round(group.get("group_macro_gain", 0), 4),
                        "worst_group_gain": round(group.get("worst_group_gain", 0), 4),
                        "accepted": gate["accepted"] and group["accepted"],
                        "checkpoint": str(candidate)})
    eligible = [result for result in results if result["accepted"]]
    selected = min(eligible, key=lambda item: item["gate_candidate_rmse"]) if eligible else None
    selected_path = Path(selected["checkpoint"]) if selected else parent_path
    conclusion = {"grid": results, "selected": selected,
                  "selected_hidden": _evaluate(selected_path, hidden)["scores"]["anonymous"]["all"],
                  "baseline_hidden": _evaluate(parent_path, hidden)["scores"]["anonymous"]["all"]}
    print(json.dumps(conclusion, ensure_ascii=False, indent=2))
    return results


def _fit_regimes(rows: list[dict], count: int = 6) -> dict:
    """仅用指定轮训练池的三项工况设置，拟合六个中心及各中心的传感器统计量。"""
    settings = np.asarray([row["inputs"]["settings"] for row in rows], dtype=np.float64)
    sensors = np.asarray([row["inputs"]["sensors"] for row in rows], dtype=np.float64)
    setting_mean = settings.mean(axis=0)
    setting_scale = settings.std(axis=0)
    setting_scale[setting_scale < 1e-12] = 1
    scaled = (settings - setting_mean) / setting_scale
    centers = [scaled[0]]  # 从训练池确定性选取相距最远的起始中心。
    for _ in range(1, count):
        nearest = np.min(np.sum((scaled[:, None, :] - np.asarray(centers)[None, :, :]) ** 2,
                                axis=2), axis=1)
        centers.append(scaled[int(np.argmax(nearest))])
    centers = np.asarray(centers, dtype=np.float64)
    for _ in range(30):
        labels = np.argmin(np.sum((scaled[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
        updated = np.asarray([scaled[labels == index].mean(axis=0) if np.any(labels == index)
                              else centers[index] for index in range(count)])
        if np.allclose(updated, centers, atol=1e-8):
            break
        centers = updated
    labels = np.argmin(np.sum((scaled[:, None, :] - centers[None, :, :]) ** 2, axis=2), axis=1)
    if any(np.sum(labels == index) < 20 for index in range(count)):
        raise ValueError("首轮训练池不足以拟合六个工况")
    sensor_mean = np.asarray([sensors[labels == index].mean(axis=0)
                              for index in range(count)])
    sensor_scale = np.asarray([sensors[labels == index].std(axis=0)
                               for index in range(count)])
    sensor_scale[sensor_scale < 1e-12] = 1
    return {"setting_mean": setting_mean, "setting_scale": setting_scale,
            "centers": centers, "sensor_mean": sensor_mean, "sensor_scale": sensor_scale,
            "counts": np.bincount(labels, minlength=count).tolist()}


def _regime_transform(rows: list[dict], fitted: dict) -> list[dict]:
    """用训练池冻结的工况中心变换传感器；保留原 ID、标签及工况设置。"""
    settings = np.asarray([row["inputs"]["settings"] for row in rows], dtype=np.float64)
    scaled = (settings - fitted["setting_mean"]) / fitted["setting_scale"]
    labels = np.argmin(np.sum((scaled[:, None, :] - fitted["centers"][None, :, :]) ** 2,
                              axis=2), axis=1)
    transformed = []  # 在原始训练、gate 或封存行上生成相同格式的输入。
    for row, label in zip(rows, labels):
        sensors = np.asarray(row["inputs"]["sensors"], dtype=np.float64)
        transformed.append({**row, "inputs": {**row["inputs"], "sensors": (
            (sensors - fitted["sensor_mean"][label]) /
            fitted["sensor_scale"][label]).tolist()}})
    return transformed


def regime_pilot(round_number: int) -> dict:
    """仅从指定轮训练池拟合工况标准化，并与该轮原候选同参数对照。"""
    import os

    from zhixun_sdk.platform_data import write_jsonl

    os.environ.update(ZHIXUN_C_SEQUENCE_LENGTH="10", ZHIXUN_C_CNN_MODE="single",
                      ZHIXUN_C_CNN_INITIALIZATION="fresh",
                      ZHIXUN_C_SINGLE_ARCHITECTURE="3x16-mean-12",
                      ZHIXUN_C_INPUT_PREPROCESSING="none", ZHIXUN_C_FPT_LABEL_MODE="none")
    round_dir = RUN_ROOT / "platform" / f"round-{round_number:02d}"
    workspace = next((round_dir / "workspace").glob("zhixun-C-*"))
    trial = workspace / "trial-01"
    original_pool = trial / "training_pool.jsonl"
    original_gate = trial / "gate.jsonl"
    pool_rows = _read_rows(original_pool)
    gate_rows = _read_rows(original_gate)
    _, _, _, hidden = load_public("C", 6, 20261123, "task-grouped")
    verify_isolation(RUN_ROOT, {engine_id(row["id"]) for row in hidden})
    fitted = _fit_regimes(pool_rows)
    GRID_ROOT.mkdir(parents=True, exist_ok=True)
    transformed_pool = GRID_ROOT / f"regime-round-{round_number:02d}-training-pool.jsonl"
    transformed_gate = GRID_ROOT / f"regime-round-{round_number:02d}-gate.jsonl"
    for path, rows in ((transformed_pool, _regime_transform(pool_rows, fitted)),
                       (transformed_gate, _regime_transform(gate_rows, fitted))):
        if path.is_file():
            if _read_rows(path) != rows:
                raise ValueError(f"已有实验输入与本次训练池拟合结果不一致：{path}")
        else:
            write_jsonl(path, rows)
    parent = round_dir / "previous/checkpoint.npz"
    summary = json.loads((RUN_ROOT / "summary.json").read_text(encoding="utf-8"))
    trial_result = next(item for item in summary["events"][round_number - 1]["trial_results"]
                        if item.get("candidate_artifact_id"))
    original_candidate = round_dir / trial_result["candidate_artifact_id"]
    raw_report = json.loads((original_candidate / "training.json").read_text(encoding="utf-8"))
    original_config = raw_report["configuration"]  # 唯一变化是输入的工况标准化。
    work_dir = GRID_ROOT / f"regime-round-{round_number:02d}"
    work_dir.mkdir(parents=True, exist_ok=True)
    plan = {"epochs": original_config["requested_epochs"],
            "learning_rate": original_config["learning_rate"],
            "batch_size": original_config["batch_size"],
            "optimizer": original_config["optimizer"],
            "weight_decay": original_config["weight_decay"],
            "regularization": original_config["regularization"],
            "regularization_strength": original_config["regularization_strength"],
            "normalization_blend": original_config["normalization_blend"]}
    checkpoint = work_dir / "candidate/checkpoint.npz"
    if not checkpoint.is_file():
        train_from_parent("C", parent, transformed_pool, transformed_gate, work_dir,
                          plan, round_number, 10)
    report = json.loads((checkpoint.parent / "training.json").read_text(encoding="utf-8"))
    pool_sha = "sha256:" + hashlib.sha256(transformed_pool.read_bytes()).hexdigest()
    if report["train_sha256"] != pool_sha:
        raise ValueError("工况候选的训练池与冻结的变换不一致")
    parent_outputs = predict_rows("C", parent, gate_rows)
    candidate_outputs = predict_rows("C", checkpoint, _regime_transform(gate_rows, fitted))
    gate = local_gate("C", gate_rows, parent_outputs, candidate_outputs, [], report, None)
    group = group_guard("C", gate_rows, parent_outputs, candidate_outputs)
    transformed_hidden = _regime_transform(hidden, fitted)  # 封存行只在训练完成后变换、评分。
    predictions = predict_rows("C", checkpoint, transformed_hidden)
    errors = [output["outputs"]["value"] - row["answer"]
              for output, row in zip(predictions, hidden)]
    hidden_rmse = _rmse(errors)
    by_fd = defaultdict(list)  # 只在离线封存诊断中查看各 FD 的误差。
    for row, error in zip(hidden, errors):
        by_fd[row["id"].split("_", 1)[0].upper()].append(error)
    result = {"round": round_number, "train_rows": len(pool_rows),
              "train_source_sha256": hashlib.sha256(
        original_pool.read_bytes()).hexdigest(), "regime_counts": fitted["counts"],
              "gate_parent_rmse": round(gate["parent"], 3),
              "gate_raw_candidate_rmse": round(trial_result["evaluation"]["candidate"], 3),
              "gate_regime_candidate_rmse": round(gate["candidate"], 3),
              "gate_groups": group["groups"],
              "regime_group_gain": round(group.get("group_macro_gain", 0), 4),
              "regime_worst_group_gain": round(group.get("worst_group_gain", 0), 4),
              "regime_accepted": gate["accepted"] and group["accepted"],
              "raw_candidate_hidden_rmse": round(_evaluate(
                  original_candidate / "checkpoint.npz", hidden)[
                      "scores"]["anonymous"]["all"], 3),
              "regime_candidate_hidden_rmse": round(hidden_rmse, 3),
              "regime_hidden_by_fd": {name: {"rows": len(values), "rmse": round(_rmse(values), 3)}
                                      for name, values in sorted(by_fd.items())},
              "original_parent_sha256": raw_report["parent_checkpoint_sha256"]}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


def continuity_audit(regime: bool = False) -> dict:
    """量化原始或工况标准化距离的同机接续率及跨机误接率。"""
    _, data = original_modules("C")
    workspace = next((RUN_ROOT / "platform/round-01/workspace").glob("zhixun-C-*"))
    pool_path = workspace / "trial-01/training_pool.jsonl"
    raw_pool = _read_rows(pool_path)
    transformed_pool = (_regime_transform(raw_pool, _fit_regimes(raw_pool)) if regime
                        else raw_pool)
    train = {"ids": [row["id"] for row in transformed_pool],
             "x": np.asarray([data.flatten(row["inputs"])[1] for row in transformed_pool])}
    checkpoint = (GRID_ROOT / "regime-round-01/candidate/checkpoint.npz" if regime else
                  RUN_ROOT / "platform/round-01/candidate-1-1/checkpoint.npz")
    model = load_model("C", str(checkpoint))
    groups = defaultdict(dict)  # 可训发动机的循环号到行位置。
    for index, identity in enumerate(train["ids"]):
        groups[engine_id(identity)][int(identity.rsplit("_c", 1)[1])] = index
    positive = []  # 同一发动机的真实相邻循环跳变。
    for cycles in groups.values():
        for cycle, index in cycles.items():
            previous = cycles.get(cycle - 1)
            if previous is not None:
                positive.append(data._transition_distance(
                    train["x"][previous], train["x"][index], model.scale))
    engine_names = sorted(groups)
    rng = np.random.default_rng(42)
    negative = []  # 只从可训行抽取异机样本，避免封存数据参与标定。
    for _ in range(2048):
        first, second = rng.choice(len(engine_names), size=2, replace=False)
        first_row = int(rng.choice(list(groups[engine_names[first]].values())))
        second_row = int(rng.choice(list(groups[engine_names[second]].values())))
        negative.append(data._transition_distance(
            train["x"][first_row], train["x"][second_row], model.scale))
    positive = np.asarray(positive)
    negative = np.asarray(negative)
    strict = model.meta["continuity_threshold"]
    relaxed = float(np.quantile(positive, .9))
    _, _, _, hidden = load_public("C", 6, 20261123, "task-grouped")
    transformed_hidden = (_regime_transform(hidden, _fit_regimes(raw_pool)) if regime
                          else hidden)
    values = np.asarray([data.flatten(row["inputs"])[1] for row in transformed_hidden])
    true_distances = []  # 封存折仅用于离线检验接续率，绝不参与阈值拟合。
    boundary_distances = []  # 不同发动机在预测流中相邻的边界跳变。
    for index in range(1, len(hidden)):
        distance = data._transition_distance(values[index - 1], values[index], model.scale)
        if engine_id(hidden[index - 1]["id"]) == engine_id(hidden[index]["id"]):
            true_distances.append(distance)
        else:
            boundary_distances.append(distance)
    thresholds = {"strict": strict, "negative_10": float(np.quantile(negative, .10)),
                  "negative_20": float(np.quantile(negative, .20)),
                  "positive_90": relaxed}  # 候选阈值全由训练池配对决定。
    result = {"distance_input": "regime_standardized" if regime else "raw",
              "training_positive_pairs": len(positive), "training_negative_pairs": len(negative),
              "hidden_true_pairs": len(true_distances), "hidden_engine_boundaries": len(boundary_distances),
              "thresholds": {name: {"value": value,
                                    "training_true_join": float(np.mean(positive <= value)),
                                    "training_cross_join": float(np.mean(negative <= value)),
                                    "hidden_true_join": float(np.mean(np.asarray(true_distances) <= value)),
                                    "hidden_boundary_join": float(np.mean(np.asarray(boundary_distances) <= value))}
                             for name, value in thresholds.items()}}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-grid", action="store_true", help="训练首轮固定参数网格")
    parser.add_argument("--regime-pilot", type=int, choices=(1, 4),
                        help="指定轮训练池拟合六工况标准化对照")
    parser.add_argument("--continuity-audit", action="store_true",
                        help="比较保守与放宽接续门槛")
    parser.add_argument("--regime-distance", action="store_true",
                        help="用训练池拟合的六工况标准化计算接续距离")
    options = parser.parse_args()
    if options.candidate_grid:
        candidate_grid()
    elif options.regime_pilot is not None:
        regime_pilot(options.regime_pilot)
    elif options.continuity_audit:
        continuity_audit(options.regime_distance)
    else:
        analyze()
