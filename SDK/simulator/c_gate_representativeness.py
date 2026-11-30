"""只在模拟器中研究 C gate 是否能代表新的整台发动机。

同折所有门控规则共用父权重、训练设备、候选网络与外层封存设备；
脚本不修改提交镜像，不调用 PyTRiO，也不把外层封存标签用于候选训练。
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr
import torch

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

from simulator.c_dual_mixer import ParentMLP, parent_features  # noqa: E402
from simulator.c_dual_mixer_experiment import prepare_public_stream  # noqa: E402
from simulator.c_lightweight_methods import (GATE_GRID, fit_candidate,  # noqa: E402
                                             predict_network, row_labels,
                                             sampled_rul_probabilities,
                                             score_rows, trajectory_pairs)
from simulator.host import baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id  # noqa: E402
from zhixun_sdk.industrial import load_model, predict_rows  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402

# 九组固定 MSE 参数加两种已验证可运行的轻量候选，避免候选库只含一种训练方式。
CANDIDATES = tuple((f"e{epochs}-lr{rate:g}", "ordinary", epochs, rate)
                   for epochs, rate in GATE_GRID) + (
                       ("rul-balanced", "rul-balanced", 60, .001),
                       ("trajectory-angle", "trajectory-angle", 60, .001))
FOLDS = (1, 2, 5, 7, 9)  # 本次先锁定五个整机封存折，不依据本次评分增减折号。
SUBSAMPLE_SEEDS = tuple(range(10))  # 每种组成方式使用同样十个抽样种子。


def output_values(outputs: list[dict]) -> np.ndarray:
    """取出 SDK 单行预测字典中的 RUL 数值，保持原有行序。"""
    return np.asarray([item["outputs"]["value"] for item in outputs], dtype=np.float64)


def engine_positions(rows: list[dict]) -> dict[str, np.ndarray]:
    """把公开 gate 行按 C 样本 ID 中的发动机编号归组。"""
    positions = defaultdict(list)  # 发动机身份到公开 gate 的行位置。
    for index, row in enumerate(rows):
        engine = _engine_id(row["id"])
        if engine is None:
            raise ValueError("此独立实验需要公开 C 行带有可识别的发动机 ID")
        positions[engine].append(index)
    return {engine: np.asarray(indices, dtype=np.int64)
            for engine, indices in positions.items()}


def score_gain(truth: np.ndarray, parent: np.ndarray, candidate: np.ndarray,
               positions: dict[str, np.ndarray], selected: tuple[str, ...],
               method: str) -> float | None:
    """在同一批 gate 行上计算逐行、逐发动机或逐工况的相对 RMSE 收益。"""
    if method == "rows":
        indices = np.sort(np.concatenate([positions[engine] for engine in selected]))
        parent_rmse = math.sqrt(float(np.mean((parent[indices] - truth[indices]) ** 2)))
        candidate_rmse = math.sqrt(float(np.mean((candidate[indices] - truth[indices]) ** 2)))
    else:
        groups = defaultdict(list)  # 汇总时每台发动机或每种 FD 工况各占一票。
        for engine in selected:
            key = engine if method == "engines" else engine.split(":")[0]
            groups[key].extend(positions[engine])
        if method == "fd" and len(groups) != 4:
            return None
        parent_rmse = float(np.mean([
            math.sqrt(float(np.mean((parent[indices] - truth[indices]) ** 2)))
            for indices in groups.values()]))
        candidate_rmse = float(np.mean([
            math.sqrt(float(np.mean((candidate[indices] - truth[indices]) ** 2)))
            for indices in groups.values()]))
    return (parent_rmse - candidate_rmse) / max(parent_rmse, 1e-12)


def choose_candidate(gains: dict[str, float | None], *, threshold: float,
                     eligible: dict[str, bool] | None = None) -> dict:
    """仅凭公开 gate 锁定模型身份；此函数不接收封存行或分数。"""
    allowed = {name: gain for name, gain in gains.items()
               if gain is not None and gain >= threshold and (eligible is None or eligible[name])}
    selected = max(allowed, key=lambda name: (allowed[name], name)) if allowed else None
    return {"selected": selected or "parent",
            "selected_gate_gain": allowed.get(selected) if selected else None,
            "eligible_candidates": sorted(allowed)}


def assess_choice(choice: dict, hidden_scores: dict[str, float],
                  parent_hidden: float) -> dict:
    """gate 选择已经锁定后，才用封存分数统计实际收益与错误。"""
    selected = choice["selected"] if choice["selected"] != "parent" else None
    selected_hidden = hidden_scores[selected] if selected else parent_hidden
    return {"selected": choice["selected"], "selected_hidden_rmse": selected_hidden,
            "parent_hidden_rmse": parent_hidden,
            "oracle_hidden_rmse": min(parent_hidden, *hidden_scores.values()),
            "selected_gate_gain": choice["selected_gate_gain"],
            "false_accept": selected is not None and selected_hidden > parent_hidden,
            "missed_material_candidates": sum(
                (parent_hidden - score) / parent_hidden >= .01 and
                name not in choice["eligible_candidates"]
                for name, score in hidden_scores.items())}


def balanced_engines(groups: dict[str, list[str]], count: int,
                     seed: int) -> tuple[str, ...]:
    """按分组轮流取设备，直到取得与随机组相同的发动机数量。"""
    random = np.random.default_rng(seed)
    buckets = {key: list(random.permutation(sorted(values)))
               for key, values in groups.items() if values}
    selected = []
    while len(selected) < count:
        progressed = False
        for key in sorted(buckets):
            if buckets[key] and len(selected) < count:
                selected.append(buckets[key].pop())
                progressed = True
        if not progressed:
            raise ValueError("gate 候选设备少于要求的抽样数量")
    return tuple(sorted(selected))


def gate_subsets(positions: dict[str, np.ndarray], seed: int) -> dict[str, tuple[str, ...]]:
    """从同一 gate 储备池抽一半设备，比较随机、FD 和 FD×长度分层。"""
    engines = sorted(positions)
    count = len(engines) // 2  # 三种抽样保持相同的发动机数量。
    random = np.random.default_rng(seed)
    by_fd = defaultdict(list)
    for engine in engines:
        by_fd[engine.split(":")[0]].append(engine)
    by_fd_length = defaultdict(list)
    for fd, members in by_fd.items():
        median_length = float(np.median([len(positions[name]) for name in members]))
        for engine in members:
            span = "short" if len(positions[engine]) <= median_length else "long"
            by_fd_length[f"{fd}:{span}"].append(engine)
    return {"random": tuple(sorted(random.choice(engines, size=count, replace=False))),
            "fd-balanced": balanced_engines(by_fd, count, seed),
            "fd-length-balanced": balanced_engines(by_fd_length, count, seed)}


def role_digest(rows: list[dict]) -> str:
    """记下训练、gate 或封存样本身份，结果文件不复制原始数据。"""
    identities = "\n".join(sorted(row["id"] for row in rows))
    return hashlib.sha256(identities.encode()).hexdigest()


def role_distribution(rows: list[dict]) -> dict:
    """显示各工况和寿命阶段所占行数，供事后解释 gate 与封存差异。"""
    fd_counts = defaultdict(int)
    for row in rows:
        fd_counts[row["id"].split("_")[0]] += 1
    rul_counts = np.bincount(np.digitize(row_labels(rows), (30, 60, 120)), minlength=4)
    return {"rows": len(rows), "engines": len({_engine_id(row["id"]) for row in rows}),
            "fd_rows": dict(fd_counts),
            "rul_rows": dict(zip(("<30", "30-59", "60-119", ">=120"),
                                  map(int, rul_counts)))}


def run_fold(fold: int, output_root: Path) -> dict:
    """同父训练固定候选，再独立比较汇总规则和 gate 设备组成。"""
    training, gate, hidden, rounds = prepare_public_stream(fold)
    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    labels = row_labels(training)
    train_features = torch.from_numpy(parent_features(training, parent))
    gate_features = torch.from_numpy(parent_features(gate, parent))
    gate_truth = row_labels(gate).astype(np.float64)
    parent_gate_outputs = predict_rows("C", parent_path, gate)
    parent_gate = output_values(parent_gate_outputs)
    # 父权重的 PyTorch 表达必须与 SDK 原预测入口一致，候选收益才可比较。
    torch_parent_gate = output_values(predict_network(ParentMLP(parent), gate_features, parent))
    parent_prediction_max_delta = float(np.max(np.abs(parent_gate - torch_parent_gate)))
    if parent_prediction_max_delta > 1e-3:
        raise ValueError(f"父模型预测不一致：最大差值 {parent_prediction_max_delta:.6g}")
    positions = engine_positions(gate)
    all_engines = tuple(sorted(positions))
    probabilities, _ = sampled_rul_probabilities(labels)
    pairs = trajectory_pairs(training)
    candidates = {}  # 此时尚不读取封存标签；所有候选都只看同一份训练池。
    for name, arm, epochs, rate in CANDIDATES:
        network, report = fit_candidate(parent, train_features, labels, arm, pairs,
                                        probabilities, epochs=epochs, batch_size=256,
                                        learning_rate=rate)
        outputs = predict_network(network, gate_features, parent)
        gate_result = local_gate("C", gate, parent_gate_outputs, outputs, [], report, None)
        group_result = group_guard("C", gate, parent_gate_outputs, outputs)
        candidates[name] = {"network": network, "report": report,
                            "gate_outputs": outputs, "gate_values": output_values(outputs),
                            "current_eligible": bool(gate_result["accepted"] and
                                                     group_result["accepted"]),
                            "fd_guard": group_result,
                            "gate_rmse": gate_result["candidate"]}
        print(f"fold {fold:02d} {name}: gate {gate_result['parent']:.2f} -> "
              f"{gate_result['candidate']:.2f}", flush=True)
    full_gains = {method: {name: score_gain(
        gate_truth, parent_gate, candidate["gate_values"], positions,
        all_engines, method) for name, candidate in candidates.items()}
        for method in ("rows", "engines", "fd")}
    rule_choices = {}  # 所有规则先用 gate 独立做决定，再读取封存目标。
    for method, threshold in (("rows", 0), ("rows", .01),
                              ("engines", 0), ("engines", .01),
                              ("fd", 0), ("fd", .01)):
        key = f"{method}-{threshold:g}"
        rule_choices[key] = choose_candidate(full_gains[method], threshold=threshold)
    rule_choices["current"] = choose_candidate(
        full_gains["rows"], threshold=.01,
        eligible={name: candidate["current_eligible"]
                  for name, candidate in candidates.items()})
    subsamples = []  # 相同候选在不同设备组成的 gate 上重复判断，封存组始终不变。
    for repeat in SUBSAMPLE_SEEDS:
        for method, selected_engines in gate_subsets(positions, 20261128 + fold * 100 + repeat).items():
            gains = {name: score_gain(gate_truth, parent_gate,
                                      candidate["gate_values"], positions,
                                      selected_engines, "rows")
                     for name, candidate in candidates.items()}
            decision = choose_candidate(gains, threshold=.01)
            subsamples.append({"repeat": repeat, "method": method,
                               "engines": len(selected_engines),
                               "rows": sum(len(positions[engine]) for engine in selected_engines),
                               "fd_engines": {fd: sum(engine.startswith(fd + ":")
                                                     for engine in selected_engines)
                                              for fd in ("fd001", "fd002", "fd003", "fd004")},
                               "decision": decision})
    # 外层封存设备直到全部 gate 选择锁定之后才参与评分。
    parent_hidden_outputs = predict_rows("C", parent_path, hidden)
    parent_hidden = score_rows(hidden, parent_hidden_outputs)
    hidden_features = torch.from_numpy(parent_features(hidden, parent))
    hidden_scores = {}  # 外层整机 RMSE 只核验选择，不回传训练或 gate。
    hidden_details = {}
    for name, candidate in candidates.items():
        outputs = predict_network(candidate["network"], hidden_features, parent)
        details = score_rows(hidden, outputs)
        hidden_scores[name] = details["rmse"]
        hidden_details[name] = details
    rules = {name: assess_choice(choice, hidden_scores, parent_hidden["rmse"])
             for name, choice in rule_choices.items()}
    for subset in subsamples:
        subset["decision"] = assess_choice(subset["decision"], hidden_scores,
                                            parent_hidden["rmse"])
    rank_correlations = {}
    hidden_gains = [(parent_hidden["rmse"] - hidden_scores[name]) /
                    parent_hidden["rmse"] for name in candidates]
    for method, gains in full_gains.items():
        correlation = float(spearmanr(list(gains.values()), hidden_gains).statistic)
        rank_correlations[method] = correlation if math.isfinite(correlation) else None
    result = {"fold": fold, "rounds": rounds,
              "parent_checkpoint_sha256": hashlib.sha256(parent_path.read_bytes()).hexdigest(),
              "parent_prediction_max_delta": parent_prediction_max_delta,
              "role_ids_sha256": {"train": role_digest(training), "gate": role_digest(gate),
                                  "hidden": role_digest(hidden)},
              "distributions": {"train": role_distribution(training),
                                "gate": role_distribution(gate),
                                "hidden": role_distribution(hidden)},
              "parent_gate_rmse": score_rows(gate, parent_gate_outputs)["rmse"],
              "parent_hidden": parent_hidden,
              "candidates": {name: {"training": value["report"],
                                    "gate_rmse": value["gate_rmse"],
                                    "current_eligible": value["current_eligible"],
                                    "fd_guard": value["fd_guard"],
                                    "full_gate_gain": {method: gains[name]
                                                       for method, gains in full_gains.items()},
                                    "hidden": hidden_details[name]}
                             for name, value in candidates.items()},
              "rules": rules, "subsamples": subsamples,
              "gate_hidden_rank_correlation": rank_correlations}
    (output_root / f"fold-{fold:02d}.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    """预定折逐一运行；摘要同时保留候选、分布和门控决定以便人工核查。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folds", nargs="+", type=int, default=list(FOLDS))
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    if (any(fold not in range(11) for fold in options.folds) or
            len(set(options.folds)) != len(options.folds)):
        parser.error("封存折必须位于 0..10 且不能重复")
    options.output_root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    started = time.perf_counter()
    results = [run_fold(fold, options.output_root) for fold in options.folds]
    summary = {"experiment": "c-gate-representativeness", "task": "C",
               "experiment_only": True, "sdk_reference": "1.0.5",
               "folds": options.folds, "candidates": [name for name, *_ in CANDIDATES],
               "subsample_seeds": list(SUBSAMPLE_SEEDS),
               "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "total_seconds": time.perf_counter() - started,
               "results": [{"fold": item["fold"],
                            "parent_hidden_rmse": item["parent_hidden"]["rmse"],
                            "rules": item["rules"],
                            "gate_hidden_rank_correlation": item["gate_hidden_rank_correlation"],
                            "subsamples": item["subsamples"]} for item in results]}
    (options.output_root / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
