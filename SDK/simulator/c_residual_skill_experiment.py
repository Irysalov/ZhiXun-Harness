"""C 任务隔离对照：正常 MLP、五步残差 CNN，分别有无基线经验 skill。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
from scipy.stats import spearmanr

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SDK_ROOT), str(SDK_ROOT / "contest-harness-sdk-1.0.5"),
                str(SDK_ROOT / "submission")]

import simulator.experiments as experiments  # noqa: E402
from simulator.host import baseline_fixture_root  # noqa: E402
from simulator.run import _rows  # noqa: E402


ARMS = ("mlp", "mlp-skill", "residual-5", "residual-5-skill")
EXPERIMENT_ENV = ("ZHIXUN_RELEASE_PROFILE", "ZHIXUN_C_TRAIN_POLICY",
                  "ZHIXUN_C_MAX_EPOCHS",
                  "ZHIXUN_C_ALLOWED_MODEL_TYPE", "ZHIXUN_C_SKILL_FILE",
                  "ZHIXUN_C_CNN_MODE", "ZHIXUN_C_SEQUENCE_LENGTH",
                  "ZHIXUN_C_CNN_INITIALIZATION", "ZHIXUN_STAGED_DECISION",
                  "ZHIXUN_GATE_REVIEW")


def build_baseline_skill(output: Path) -> dict:
    """只读 C 基线训练行，按 FD 提炼标签分布与传感器关联，不保存单行数据。

    Spearman 值是同工况横截面关联，不表示因果或跨任务可迁移结论。
    skill 只供 Qwen 选择实验方向，不能参与梯度训练、归一化或 gate。
    """
    source = baseline_fixture_root("C") / "public" / "train.jsonl"
    by_subset = defaultdict(lambda: {"labels": [], "sensors": [], "engines": set()})
    for row in _rows(source):
        subset, engine = row["id"].split("_train_u", 1)
        group = by_subset[subset.upper()]
        group["labels"].append(float(row["answer"]))
        group["sensors"].append(row["inputs"]["sensors"])
        group["engines"].add(engine.split("_c", 1)[0])
    findings = []
    for subset, group in sorted(by_subset.items()):
        labels = np.asarray(group["labels"], dtype=np.float64)
        sensors = np.asarray(group["sensors"], dtype=np.float64)
        associations = []
        for index in range(sensors.shape[1]):
            if np.std(sensors[:, index]) < 1e-12:
                continue
            coefficient = float(spearmanr(sensors[:, index], labels).statistic)
            if np.isfinite(coefficient):
                associations.append({"sensor_1based": index + 1,
                                     "spearman_rul": round(coefficient, 3)})
        associations.sort(key=lambda item: abs(item["spearman_rul"]), reverse=True)
        findings.append({"subset": subset, "rows": len(labels),
                         "engines": len(group["engines"]),
                         "rul_p10_p50_p90": [round(float(value), 1)
                                             for value in np.quantile(labels, [.1, .5, .9])],
                         "top_sensor_associations": associations[:4]})
    skill = {
        "version": "c-baseline-skill-v1", "use": "advice_only",
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "source_rows": sum(item["rows"] for item in findings),
        "interpretation": "这些是公开基线训练集的历史分布与同工况秩相关，不是新任务分布或因果规律。",
        "findings": findings,
        "decision_guidance": [
            "先核对新批可见工况、设备组和误差；新数据与历史统计不符时，以新批证据为准。",
            "比较父模型小步续训、训练池与归一化调整；传感器相关性只能用于提出假设，不能直接删除输入。",
            "候选必须在本轮独立 gate 上相对父模型改善并通过设备检查，才可上线。",
        ],
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(skill, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output.stat().st_size > 8192:
        raise ValueError("汇总 skill 超出提示预算")
    return skill


def configure_arm(arm: str, skill_path: Path) -> dict[str, str | None]:
    """只设置本进程的实验开关；返回原值以便下一组恢复。"""
    saved = {name: os.environ.get(name) for name in EXPERIMENT_ENV}
    os.environ.pop("ZHIXUN_RELEASE_PROFILE", None)
    os.environ["ZHIXUN_C_TRAIN_POLICY"] = "standard"
    os.environ["ZHIXUN_C_MAX_EPOCHS"] = "300"  # 四组共用的每候选计算预算，不限制候选个数和 gate 晋升。
    os.environ["ZHIXUN_C_ALLOWED_MODEL_TYPE"] = "baseline-mlp"
    os.environ["ZHIXUN_STAGED_DECISION"] = "A"
    os.environ["ZHIXUN_GATE_REVIEW"] = "A"
    if "skill" in arm:
        os.environ["ZHIXUN_C_SKILL_FILE"] = str(skill_path)
    else:
        os.environ.pop("ZHIXUN_C_SKILL_FILE", None)
    if arm.startswith("residual"):
        os.environ["ZHIXUN_C_CNN_MODE"] = "residual"
        os.environ["ZHIXUN_C_SEQUENCE_LENGTH"] = "5"
        os.environ["ZHIXUN_C_CNN_INITIALIZATION"] = "parent"
    else:
        for name in ("ZHIXUN_C_CNN_MODE", "ZHIXUN_C_SEQUENCE_LENGTH",
                     "ZHIXUN_C_CNN_INITIALIZATION"):
            os.environ.pop(name, None)
    return saved


def restore_env(saved: dict[str, str | None]) -> None:
    """每组完成后恢复用户原有环境，避免影响其他任务或提交构建。"""
    for name, value in saved.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value


def concise_result(arm: str, summary: dict) -> dict:
    """提取相同封存折可直接比较的主指标、晋升次数和运行成本。"""
    score = summary["scores"][-1]
    events = summary["events"]
    return {"arm": arm, "baseline_rmse": score["before"]["rmse"],
            "final_rmse": score["after"]["rmse"],
            "completed_candidates": sum(sum("candidate_artifact_id" in trial
                                             for trial in event.get("trial_results", []))
                                        for event in events),
            "promotions": sum(event.get("decision") == "CandidateAccepted" for event in events),
            "model_calls": sum(item["model_calls"] for item in summary["records"]),
            "timing_seconds": summary["timing_seconds"],
            "local_stage_score": summary["local_stage_score"]}


def main() -> None:
    """顺序运行指定对照组；所有组使用完全相同的 C 公开流与整机封存折。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--fold", type=int, choices=range(11), default=6)
    parser.add_argument("--model-action", choices=("PyTRiO", "Rule"), default="PyTRiO")
    parser.add_argument("--output-root", type=Path,
                        default=SDK_ROOT.parents[1] / "_reviews" / "c-residual-skill-20261129")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.model_action == "PyTRiO" and not os.environ.get("PYTRIO_API_KEY"):
        parser.error("真实 4B 对照需要当前进程提供 PYTRIO_API_KEY")
    output_root = args.output_root.resolve()
    skill_path = output_root / "skill" / "c-baseline-train-summary.json"
    skill = build_baseline_skill(skill_path)
    baseline_rows, validation, available, sealed = experiments.load_public(
        "C", args.fold, 20261123, "task-grouped")
    arrivals = experiments.grouped_arrival_batches("C", available, 20261123, args.fold)
    results = []
    for arm in args.arms:
        saved = configure_arm(arm, skill_path)
        try:
            experiments.OUTPUT = output_root / arm
            print(f"C 对照开始：{arm}；标准训练与 gate 晋升；封存整机折 {args.fold:02d}", flush=True)
            summary = experiments._run(
                "C", "benchmark", "uniform", "structure-aware", baseline_rows,
                validation, arrivals, sealed, model_action=args.model_action,
                model_id="Qwen/Qwen3.5-4B" if args.model_action == "PyTRiO" else None,
                score_fold=args.fold, score_seed=20261123, score_split="task-grouped",
                score_group=f"engine-fold-{args.fold:02d}", run_started=time.perf_counter(),
                resume=args.resume)
            results.append(concise_result(arm, summary))
            (output_root / "comparison.json").write_text(
                json.dumps({"fold": args.fold, "model_action": args.model_action,
                            "max_epochs_per_candidate": 300,
                            "skill_source_sha256": skill["source_sha256"],
                            "results": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(f"C 对照完成：{arm}；封存 RMSE {results[-1]['final_rmse']:.3f}", flush=True)
        finally:
            restore_env(saved)


if __name__ == "__main__":
    main()
