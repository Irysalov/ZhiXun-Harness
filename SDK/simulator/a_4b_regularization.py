"""在官方 SDK 模拟交互中比较 A 任务的正则化、回放与归一化方案。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from unittest.mock import patch


# 实验入口归模拟器管理；仅 SDK/submission 会进入正式提交镜像。
SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator import experiments  # noqa: E402
from simulator.host import verify_local_sources  # noqa: E402
from zhixun_sdk import improver  # noqa: E402


def run(arm: str, output_root: Path) -> dict:
    """固定唯一实验因素，再交给原模拟平台完整处理十轮和封存评分。"""
    verify_local_sources(SDK_ROOT)
    # 7 对应原始 A 的 batch 10，整批只由模拟宿主在十轮结束后评分。
    score_fold = 7
    score_seed = 20261123
    groups = experiments.score_group_names(
        "A", experiments._rows(experiments.STREAM / "A" / "round-10.jsonl"))
    if groups[score_fold] != "batch:10":
        raise ValueError("A 的封存组编号发生变化")
    baseline_rows, validation_rows, available_rows, hidden_rows = experiments.load_public(
        "A", score_fold, score_seed, "task-grouped")
    arrivals = experiments.grouped_arrival_batches("A", available_rows, score_seed, score_fold)
    if len(arrivals) != 10 or not all(arrivals):
        raise ValueError("公开 A 数据未能组成十个非空到达批次")

    # 保留原函数引用；只在本次进程的十轮期间替换提示上下文与方案校验返回值。
    original_context = improver.build_context
    original_validate = improver.validate_plan
    fixed_strength = 0.3 if arm == "parent-kl" else 0.0
    fixed_method = "kl" if arm == "parent-kl" else "none"
    fixed_blend = (0.5 if arm == "normalization-half" else 0.0
                   if arm == "class-balanced" else None)
    balanced_sampling = arm == "class-balanced"  # 训练文件保留真实 ID，内存抽样使各类贡献接近等量。

    def experiment_context(*args, **kwargs):
        """告诉 4B 当前固定的实验条件，其他训练决策仍由模型提出。"""
        context = original_context(*args, **kwargs)
        context["plan_options"]["regularization"] = (
            f"本次 A 对照实验固定为 {fixed_method}；Train 时请填写这一值。")
        context["plan_options"]["regularization_strength"] = (
            f"本次 A 对照实验固定为 {fixed_strength:g}；Train 时请填写这一值。")
        if arm in ("class-balanced", "normalization-half"):
            context["plan_options"]["normalization_blend"] = (
                f"本次对照固定为 {fixed_blend:g}；仅用合法训练池拟合统计量。")
            context["plan_options"]["next_train_fraction"] = (
                "本次对照固定为 0.7；下一批新行仍按 70% 训练、30% gate 分配，不调整比例。")
            context["fixed_training_treatment"] = (
                "每个 epoch 在内存中从训练池各个已出现的类别等量抽样；"
                "训练文件和样本 ID 不复制，缺失类别不会补造。"
                if balanced_sampling else
                "每次候选用合法训练池的均值和方差与父统计量各占一半；"
                "同时换算父模型权重，gate 不参与归一化拟合。")
        context["decision_requirements"].append(
            "本次固定条件见方案选项；是否训练、训练池、学习率、轮数及批大小由你根据证据决定。")
        return context

    def experiment_validate(proposed_plan, round_evidence, task_config):
        """先用正式校验器检查模型方案，再锁定本次对照的有效正则化参数。"""
        validated = original_validate(proposed_plan, round_evidence, task_config)
        if validated["action"] == "Train":
            validated["regularization"] = fixed_method
            validated["regularization_strength"] = fixed_strength
            if arm in ("class-balanced", "normalization-half"):
                validated["normalization_blend"] = fixed_blend
        if arm in ("class-balanced", "normalization-half"):
            validated.pop("next_train_fraction", None)  # 数据角色与先前两组保持同一 70/30 划分。
        return validated

    # 每组输出根目录互不覆盖；protocol 和 summary 均由原十轮实验驱动生成。
    experiments.OUTPUT = (output_root / arm).resolve()
    with patch.dict(os.environ, {"ZHIXUN_A_CLASS_BALANCED_SAMPLING":
                                      "1" if balanced_sampling else "0"}), patch.object(
            improver, "build_context", experiment_context), patch.object(
            improver, "validate_plan", experiment_validate):
        result = experiments._run(
            "A", "benchmark", "uniform", "stable-three-way", baseline_rows,
            validation_rows, arrivals, hidden_rows, model_action="PyTRiO",
            model_id="Qwen/Qwen3.5-4B", score_fold=score_fold,
            score_seed=score_seed, score_split="task-grouped",
            score_group=groups[score_fold])
    result["experimental_regularization"] = {
        "method": fixed_method, "strength": fixed_strength}
    result["experimental_treatment"] = {
        "class_balanced_sampling": balanced_sampling, "normalization_blend": fixed_blend}
    summary_path = (experiments.OUTPUT / "benchmark" / "task-grouped" / "A" /
                    "holdout-batch-10" / "uniform" / "stable-three-way" / "summary.json")
    summary_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


def main() -> None:
    """读取实验组与产物目录，启动一次真实 PyTRiO 4B 对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("none", "parent-kl", "class-balanced",
                                          "normalization-half"), required=True)
    parser.add_argument("--output-root", type=Path,
                        default=SDK_ROOT / "simulator/runs/a-4b-regularization-v1")
    args = parser.parse_args()
    result = run(args.arm, args.output_root)
    print(json.dumps({"arm": args.arm, "scores": result["scores"],
                      "timing_seconds": result.get("timing_seconds")},
                     ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
