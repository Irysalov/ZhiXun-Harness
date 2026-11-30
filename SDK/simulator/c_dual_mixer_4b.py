"""四组 C 网络/损失配置的十轮 4B 自主决策对照，仅供本地模拟。"""

from __future__ import annotations

import argparse
from copy import deepcopy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import numpy as np
import torch

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.5"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.c_dual_mixer import DualMixer, ParentMLP, WarmStartedDualMixer, raw_features, save_experimental_checkpoint  # noqa: E402
from simulator.c_dual_mixer_experiment import ARMS, fit_arm, predict_candidate, training_arrays  # noqa: E402
from simulator.c_paper_networks import WINDOW_LENGTH, fit_preprocessing  # noqa: E402
from simulator.experiments import grouped_arrival_batches, load_public  # noqa: E402
from simulator.host import SimulatedPlatform, baseline_fixture_root  # noqa: E402
from zhixun_sdk.data_roles import _engine_id, assign_structured_roles  # noqa: E402
from zhixun_sdk.improver import _audit_text, _parse_reply  # noqa: E402
from zhixun_sdk.industrial import load_model, original_modules, predict_rows as predict_baseline  # noqa: E402
from zhixun_sdk.monitoring import metrics  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402


MODEL_ID = "Qwen/Qwen3.5-4B"
WARM_ARMS = (("warm-dual-mixer-mse", "warm", False),
             ("warm-dual-mixer-fsgri", "warm", True))


def request_plan(arm_name: str, round_index: int, context: dict) -> tuple[dict, dict]:
    """向模拟平台的真实 PyTRiO 通道请求本轮方案，并保留原文和调用号。"""
    # 最大轮数对四组一致；FSGRI 的负例计算更贵，仍让模型自行权衡是否训练。
    system_prompt = (
        "你是工业发动机剩余寿命训练师。输入是按时间累计下发的新数据，目标是降低原始循环数 RMSE。"
        "当前实验配置为 " + arm_name + "。MLP 使用父检查点单行特征；纯 Dual-Mixer 使用过去30点因果窗口。"
        "warm-dual-mixer 保留父 MLP 全部权重，新增零输出时间分支，迁移时预测与父模型相同。"
        "FSGRI 是同机远距离负例与加噪正例的对比损失，比 MSE 显著耗时。"
        "四核 CPU、8GiB、无 GPU；每批只允许一个候选，候选不通过独立 gate 则保留父模型。"
        "只能使用截至本轮已下发且分为训练角色的样本；不能接触隐藏设备或修改只读文件。"
        "gate 分数不反馈给你。请依据本轮新增训练行、父模型在新行的更新前误差、已完成训练的结果，"
        "决定是否训练。输出单个 JSON 对象，字段 action、reason；Train 时还须给出 "
        "epochs(1..12)、learning_rate(0.00005..0.005)、batch_size(64/128/256/512)。"
        "第1轮可训练建立候选，后续依证据决定；不得生成命令或代码。"
    )
    frame = {"type": "model_request", "id": round_index,
             "messages": [{"role": "system", "content": system_prompt},
                          {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
             "temperature": 0, "max_tokens": 512, "enable_thinking": False}
    start = {"prompt": "C 发动机剩余寿命回归；本地公开数据累计下发，隐藏整机只在十轮后评分。",
             "run_id": "c-dual-mixer-four-arm", "dataset_key": "C",
             "round_index": round_index, "stage_id": arm_name,
             "prompt_version": "c-four-arm-v1",
             "task_contract": {"task": "regression", "metric": "rmse", "target_unit": "cycles"}}
    transport = SimpleNamespace(model_name=MODEL_ID)
    response = SimulatedPlatform._pytrio_response(transport, frame, start)
    content = response["response"]["choices"][0]["message"].get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("PyTRiO 4B 未返回方案正文")
    trace = {"model_id": MODEL_ID, "call_id": response["call_id"],
             "raw_reply": _audit_text(content), "usage": response["response"].get("usage")}
    try:
        plan = _parse_reply(content)
        if (set(plan) - {"action", "reason", "epochs", "learning_rate", "batch_size"} or
                plan.get("action") not in ("Train", "NoTrain") or
                not isinstance(plan.get("reason"), str)):
            raise ValueError("方案字段非法")
        if plan["action"] == "Train":
            if (type(plan.get("epochs")) is not int or not 1 <= plan["epochs"] <= 12 or
                    type(plan.get("batch_size")) is not int or
                    plan["batch_size"] not in (64, 128, 256, 512) or
                    type(plan.get("learning_rate")) not in (int, float) or
                    not .00005 <= plan["learning_rate"] <= .005):
                raise ValueError("训练参数超出四组共用的 CPU 实验范围")
    except (TypeError, ValueError) as error:
        plan = {"action": "NoTrain", "reason": f"方案格式校验失败：{error}"}
    trace["validated_plan"] = plan
    return plan, trace


def predict_active(active: dict, rows: list[dict], parent, continuity: dict) -> list[dict]:
    """用当前活跃模型匿名逐行预测；保留父模型时调用赛事原始预测器。"""
    if active["network"] is None:
        return predict_baseline("C", active["checkpoint"], rows)
    return predict_candidate(active["network"], active["architecture"], rows,
                             parent, active["scaler"], active["target_mean"],
                             active["target_scale"], anonymous=True, continuity=continuity)


def run_arm(name: str, architecture: str, use_fsgri: bool, fold: int,
            arrivals: list[list[dict]], hidden: list[dict], output_root: Path) -> dict:
    """独立完成十批接收、4B 决策、训练、gate 和最终整机评分。"""
    parent_path = baseline_fixture_root("C") / "checkpoint.npz"
    parent = load_model("C", str(parent_path))
    active = {"network": None, "checkpoint": parent_path, "architecture": architecture,
              "scaler": None, "target_mean": None, "target_scale": None}
    device_roles = {}  # 首次到达的发动机固定为训练或 gate，累计重发不改角色。
    disclosed = []  # 截至本轮真正下发的公开行；隐藏行始终不进入此列表。
    events = []  # 逐轮保存 Qwen 原文、训练报告及采纳决定。
    started = time.perf_counter()
    for round_index, batch in enumerate(arrivals, 1):
        roles = assign_structured_roles("C", batch, prior_engine_roles=device_roles)
        if roles is None:
            raise ValueError("公开数据缺少可识别的发动机编号")
        for row in batch:
            device = _engine_id(row["id"])
            if device in device_roles and device_roles[device] != roles[row["id"]]:
                raise ValueError("同一发动机跨轮改变数据用途")
            device_roles[device] = roles[row["id"]]
        disclosed.extend(batch)
        train_rows = [row for row in disclosed if device_roles[_engine_id(row["id"])] == "train"]
        gate_rows = [row for row in disclosed if device_roles[_engine_id(row["id"])] == "gate"]
        new_train = [row for row in batch if device_roles[_engine_id(row["id"])] == "train"]
        if not train_rows or not gate_rows or not new_train:
            raise ValueError("本轮训练、gate 或新增训练行为空")
        raw = raw_features(train_rows)
        scale = raw.std(axis=0)
        scale[scale < 1e-12] = 1
        _, source_data = original_modules("C")
        threshold, threshold_report = source_data.continuity_threshold(
            [row["id"] for row in train_rows], raw, scale)
        continuity = {"scale": scale, "threshold": threshold}
        monitor_outputs = predict_active(active, train_rows, parent, continuity)
        by_id = {row["id"]: result for row, result in zip(train_rows, monitor_outputs)}
        monitor = metrics(new_train, [by_id[row["id"]] for row in new_train], "C", [])
        # 只把非 gate 的训练证据回流给 4B；拒绝原因不包含 gate 标签与分数。
        prior = [{"round": item["round"], "action": item["plan"]["action"],
                  "decision": item["decision"],
                  "training_loss": (item.get("training") or {}).get("last_loss")}
                 for item in events[-3:]]
        context = {"round": round_index, "configuration": name,
                   "new_rows": len(batch), "new_train_rows": len(new_train),
                   "cumulative_train_rows": len(train_rows),
                   "cumulative_gate_rows": len(gate_rows),
                   "parent_updated_before": active["network"] is not None,
                   "parent_new_batch_rmse": round(monitor["rmse"], 3),
                   "recent_public_training_history": prior,
                   "prediction_protocol": "匿名逐行；Dual-Mixer 仅有当前及已识别的因果历史"}
        plan, trace = request_plan(name, round_index, context)
        event = {"round": round_index, "new_rows": len(batch),
                 "train_rows": len(train_rows), "gate_rows": len(gate_rows),
                 "monitor": monitor, "plan": plan, "model_trace": trace,
                 "continuity": threshold_report}
        if plan["action"] == "Train":
            try:
                scaler = active["scaler"] if active["network"] is not None and architecture in ("mixer", "warm") else fit_preprocessing(train_rows, "cnn")
                arrays, audit = training_arrays(train_rows, parent, scaler)
                if architecture == "warm":
                    parent_values = arrays["mlp"]
                    repeated_parent = parent_values[:, None, :].expand(-1, WINDOW_LENGTH, -1)
                    arrays["warm"] = torch.cat((arrays["mixer"], repeated_parent), dim=2)
                torch.manual_seed(42)
                network = (deepcopy(active["network"]) if active["network"] is not None else
                           ParentMLP(parent) if architecture == "mlp" else
                           WarmStartedDualMixer(parent) if architecture == "warm" else DualMixer())
                labels = arrays["labels"].numpy()
                target_mean = (active["target_mean"] if active["network"] is not None else
                               parent.meta["target_mean"] if architecture in ("mlp", "warm") else float(labels.mean()))
                target_scale = (active["target_scale"] if active["network"] is not None else
                                parent.meta["target_scale"] if architecture in ("mlp", "warm") else float(max(labels.std(), 1)))
                training = fit_arm(network, architecture, use_fsgri, arrays, target_mean,
                                   target_scale, epochs=plan["epochs"],
                                   batch_size=plan["batch_size"],
                                   learning_rate=plan["learning_rate"])
                checkpoint = output_root / name / f"round-{round_index:02d}" / "checkpoint.npz"
                checkpoint_sha = save_experimental_checkpoint(checkpoint, network,
                    {"architecture": architecture, "fsgri": use_fsgri, "fold": fold,
                     "parent_checkpoint": str(active["checkpoint"]),
                     "parent_weights_reused": architecture in ("mlp", "warm") or active["network"] is not None,
                     "target_mean": target_mean, "target_scale": target_scale,
                     "train_rows": len(train_rows), "scaler": scaler})
                candidate = {"network": network, "checkpoint": checkpoint,
                             "architecture": architecture, "scaler": scaler,
                             "target_mean": target_mean, "target_scale": target_scale}
                parent_gate = predict_active(active, gate_rows, parent, continuity)
                candidate_gate = predict_active(candidate, gate_rows, parent, continuity)
                gate = local_gate("C", gate_rows, parent_gate, candidate_gate, [], training, None)
                groups = group_guard("C", gate_rows, parent_gate, candidate_gate)
                accepted = bool(gate["accepted"] and groups["accepted"])
                event.update(training={**training, **audit, "checkpoint_sha256": checkpoint_sha},
                             gate=gate, group_gate=groups,
                             decision="CandidateAccepted" if accepted else "KeepParent")
                if accepted:
                    active = candidate
            except Exception as error:
                event.update(decision="TrainingFailed", error=f"{type(error).__name__}: {error}")
        else:
            event["decision"] = "NoTrain"
        events.append(event)
        progress = {"arm": name, "fold": fold, "events": events}
        (output_root / name / "progress.json").parent.mkdir(parents=True, exist_ok=True)
        (output_root / name / "progress.json").write_text(
            json.dumps(progress, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"{name}: {round_index}/10 {event['decision']}", flush=True)
    optimization_seconds = time.perf_counter() - started
    scoring_started = time.perf_counter()
    hidden_prediction = predict_active(active, hidden, parent, continuity)
    hidden_score = metrics(hidden, hidden_prediction, "C", [])
    summary = {"arm": name, "fold": fold, "model_id": MODEL_ID,
               "rounds": 10, "events": events, "hidden_rows": len(hidden),
               "final_hidden": hidden_score,
               "selected_checkpoint": str(active["checkpoint"]),
               "accepted_rounds": [item["round"] for item in events
                                   if item["decision"] == "CandidateAccepted"],
               "optimization_seconds": optimization_seconds,
               "scoring_seconds": time.perf_counter() - scoring_started}
    (output_root / name / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    """按同一封存折顺序运行指定组；每组实际请求十次 4B 方案。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=8, choices=range(11))
    parser.add_argument("--arm", choices=[item[0] for item in ARMS + WARM_ARMS], required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    if not os.environ.get("PYTRIO_API_KEY"):
        parser.error("当前进程未设置 PYTRIO_API_KEY")
    if (options.output_root / options.arm).exists():
        parser.error("本组实验目录已存在")
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    _, _, visible, hidden = load_public("C", options.fold, 20261123, "task-grouped")
    arrivals = grouped_arrival_batches("C", visible, 20261123, options.fold)
    if len(arrivals) != 10:
        raise ValueError("公开流未划为十批")
    hidden_devices = {_engine_id(row["id"]) for row in hidden}
    if hidden_devices & {_engine_id(row["id"]) for row in visible}:
        raise ValueError("整机封存与下发数据重叠")
    arm = next(item for item in ARMS + WARM_ARMS if item[0] == options.arm)
    result = run_arm(*arm, options.fold, arrivals, hidden, options.output_root)
    print(json.dumps({"arm": options.arm, "accepted_rounds": result["accepted_rounds"],
                      "hidden_rmse": result["final_hidden"]["rmse"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
