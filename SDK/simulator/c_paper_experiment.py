"""用整机封存和真实 4B 方案测试两种 C-MAPSS 论文网络。"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

from simulator.c_paper_networks import (causal_windows, fit_preprocessing,  # noqa: E402
                                        load_checkpoint, new_network, predict_rows as predict_paper,
                                        save_checkpoint, transform_features)
from simulator.experiments import grouped_arrival_batches, load_public  # noqa: E402
from simulator.host import SimulatedPlatform  # noqa: E402
from zhixun_sdk.data_roles import _engine_id, assign_structured_roles  # noqa: E402
from zhixun_sdk.improver import _audit_text, _parse_reply  # noqa: E402
from zhixun_sdk.industrial import predict_rows as predict_baseline  # noqa: E402
from zhixun_sdk.monitoring import metrics  # noqa: E402
from zhixun_sdk.verifier import group_guard, local_gate  # noqa: E402


MODEL_ID = "Qwen/Qwen3.5-4B"


def _digest(path: Path) -> str:
    """记录本轮使用的父检查点真实内容摘要。"""
    return "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()


def _outputs(checkpoint: Path, model_kind: str, rows: list[dict]) -> list[dict]:
    """按父检查点类型调用原 MLP 或编号假设下的论文网络。"""
    if model_kind == "baseline":
        return predict_baseline("C", checkpoint, rows)
    network, metadata = load_checkpoint(checkpoint)
    return predict_paper(network, metadata, rows)


def _score(rows: list[dict], outputs: list[dict]) -> dict:
    """对公开 gate 或末轮封存计算原始逐行 RUL 误差。"""
    return metrics(rows, outputs, "C", [])


def _plan_from_4b(architecture: str, round_index: int, context: dict) -> tuple[dict, dict]:
    """通过现有模拟宿主的 PyTRiO 传输请求 4B，保存真实调用号与回复。"""
    if not os.environ.get("PYTRIO_API_KEY"):
        raise ValueError("真实 4B 实验需要当前进程的 PYTRIO_API_KEY 环境变量")
    system = (
        "你正在做 C 发动机逐行剩余寿命预测的本地论文网络对照。"
        "本轮只能使用已经下发且标为训练角色的带标签发动机。"
        "输出一个 JSON 对象，字段为 action、reason；训练时还需 epochs、learning_rate、batch_size。"
        "action 为 Train 或 NoTrain。epochs 为 1..80 的整数，learning_rate 为 0.00005..0.005，"
        "batch_size 从 64、128、256、512 中选。第一轮应训练一次以建立论文网络候选。"
        "其余轮根据新训练行、父模型更新前误差和上轮结论自行决定。"
        "训练池固定为截至本轮所有合法训练行，开发 gate 不进入训练池，也不向你提供 gate 标签或分数。"
        "每个候选经独立 gate 判断是否替换父模型；隐藏发动机完全不可见。"
        "不得生成代码、命令、路径或修改只读文件。")
    frame = {"type": "model_request", "id": round_index,
             "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(context, ensure_ascii=False)}],
             "temperature": 0, "max_tokens": 512, "enable_thinking": False}
    start = {"prompt": "C 发动机剩余寿命回归；4 核 CPU、8 GiB、无 GPU。"
                       "本地假设预测时可取得发动机与循环编号；原始 RUL 是每行评分目标。",
             "run_id": "c-paper-id-assumption", "dataset_key": "C",
             "round_index": round_index, "stage_id": "local-exploration",
             "prompt_version": "c-paper-v1",
             "task_contract": {"task": "regression", "metric": "rmse", "target_unit": "cycles"}}
    transport = SimpleNamespace(model_name=MODEL_ID)  # 复用模拟宿主的已测模型传输实现。
    response = SimulatedPlatform._pytrio_response(transport, frame, start)
    message = response["response"]["choices"][0]["message"].get("content")
    if not isinstance(message, str) or not message.strip():
        raise ValueError("PyTRiO 4B 没有返回方案正文，请检查调用参数与 token 上限")
    raw = _audit_text(message)  # 模型原文留档，防止意外回显本机密钥。
    try:
        plan = _parse_reply(message)
        if set(plan) - {"action", "reason", "epochs", "learning_rate", "batch_size"}:
            raise ValueError("方案含不支持字段")
        if plan.get("action") not in ("Train", "NoTrain") or not isinstance(plan.get("reason"), str):
            raise ValueError("缺少合法动作或理由")
        if plan["action"] == "Train":
            if (type(plan.get("epochs")) is not int or not 1 <= plan["epochs"] <= 80 or
                    type(plan.get("batch_size")) is not int or plan["batch_size"] not in (64, 128, 256, 512) or
                    isinstance(plan.get("learning_rate"), bool) or
                    not isinstance(plan.get("learning_rate"), (int, float)) or
                    not math.isfinite(plan["learning_rate"]) or
                    not .00005 <= plan["learning_rate"] <= .005):
                raise ValueError("训练参数超出本地 CPU 实验范围")
    except (ValueError, TypeError, json.JSONDecodeError) as error:
        plan = {"action": "NoTrain", "reason": f"4B 方案格式未通过校验：{error}"}
    trace = {"model_id": MODEL_ID, "call_id": response["call_id"],
             "raw_reply": raw, "usage": response["response"].get("usage"),
             "validated_plan": plan}
    return plan, trace


def _train_candidate(architecture: str, training_rows: list[dict], plan: dict,
                     parent_checkpoint: Path, parent_kind: str, output: Path) -> dict:
    """同父训练论文网络；新架构随机初始化，已采纳论文权重才继续训练。"""
    started = time.perf_counter()
    if parent_kind == "paper":
        network, inherited = load_checkpoint(parent_checkpoint)
        if inherited["architecture"] != architecture:
            raise ValueError("论文网络父检查点结构不一致")
        preprocessing = inherited["preprocessing"]
        target_mean, target_scale = inherited["target_mean"], inherited["target_scale"]
    else:
        network = new_network(architecture)
        preprocessing = fit_preprocessing(training_rows, architecture)
        labels = np.asarray([row["answer"] for row in training_rows], dtype=np.float64)
        target_mean, target_scale = float(labels.mean()), float(max(labels.std(), 1))
    values = transform_features(training_rows, architecture, preprocessing)
    windows, full = causal_windows(training_rows, values)
    if full.sum() < 64:
        raise ValueError("不足 64 个具备完整 30 循环历史的合法训练行")
    inputs = torch.from_numpy(windows[full])
    targets = torch.from_numpy(((np.asarray([row["answer"] for row in training_rows])[full] -
                                 target_mean) / target_scale).astype(np.float32))
    network.train()
    optimizer = torch.optim.Adam(network.parameters(), lr=plan["learning_rate"],
                                 weight_decay=1e-5 if architecture == "blstm" else 0)
    losses = []  # 每个 epoch 的标准化标签 MSE；gate 不用于训练终止。
    for epoch in range(plan["epochs"]):
        ordering = torch.randperm(len(inputs), generator=torch.Generator().manual_seed(42 + epoch))
        total_loss = 0.0
        for batch_indices in ordering.split(plan["batch_size"]):
            optimizer.zero_grad(set_to_none=True)
            prediction = network(inputs[batch_indices])
            loss = torch.nn.functional.mse_loss(prediction, targets[batch_indices])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(network.parameters(), 5)
            optimizer.step()
            total_loss += float(loss.detach()) * len(batch_indices)
        losses.append(total_loss / len(inputs))
    metadata = {"format": "zhixun.c-paper-id-assumption.v1", "architecture": architecture,
                "seed": 42, "window_length": 30, "preprocessing": preprocessing,
                "target_mean": target_mean, "target_scale": target_scale,
                "parent_checkpoint_sha256": _digest(parent_checkpoint),
                "parent_weights_reused": parent_kind == "paper",
                "total_epochs": (inherited["total_epochs"] if parent_kind == "paper" else 0) +
                                plan["epochs"]}
    save_checkpoint(output, network, metadata)
    return {"training_seconds": time.perf_counter() - started,
            "training_rows": len(training_rows), "complete_window_rows": int(full.sum()),
            "first_loss": losses[0], "last_loss": losses[-1],
            "checkpoint_sha256": _digest(output), "metadata": metadata}


def run(architecture: str, fold: int, output_root: Path, *, rounds: int,
        model_action: str, fixed_epochs: int) -> dict:
    """按十批累计到达运行候选训练和 gate；末轮才读取封存标签评分。"""
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    if output_root.exists():
        raise FileExistsError(f"实验目录已存在：{output_root}")
    output_root.mkdir(parents=True)
    _, _, available, hidden = load_public("C", fold, 20261123, "task-grouped")
    arrivals = grouped_arrival_batches("C", available, 20261123, fold)
    hidden_devices = {row["id"].rsplit("_c", 1)[0] for row in hidden}
    baseline = (SDK_ROOT / "simulator/fixtures/cpu-c-guide-20261110-v1/"
                "checkpoint.npz")
    if not baseline.is_file():
        from simulator.host import baseline_fixture_root
        baseline = baseline_fixture_root("C") / "checkpoint.npz"
    active_path, active_kind = baseline, "baseline"  # 只有 gate 采纳后才切换。
    roles = {}  # 首次到达时按整机分配 train/gate，累计重发不改变角色。
    engine_roles = {}  # 各 FD 的历史整机留出数量供下一批平衡使用。
    history = []  # 只含本地公开证据和 Qwen 回复，不含封存标签。
    started = time.perf_counter()
    for round_index, batch in enumerate(arrivals[:rounds], 1):
        assigned = assign_structured_roles("C", batch, prior_engine_roles=engine_roles)
        if assigned is None:
            raise ValueError("本地 C 数据 ID 无法识别发动机")
        for row in batch:
            identity = row["id"]
            device = _engine_id(identity)
            if device in engine_roles and engine_roles[device] != assigned[identity]:
                raise ValueError("同一发动机跨轮改变角色")
            roles[identity] = assigned[identity]
            engine_roles[device] = assigned[identity]
        disclosed = [row for delivered in arrivals[:round_index] for row in delivered]
        training_rows = [row for row in disclosed if roles[row["id"]] == "train"]
        gate_rows = [row for row in disclosed if roles[row["id"]] == "gate"]
        new_training_rows = [row for row in batch if roles[row["id"]] == "train"]
        if not gate_rows or not new_training_rows or hidden_devices & set(engine_roles):
            raise ValueError("本轮缺少合法训练/gate 行，或封存发动机混入")
        # 先用全部已见训练角色行构造同机历史，再只对本轮新行计算更新前误差。
        visible_outputs = _outputs(active_path, active_kind, training_rows)
        output_by_id = {row["id"]: value for row, value in zip(training_rows, visible_outputs)}
        parent_monitor = _score(new_training_rows,
                                [output_by_id[row["id"]] for row in new_training_rows])
        context = {"round": round_index, "architecture": architecture,
                   "paper_window_length": 30, "visible_train_rows": len(training_rows),
                   "new_train_rows": len(new_training_rows), "visible_gate_rows": len(gate_rows),
                   "parent_monitor_rmse": round(parent_monitor["rmse"], 3),
                   "parent_kind": active_kind,
                   "previous_decision": history[-1]["decision"] if history else None}
        if model_action == "4b":
            plan, trace = _plan_from_4b(architecture, round_index, context)
        else:
            plan = {"action": "Train", "reason": "本地接口冒烟测试",
                    "epochs": fixed_epochs, "learning_rate": .001, "batch_size": 256}
            trace = None
        event = {"round": round_index, "new_rows": len(batch),
                 "training_rows": len(training_rows), "gate_rows": len(gate_rows),
                 "parent_sha256": _digest(active_path), "parent_monitor": parent_monitor,
                 "plan": plan, "model_trace": trace}
        if plan["action"] == "Train":
            candidate = output_root / f"round-{round_index:02d}" / "candidate" / "checkpoint.npz"
            report = _train_candidate(architecture, training_rows, plan, active_path,
                                      active_kind, candidate)
            parent_gate = _outputs(active_path, active_kind, gate_rows)
            candidate_gate = _outputs(candidate, "paper", gate_rows)
            gate = local_gate("C", gate_rows, parent_gate, candidate_gate, [], report, None)
            groups = group_guard("C", gate_rows, parent_gate, candidate_gate)
            accepted = gate["accepted"] and groups["accepted"]
            event.update(candidate_report={key: value for key, value in report.items()
                                           if key != "metadata"},
                         gate=gate, group_gate=groups,
                         decision="CandidateAccepted" if accepted else "KeepParent")
            if accepted:
                active_path, active_kind = candidate, "paper"
        else:
            event["decision"] = "NoTrain"
        history.append(event)
        (output_root / "progress.json").write_text(json.dumps(
            {"architecture": architecture, "fold": fold, "events": history},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"C {architecture} {model_action}: {round_index}/{rounds} "
              f"{event['decision']}", flush=True)
    optimization_seconds = time.perf_counter() - started
    scoring_started = time.perf_counter()
    baseline_hidden = _score(hidden, _outputs(baseline, "baseline", hidden))
    final_hidden = _score(hidden, _outputs(active_path, active_kind, hidden))
    summary = {"architecture": architecture, "fold": fold, "rounds": rounds,
               "model_action": model_action, "model_id": MODEL_ID if model_action == "4b" else None,
               "known_engine_id_assumption": True, "official_prediction_compatible": False,
               "source_parent_sha256": _digest(baseline),
               "paper_deviations": ["逐行评测原始 RUL，不把早期标签截断",
                                    "CNN 从 FD001 的 14 传感器结构扩展到全部 FD",
                                    "训练使用标准化 RUL 的 MSE，避免 gate 参与早停"],
               "hidden_rows": len(hidden), "baseline_hidden": baseline_hidden,
               "final_hidden": final_hidden, "final_kind": active_kind,
               "accepted_rounds": [event["round"] for event in history
                                   if event["decision"] == "CandidateAccepted"],
               "events": history, "optimization_seconds": optimization_seconds,
               "scoring_seconds": time.perf_counter() - scoring_started}
    (output_root / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    return summary


def main() -> None:
    """读取本地实验参数；结果仅写 simulator/runs 或显式指定的目录。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--architecture", choices=("cnn", "blstm"), required=True)
    parser.add_argument("--fold", type=int, default=6, choices=range(11))
    parser.add_argument("--rounds", type=int, default=10, choices=range(1, 11))
    parser.add_argument("--model-action", choices=("4b", "fixed"), default="4b")
    parser.add_argument("--fixed-epochs", type=int, default=2)
    parser.add_argument("--output-root", type=Path, required=True)
    options = parser.parse_args()
    result = run(options.architecture, options.fold, options.output_root,
                 rounds=options.rounds, model_action=options.model_action,
                 fixed_epochs=options.fixed_epochs)
    print(json.dumps({"architecture": result["architecture"],
                      "baseline_hidden": result["baseline_hidden"],
                      "final_hidden": result["final_hidden"],
                      "accepted_rounds": result["accepted_rounds"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
