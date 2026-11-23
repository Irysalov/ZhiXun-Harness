"""将单轮真实训练与决策写入 SwanLab 离线实验，不参与模型选择。"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys


PROJECT_NAME = "zhixun-harness"
TRACKING_TIMEOUT_SECONDS = 20


def _redact(value):
    """移除当前进程中的 PyTRiO 密钥，避免实验记录泄露凭据。"""
    secret = os.environ.get("PYTRIO_API_KEY")
    if isinstance(value, str):
        return value.replace(secret, "[已隐藏密钥]") if secret else value
    if isinstance(value, dict):
        return {key: _redact(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_redact(item) for item in value]
    return value


def _training_files(work_dir: Path) -> list[dict]:
    """逐候选读取原训练器报告和每个 epoch 的指标，保留失败前已完成的尝试。"""
    trials = []
    for candidate_dir in sorted(work_dir.glob("trial-*/candidate")):
        report_path = candidate_dir / "training.json"
        history_path = candidate_dir / "history.jsonl"
        if not report_path.is_file():
            continue
        trials.append({"trial": candidate_dir.parent.name,
                       "report": json.loads(report_path.read_text(encoding="utf-8")),
                       "epochs": [json.loads(line) for line in history_path.read_text(encoding="utf-8").splitlines()
                                  if line.strip()] if history_path.is_file() else []})
    return trials


def build_round_record(rnd, work_dir: Path, decision, round_evidence: dict | None) -> dict:
    """汇总本轮可公开的证据、真实训练报告和最终决定，不复制样本或模型原文。"""
    training_trials = _training_files(work_dir)
    latest_training = training_trials[-1] if training_trials else {"report": None, "epochs": []}
    evidence = round_evidence or {}  # 只保留概括性证据，不把输入样本送到公开实验平台。
    plan_trace = decision.plan_trace or {}  # 原始模型回复仍由现有审计状态保管。
    gate = decision.gate_record or {}
    plan_requests = plan_trace.get("plan_requests", [])
    first_request = plan_requests[0] if plan_requests else {}
    record = {
        "format": "zhixun-swanlab-round-v1",
        "run_id": rnd.frame.get("run_id"), "task": rnd.dataset_key,
        "round": rnd.round_index, "stage_id": rnd.stage_id,
        "model_name": rnd.model_name,
        "parent_checkpoint_sha256": decision.event["parent_sha256"],
        "selected_artifact_id": decision.selected_artifact_id,
        "selected_checkpoint_sha256": decision.selected_checkpoint_sha,
        "model_call_ids": list(rnd.call_ids),
        "strategy_version": first_request.get("strategy_version"),
        "prompt_sha256": first_request.get("prompt_sha256"),
        "context_sha256": first_request.get("context_sha256"),
        "plan_attempts": [{key: attempt.get(key) for key in
                           ("purpose", "call_id", "validation", "error")}
                          for request in plan_requests for attempt in request.get("attempts", [])],
        "plan": decision.plan,
        "monitoring": {key: evidence.get(key) for key in
                       ("new_rows", "supervised_rows", "reference_rows", "current_metric",
                        "reference_metric", "supervised", "input_ks", "analysis_tools", "data_roles")},
        "training": latest_training,
        "training_trials": training_trials,
        "trials": decision.event.get("trial_results", []),
        "gate": {"trials": gate.get("trials", []),
                 "selected_artifact_id": gate.get("selected_artifact_id")},
        "experience_analysis": decision.event.get("analysis"),
        "decision": {"result": "Promote" if decision.training_sample_ids is not None else "Keep",
                     "reason": decision.reason},
    }
    return _redact(record)


def record_round(rnd, work_dir: Path, decision, round_evidence: dict | None) -> dict:
    """写入本轮审计 JSON 并限时调用 SwanLab；返回可放入继承状态的小回执。"""
    record_path = work_dir / "round_experiment.json"
    result_path = work_dir / "swanlab_result.json"
    record_path.write_text(json.dumps(build_round_record(rnd, work_dir, decision, round_evidence),
                                      ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                           encoding="utf-8")
    receipt = {"round": rnd.round_index, "record_sha256":
               "sha256:" + hashlib.sha256(record_path.read_bytes()).hexdigest()}
    tracker_env = os.environ.copy()  # Windows 默认控制台可能是 GBK，SwanLab 提示信息需用 UTF-8。
    tracker_env.update(PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    tracker_env.pop("PYTRIO_API_KEY", None)  # 离线记录子进程不需要模型或 SwanLab 凭据。
    tracker_env.pop("SWANLAB_API_KEY", None)
    try:
        completed = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                    str(record_path), str(result_path)],
                                   cwd=work_dir, env=tracker_env, capture_output=True, text=True,
                                   encoding="utf-8", errors="replace",
                                   timeout=TRACKING_TIMEOUT_SECONDS, check=False)
        if completed.returncode:
            raise RuntimeError(f"SwanLab 记录进程退出码 {completed.returncode}")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        return {**receipt, **result}
    except (OSError, ValueError, subprocess.TimeoutExpired, RuntimeError) as error:
        return {**receipt, "status": "failed", "error_type": type(error).__name__}


def _number(value) -> float | None:
    """只将有限的数值指标送入 SwanLab 图表。"""
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def _numeric_metrics(prefix: str, values: dict | None) -> dict[str, float]:
    """将训练器和门控的指标字典整理为清晰的图表字段。"""
    return {f"{prefix}/{key}": number for key, value in (values or {}).items()
            if (number := _number(value)) is not None}


def write_swanlab(record_path: Path, result_path: Path) -> None:
    """子进程入口：一轮建一条离线实验，逐 epoch 记录训练曲线与最终结果。"""
    import swanlab

    record = json.loads(record_path.read_text(encoding="utf-8"))
    project = os.environ.get("ZHIXUN_SWANLAB_PROJECT", PROJECT_NAME)
    logdir = record_path.parent / "swanlog"
    report = record["training"]["report"] or {}  # NoTrain 轮没有训练报告。
    report_fields = ("seed", "train_rows", "validation_rows", "initial_steps", "final_steps",
                     "initial_epochs", "final_epochs", "learning_rate", "batch_size",
                     "training_seconds")
    config = {"task": record["task"], "round": record["round"],
              "stage_id": record["stage_id"], "model_name": record["model_name"],
              "parent_checkpoint_sha256": record["parent_checkpoint_sha256"],
              "selected_checkpoint_sha256": record["selected_checkpoint_sha256"],
              "strategy_version": record["strategy_version"],
              "plan": record["plan"], "decision": record["decision"],
              "monitoring": record["monitoring"], "gate": record["gate"],
              "plan_attempts": record["plan_attempts"],
              "model_call_ids": record["model_call_ids"],
              "training": {key: report.get(key) for key in report_fields},
              "train_sha256": report.get("train_sha256"),
              "gate_sha256": report.get("validation_sha256"),
              "checkpoint_sha256": report.get("checkpoint_sha256")}
    swanlab.init(project=project, mode="offline", logdir=str(logdir),
                 group=str(record["run_id"] or "local"),
                 experiment_name=f"{record['task']}-round-{record['round']:02d}",
                 config=config)
    try:
        logged_steps = 0  # 多候选逐次记录，step 不在每次尝试后重置。
        for trial in record["training_trials"]:
            for epoch in trial["epochs"]:
                metrics = _numeric_metrics(f"{trial['trial']}/gate", epoch.get("validation"))
                if (loss := _number(epoch.get("loss"))) is not None:
                    metrics[f"{trial['trial']}/train_loss"] = loss
                if metrics:
                    swanlab.log(metrics, step=logged_steps)
                logged_steps += 1
        gate_trials = record["gate"].get("trials", [])
        local_gate = gate_trials[-1].get("evaluation", {}) if gate_trials else {}
        final_metrics = {
            "round/trained": float(bool(report)),
            "round/promoted": float(record["decision"]["result"] == "Promote"),
            **_numeric_metrics("gate/before", report.get("validation_before")),
            **_numeric_metrics("gate/after", report.get("validation_after")),
            **_numeric_metrics("gate", local_gate),
        }
        if (seconds := _number(report.get("training_seconds"))) is not None:
            final_metrics["train/seconds"] = seconds
        if (new_rows := _number(record["monitoring"].get("new_rows"))) is not None:
            final_metrics["round/new_rows"] = new_rows
        swanlab.log(final_metrics, step=logged_steps)
    finally:
        swanlab.finish()
    run_dirs = sorted(logdir.glob("run-*"))
    result_path.write_text(json.dumps({"status": "recorded", "project": project,
                                       "log_dir": (run_dirs[-1] if run_dirs else logdir)
                                       .relative_to(record_path.parent).as_posix()},
                                      ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    write_swanlab(Path(sys.argv[1]), Path(sys.argv[2]))
