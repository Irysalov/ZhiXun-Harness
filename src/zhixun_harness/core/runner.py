"""按固定顺序执行一次工业模型续训、独立门控和状态继承。"""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
import time

from zhixun_harness.analysis.metrics import calculate
from zhixun_harness.common import atomic_json, digest_file, digest_json, read_json, write_once
from zhixun_harness.core.state import load_or_initialize, task_lock
from zhixun_harness.data.audit import audit_and_split
from zhixun_harness.data.replay import read_replay_inputs, release_replay_labels
from zhixun_harness.experience.ledger import record
from zhixun_harness.improver.fixed import make_fixed_plan
from zhixun_harness.registry.champion import finish_round
from zhixun_harness.tasks.baseline import predict_rows, train_candidate
from zhixun_harness.tasks.specs import load_spec, package_snapshot, preflight
from zhixun_harness.verifier.gate import decide


STAGE_PATHS = {
    "preflight": ("preflight.json",),
    "audit": ("audit.json", "selection.jsonl", "gate.jsonl"),
    "parent_predict": ("parent_predictions.jsonl", "parent_metrics.json"),
    "batch_predict": ("batch_predictions.jsonl", "batch_evidence.json"),
    "plan": ("plan.json",),
    "train": ("candidate/checkpoint.npz", "candidate/training.json", "candidate/history.jsonl"),
    "candidate_predict": ("candidate_predictions.jsonl",),
    "gate": ("decision.json",),
}


def _harness_identity(config_root, task_id):
    """汇总全部 Harness Python 文件与当前任务配置的 SHA，形成代码身份。

    注释变化也会改变文件 SHA；旧运行组不能用同一个 round ID 混入新代码。
    """
    package = Path(__file__).resolve().parents[1]
    paths = {str(path.relative_to(package)): digest_file(path) for path in package.rglob("*.py")}
    paths[f"config/{task_id}.json"] = digest_file(Path(config_root) / "tasks" / f"{task_id}.json")
    return digest_json(paths)


def _verify_progress(run_dir):
    """核对已完成轮次每个阶段的产物 SHA，拒绝被改动的历史产物。"""
    progress = read_json(run_dir / "progress.json")
    for stage, receipt in progress["stages"].items():
        expected = {Path(name).name: digest_file(run_dir / name) for name in STAGE_PATHS[stage]}
        if receipt["outputs"] != expected:
            raise ValueError(f"completed stage artifact changed: {stage}")
    return progress


def _memory_peak_bytes():
    """读取 Linux cgroup 的内存峰值；本地环境不支持时返回 ``None``。"""
    path = Path("/sys/fs/cgroup/memory.peak")
    if path.is_file():
        return int(path.read_text(encoding="ascii").strip())
    return None


def _outputs_or_predict(spec, checkpoint, rows, path):
    """调用原包逐行预测，并把结果写成不可变的运行产物。"""
    return predict_rows(spec, checkpoint, rows, path)


def _stage(progress_path, progress, name, input_sha, paths, started):
    """登记阶段输入、输出摘要及资源信息；中断重试时核对已有回执。

    ``paths`` 是本阶段必须完整存在的输出文件；若先前已登记同名阶段，
    输入或产物摘要不同就报错，避免在同一运行目录混用两次实验。
    """
    outputs = {path.name: digest_file(path) for path in paths}
    prior = progress["stages"].get(name)
    if prior and (prior["input_sha256"] != input_sha or prior["outputs"] != outputs):
        raise ValueError(f"completed stage changed: {name}")
    if not prior:
        progress["stages"][name] = {"input_sha256": input_sha, "outputs": outputs,
                                    "seconds": time.monotonic() - started,
                                    "cgroup_memory_peak_bytes": _memory_peak_bytes(),
                                    "completed_at": datetime.now(timezone.utc).isoformat()}
        atomic_json(progress_path, progress)


def run_once(task_id, round_id, baseline_root, config_root, runs_root, *, epochs=1,
             learning_rate=None, batch_size=None, stop_after_train=False, strict_linux=False,
             replay=None):
    """为 A/B/C 的一个任务执行一次有界续训、评估和 gate 决策。

    输入为任务/轮次、原包与配置目录、产物目录及可覆盖的训练参数。
    任务锁保护活跃状态，各阶段产物只写一次并记录 SHA，供中断恢复核对。
    返回运行状态和目录；完成时还返回 gate 决定。只有被接受的候选
    才成为下一轮 Champion。可选 ``replay`` 提供公开 train 的累计池与
    无标签批次路径，只用于本地多轮接口回放；默认单轮契约保持原样。
    """
    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,48}", round_id):
        raise ValueError("round ID must be a short ASCII identifier")
    spec = load_spec(task_id, baseline_root, config_root)
    runs_root = Path(runs_root).resolve()
    state_path = runs_root / "state" / f"{task_id}.json"
    with task_lock(runs_root / "state" / f"{task_id}.lock"):
        checked = preflight(spec, strict_linux=strict_linux)
        harness_sha = _harness_identity(config_root, task_id)
        train_path = spec["package_root"] / "public/train.jsonl"
        request = {"task": task_id, "round": round_id, "epochs": epochs,
                   "learning_rate": learning_rate, "batch_size": batch_size,
                   "source_sha256": checked["source_sha256"], "harness_sha256": harness_sha}
        if replay is not None:
            required = {"train_path", "batch_inputs_path", "batch_labels_path", "manifest_sha256",
                        "pool_manifest_sha256", "experience_context_sha256", "plan_metadata"}
            if set(replay) != required:
                raise ValueError("invalid replay contract")
            train_path = Path(replay["train_path"])
            request["replay"] = {"train_sha256": digest_file(train_path),
                                 "batch_inputs_sha256": digest_file(replay["batch_inputs_path"]),
                                 "batch_labels_sha256": digest_file(replay["batch_labels_path"]),
                                 "manifest_sha256": replay["manifest_sha256"],
                                 "pool_manifest_sha256": replay["pool_manifest_sha256"],
                                 "experience_context_sha256": replay["experience_context_sha256"],
                                 "plan_metadata": replay["plan_metadata"]}
        request_sha = digest_json(request)
        state = load_or_initialize(state_path, spec, checked)
        if round_id in state["rounds"]:
            # 已完成轮次只允许相同代码、原包和参数重试；否则拒绝复用 ID。
            completed = state["rounds"][round_id]
            if completed["request_sha256"] != request_sha:
                raise ValueError("completed round ID reused with different inputs or settings")
            _verify_progress(Path(completed["run_dir"]))
            decision = read_json(Path(completed["run_dir"]) / "decision.json")
            if digest_json({key: value for key, value in decision.items() if key != "decision_sha256"}) != completed["decision_sha256"]:
                raise ValueError("completed decision changed")
            if decision["accepted"] != completed["accepted"]:
                raise ValueError("completed state and decision disagree")
            if digest_file(Path(completed["run_dir"]) / "event.json") != completed.get("event_sha256"):
                raise ValueError("completed experience event changed")
            return {"status": "already_completed", "run_dir": completed["run_dir"], "decision": decision}
        parent = Path(state["champion"]["checkpoint"])
        parent_sha = digest_file(parent)
        source_identity = digest_json(checked["source_sha256"])
        run_key = digest_json({"request": request_sha, "parent": parent_sha, "source": source_identity})
        run_dir = runs_root / task_id / f"{round_id}-{run_key[7:19]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        progress_path = run_dir / "progress.json"
        progress = read_json(progress_path) if progress_path.exists() else {"run_key": run_key, "stages": {}}
        if progress["run_key"] != run_key:
            raise ValueError("run directory identity changed")

        # 使用原包前先固定文件摘要，作为本轮数据和代码来源证据。
        started = time.monotonic()
        preflight_path = run_dir / "preflight.json"
        write_once(preflight_path, (json.dumps(checked, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        _stage(progress_path, progress, "preflight", source_identity, [preflight_path], started)

        # 审计公开数据，写出彼此隔离且不可被同名运行覆盖的 selection/gate 文件。
        started = time.monotonic()
        validation, selection, gate, audit = audit_and_split(spec, run_dir, train_path)
        audit_path = run_dir / "audit.json"
        write_once(audit_path, (json.dumps(audit, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        selection_path, gate_path = run_dir / "selection.jsonl", run_dir / "gate.jsonl"
        _stage(progress_path, progress, "audit", digest_json({"train": audit["train"]["sha256"],
                                                               "validation": audit["validation"]["sha256"]}),
               [audit_path, selection_path, gate_path], started)

        # 先保存父模型预测，再考虑任何候选更新，保留更新前的可核对基准。
        started = time.monotonic()
        parent_path = run_dir / "parent_predictions.jsonl"
        # 对整份 validation 预测一次，再按样本 ID 对齐两份切分集的指标。
        parent_outputs = _outputs_or_predict(spec, parent, validation, parent_path)
        parent_by_id = dict(zip((row["id"] for row in validation), parent_outputs))
        parent_metrics = {"selection": calculate(selection, [parent_by_id[row["id"]] for row in selection], spec),
                          "gate": calculate(gate, [parent_by_id[row["id"]] for row in gate], spec)}
        parent_metrics_path = run_dir / "parent_metrics.json"
        write_once(parent_metrics_path, (json.dumps(parent_metrics, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        _stage(progress_path, progress, "parent_predict", digest_json({"checkpoint": parent_sha,
                                                                         "validation": audit["validation"]["sha256"]}),
               [parent_path, parent_metrics_path], started)

        batch_evidence = None
        if replay is not None:
            # 模拟平台先给无标签输入：预测文件落盘后才打开对应的标签文件。
            started = time.monotonic()
            batch_inputs = read_replay_inputs(replay["batch_inputs_path"], spec)
            batch_predictions_path = run_dir / "batch_predictions.jsonl"
            batch_outputs = predict_rows(spec, parent, batch_inputs, batch_predictions_path)
            batch_evidence_path = run_dir / "batch_evidence.json"
            if batch_evidence_path.exists():
                batch_evidence = read_json(batch_evidence_path)
            else:
                released = release_replay_labels(spec, batch_inputs, replay["batch_labels_path"], train_path)
                batch_evidence = {"mode": "public_train_interface_rehearsal", "rows": len(released),
                                  "parent_checkpoint_sha256": parent_sha,
                                  "batch_inputs_sha256": digest_file(replay["batch_inputs_path"]),
                                  "batch_labels_sha256": digest_file(replay["batch_labels_path"]),
                                  "train_sha256": digest_file(train_path),
                                  "prediction_sha256": digest_file(batch_predictions_path),
                                  "label_released_after_prediction_at": datetime.now(timezone.utc).isoformat(),
                                  "metrics": calculate(released, batch_outputs, spec)}
                write_once(batch_evidence_path, (json.dumps(batch_evidence, sort_keys=True, indent=2,
                                                              allow_nan=False) + "\n").encode())
            if (batch_evidence.get("parent_checkpoint_sha256") != parent_sha or
                    batch_evidence.get("batch_inputs_sha256") != digest_file(replay["batch_inputs_path"]) or
                    batch_evidence.get("batch_labels_sha256") != digest_file(replay["batch_labels_path"]) or
                    batch_evidence.get("train_sha256") != digest_file(train_path) or
                    batch_evidence.get("prediction_sha256") != digest_file(batch_predictions_path)):
                raise ValueError("replay batch evidence changed")
            _stage(progress_path, progress, "batch_predict", digest_json(request["replay"]),
                   [batch_predictions_path, batch_evidence_path], started)

        # 固定 Improver 只接收父模型/数据身份和合法参数，不读取 gate 指标。
        plan = make_fixed_plan(round_id, checked["profile"], parent_sha, audit["train"]["sha256"],
                               audit["selection"]["sha256"], epochs, learning_rate, batch_size)
        if replay is not None:
            if set(replay["plan_metadata"]) != {"strategy_version", "experience_event_ids",
                                                "experience_summary_sha256", "strategy_reason",
                                                "evidence_scope"}:
                raise ValueError("replay plan metadata cannot override training lineage")
            plan.update(replay["plan_metadata"])
        plan_path = run_dir / "plan.json"
        write_once(plan_path, (json.dumps(plan, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        _stage(progress_path, progress, "plan", digest_json({"parent": parent_sha, "selection": audit["selection"]["sha256"]}),
               [plan_path], time.monotonic())

        # 在新候选目录续训；原包训练器只将 selection 用作验证输入。
        started = time.monotonic()
        candidate_dir = run_dir / "candidate"
        report, trained_now = train_candidate(spec, parent, train_path,
                                              selection_path, candidate_dir, plan, checked)
        candidate = candidate_dir / "checkpoint.npz"
        _stage(progress_path, progress, "train", digest_json(plan),
               [candidate, candidate_dir / "training.json", candidate_dir / "history.jsonl"], started)
        if stop_after_train:
            return {"status": "stopped_after_train", "run_dir": str(run_dir),
                    "candidate_sha256": report["checkpoint_sha256"], "trained_now": trained_now}

        # 用候选在同一批 validation 样本上预测，以便与父模型逐行比较。
        started = time.monotonic()
        candidate_path = run_dir / "candidate_predictions.jsonl"
        candidate_outputs = _outputs_or_predict(spec, candidate, validation, candidate_path)
        candidate_by_id = dict(zip((row["id"] for row in validation), candidate_outputs))
        _stage(progress_path, progress, "candidate_predict", digest_json({"checkpoint": report["checkpoint_sha256"],
                                                                            "validation": audit["validation"]["sha256"]}),
               [candidate_path], started)

        # 父模型 gate 指标已用于留痕；最终是否晋升仍由 Verifier 独立判定。
        started = time.monotonic()
        decision = decide(spec, gate, [parent_by_id[row["id"]] for row in gate],
                          [candidate_by_id[row["id"]] for row in gate], report, resource_limit_seconds=600)
        decision.update(format="zhixun.gate.v1", run_key=run_key, task_id=task_id,
                        round_id=round_id, parent_checkpoint_sha256=parent_sha,
                        candidate_checkpoint_sha256=report["checkpoint_sha256"],
                        gate_sha256=audit["gate"]["sha256"])
        decision["decision_sha256"] = digest_json(decision)
        decision_path = run_dir / "decision.json"
        write_once(decision_path, (json.dumps(decision, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
        _stage(progress_path, progress, "gate", digest_json({"candidate": report["checkpoint_sha256"],
                                                               "gate": audit["gate"]["sha256"]}), [decision_path], started)
        if package_snapshot(spec) != checked["source_sha256"]:
            raise ValueError("original baseline package changed during this run")

        # 先保存本轮事实事件，再提交接受结果对应的下一轮活跃状态。
        event = {"format": "zhixun.experience-event.v1", "run_key": run_key, "task_id": task_id,
                 "round_id": round_id, "request_sha256": request_sha, "harness_sha256": harness_sha,
                 "parent_checkpoint_sha256": parent_sha,
                 "candidate_checkpoint_sha256": report["checkpoint_sha256"], "plan_sha256": digest_file(plan_path),
                 "audit_sha256": digest_file(audit_path), "decision_sha256": decision["decision_sha256"],
                 "accepted": decision["accepted"], "reason": decision["reason"],
                 "parent_metrics": parent_metrics, "gate": decision, "training_report": report}
        if replay is not None:
            event.update(batch_evidence=batch_evidence, replay_manifest_sha256=replay["manifest_sha256"],
                         pool_manifest_sha256=replay["pool_manifest_sha256"],
                         experience_context_sha256=replay["experience_context_sha256"],
                         experience_summary_sha256=replay["plan_metadata"]["experience_summary_sha256"])
        record(run_dir / "event.json", event)
        finish_round(state_path, state, round_id, request_sha, run_dir, decision, report, spec, checked)
        return {"status": "completed", "run_dir": str(run_dir), "decision": decision, "trained_now": trained_now}
