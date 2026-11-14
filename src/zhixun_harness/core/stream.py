"""按本地平台累计快照执行规则驱动的无人值守工业模型轮次。"""

import json
from pathlib import Path
import subprocess

from zhixun_harness.analysis.drift import round_evidence
from zhixun_harness.analysis.metrics import calculate
from zhixun_harness.common import digest_file, digest_json, read_json, write_once
from zhixun_harness.core.runner import _harness_identity
from zhixun_harness.core.state import load_or_initialize, task_lock
from zhixun_harness.data.audit import read_public, split_validation
from zhixun_harness.data.pool import build_pool
from zhixun_harness.data.public_stream import split_visible_roles
from zhixun_harness.data.snapshot import inspect_snapshot
from zhixun_harness.experience.ledger import record
from zhixun_harness.experience.retrieve import retrieve_stream
from zhixun_harness.experience.summary import summarize_stream
from zhixun_harness.improver.fixed import make_fixed_plan
from zhixun_harness.improver.validate import approve_plan
from zhixun_harness.integrations.local_platform import LocalPlatform
from zhixun_harness.registry.champion import finish_round
from zhixun_harness.strategy.policy import propose_plan
from zhixun_harness.tasks.baseline import predict_rows, train_candidate
from zhixun_harness.tasks.specs import load_spec, preflight
from zhixun_harness.verifier.gate import decide


def _save_json(path, value):
    """一次性写入可复核的轮次产物。"""
    write_once(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                                 allow_nan=False) + "\n").encode("utf-8"))


def _save_rows(path, rows):
    """按原顺序保存模型训练/验证使用的 JSONL。"""
    data = "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                   for row in rows).encode("utf-8")
    write_once(path, data)


def run_stream_round(platform, task_id, baseline_root, config_root, runs_root, *,
                     strict_linux=False, role_manifest=None, role_sha=None):
    """处理当前累计快照并提交模型或保留决定；同轮重入只重交旧决定。

    训练/门控/输入故障只要旧 Champion 完整就转成 ``FallbackKeep``。
    状态和事件先原子结算，再提交平台；回执未确认时不会开放下一轮。
    当前入口使用本地模拟平台和暂定开发阈值，不等于赛事正式协议。
    """
    context = platform.receive_round()
    if context is None:
        return None
    if context["task_id"] != task_id:
        raise ValueError("platform round belongs to another task")
    spec = load_spec(task_id, baseline_root, config_root)
    checked = preflight(spec, strict_linux=strict_linux)
    runs_root = Path(runs_root).resolve()
    state_path = runs_root / "state" / f"{task_id}.json"
    with task_lock(runs_root / "state" / f"{task_id}.lock"):
        state = load_or_initialize(state_path, spec, checked)
        request_sha = digest_json({"task_id": task_id, "round_id": context["round_id"],
                                   "snapshot_sha256": context["snapshot_sha256"],
                                   "supplied_parent_sha256": context.get("parent_checkpoint_sha256"),
                                   "research_roles_sha256": role_sha,
                                   "harness_sha256": _harness_identity(config_root, task_id),
                                   "baseline_sha256": checked["source_sha256"]})
        completed = state["rounds"].get(context["round_id"])
        if completed is not None:
            if completed["request_sha256"] != request_sha:
                raise ValueError("completed stream round has another request")
            run_dir = Path(completed["run_dir"])
            receipt = _submit_recorded(platform, run_dir, completed)
            return {"status": "already_completed", "round_id": context["round_id"],
                    "decision": read_json(run_dir / "decision.json"), "receipt": receipt,
                    "run_dir": str(run_dir)}

        parent = Path(state["champion"]["checkpoint"])
        parent_sha = digest_file(parent)
        if "parent_checkpoint_path" in context:
            supplied = Path(context["parent_checkpoint_path"])
            if (not supplied.is_file() or supplied.is_symlink() or
                    digest_file(supplied) != context.get("parent_checkpoint_sha256") or
                    context["parent_checkpoint_sha256"] != parent_sha):
                raise ValueError("platform parent checkpoint does not match active champion")
            parent = supplied
        run_key = digest_json({"request_sha256": request_sha, "parent_checkpoint_sha256": parent_sha})
        run_dir = runs_root / task_id / f"{context['round_id']}-{run_key[7:19]}"
        run_dir.mkdir(parents=True, exist_ok=True)
        snapshot_manifest = None
        evidence = None
        proposal = None
        pool_manifest = None
        report = None
        candidate = None
        decision = None
        try:
            initial, _, _, feature_paths = read_public(spec["package_root"] / "public/train.jsonl", spec)
            rows, snapshot_manifest = inspect_snapshot(context["snapshot_path"], spec,
                                                       state.get("snapshot"), feature_paths)
            initial_by_id = {row["id"]: row for row in initial}
            initial_conflicts = [row["id"] for row in rows if row["id"] in initial_by_id and
                                 digest_json(row) != digest_json(initial_by_id[row["id"]])]
            snapshot_manifest["initial_seen_ids"] = [row["id"] for row in rows if row["id"] in initial_by_id]
            snapshot_manifest["initial_conflict_ids"] = initial_conflicts
            snapshot_manifest["usable_for_training"] &= not initial_conflicts
            _save_json(run_dir / "snapshot.json", snapshot_manifest)
            if not snapshot_manifest["usable_for_training"]:
                raise ValueError("cumulative snapshot revised, removed or conflicts with initial training")

            validation, _, _, _ = read_public(spec["package_root"] / "public/validation.jsonl",
                                               spec, feature_paths)
            selection, gate_rows, split_method = split_validation(validation, spec)
            if role_manifest is not None:
                expected = next((item for item in role_manifest["snapshots"]
                                 if item["round_id"] == context["round_id"]), None)
                if expected is None or expected["sha256"] != context["snapshot_sha256"]:
                    raise ValueError("research snapshot differs from locked role manifest")
                visible = split_visible_roles(rows, role_manifest, task_id)
                train_rows = visible["train"]
                selection += visible["selection"]
                gate_rows += visible["gate"]
            else:
                train_rows = rows
            role_summary = {"method": split_method, "research_roles_sha256": role_sha,
                            "train_rows": len(train_rows), "selection_rows": len(selection),
                            "gate_rows": len(gate_rows)}
            _save_json(run_dir / "data_roles.json", role_summary)
            selection_path = run_dir / "selection.jsonl"
            _save_rows(selection_path, selection)
            _save_rows(run_dir / "gate.jsonl", gate_rows)
            selection_outputs = predict_rows(spec, parent, selection, run_dir / "selection_predictions.jsonl")
            reference_metrics = calculate(selection, selection_outputs, spec)

            new_ids = set(snapshot_manifest["new_ids"])
            new_rows = [row for row in train_rows if row["id"] in new_ids and row["id"] not in initial_by_id]
            new_outputs = (predict_rows(spec, parent, new_rows, run_dir / "batch_predictions.jsonl")
                           if new_rows else [])
            evidence = round_evidence(spec, initial, new_rows, new_outputs, reference_metrics)
            evidence["snapshot_sha256"] = snapshot_manifest["snapshot_sha256"]
            _save_json(run_dir / "evidence.json", evidence)
            experience = retrieve_stream(state, spec)
            _save_json(run_dir / "experience.json", experience)
            _save_json(run_dir / "experience_summary.json", summarize_stream(experience, spec))
            proposal = approve_plan(propose_plan(evidence, checked["profile"], spec, experience), evidence,
                                    checked["profile"], spec)
            _save_json(run_dir / "plan.json", proposal)

            if proposal["action"] == "NoTrain":
                decision = {"accepted": False, "kind": "NoTrain", "reason": proposal["reason"]}
            else:
                pool_path = run_dir / "training_pool.jsonl"
                pool_manifest = build_pool(spec, train_rows, validation + selection + gate_rows, pool_path)
                _save_json(run_dir / "pool.json", pool_manifest)
                parameters = proposal["parameters"]
                training_plan = make_fixed_plan(context["round_id"], checked["profile"], parent_sha,
                                                pool_manifest["pool_sha256"], digest_file(selection_path),
                                                parameters["epochs"], parameters["learning_rate"],
                                                parameters["batch_size"])
                training_plan["kind"] = "provisional_stream_rule"
                training_plan["strategy_version"] = proposal["strategy_version"]
                _save_json(run_dir / "training_plan.json", training_plan)
                candidate_dir = run_dir / "candidate"
                report, _ = train_candidate(spec, parent, pool_path, selection_path,
                                            candidate_dir, training_plan, checked)
                candidate = candidate_dir / "checkpoint.npz"
                parent_gate = predict_rows(spec, parent, gate_rows, run_dir / "parent_gate_predictions.jsonl")
                candidate_gate = predict_rows(spec, candidate, gate_rows,
                                              run_dir / "candidate_gate_predictions.jsonl")
                decision = decide(spec, gate_rows, parent_gate, candidate_gate, report,
                                  resource_limit_seconds=600)
                decision["kind"] = "GateDecision"
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as error:
            # 只把本轮可恢复故障转成保留决定；状态/提交写入失败仍向外报错。
            decision = {"accepted": False, "kind": "FallbackKeep",
                        "reason": f"{type(error).__name__}: {str(error)[:500]}"}

        decision.update(task_id=task_id, round_id=context["round_id"],
                        parent_checkpoint_sha256=parent_sha,
                        snapshot_sha256=context["snapshot_sha256"])
        decision["decision_sha256"] = digest_json(decision)
        _save_json(run_dir / "decision.json", decision)
        accepted = decision["accepted"]
        submission = {"task_id": task_id, "round_id": context["round_id"],
                      "snapshot_sha256": context["snapshot_sha256"],
                      "parent_checkpoint_sha256": parent_sha,
                      "checkpoint_sha256": report["checkpoint_sha256"] if accepted else parent_sha,
                      "checkpoint_path": str(candidate if accepted else parent),
                      "action": "promote" if accepted else "keep", "reason": decision["reason"]}
        _save_json(run_dir / "submission.json", submission)
        event = {"format": "zhixun.stream-event.v1", "task_id": task_id,
                 "round_id": context["round_id"], "request_sha256": request_sha,
                 "parent_checkpoint_sha256": parent_sha,
                 "snapshot_manifest_sha256": (digest_file(run_dir / "snapshot.json")
                                              if snapshot_manifest is not None else None),
                 "research_roles_sha256": role_sha,
                 "data_roles_sha256": (digest_file(run_dir / "data_roles.json")
                                       if (run_dir / "data_roles.json").is_file() else None),
                 "evidence_sha256": digest_file(run_dir / "evidence.json") if evidence is not None else None,
                 "experience_sha256": (digest_file(run_dir / "experience.json")
                                       if (run_dir / "experience.json").is_file() else None),
                 "experience_summary_sha256": (digest_file(run_dir / "experience_summary.json")
                                               if (run_dir / "experience_summary.json").is_file() else None),
                 "plan_sha256": digest_file(run_dir / "plan.json") if proposal is not None else None,
                 "training_report_sha256": (digest_file(run_dir / "candidate" / "training.json")
                                            if report is not None else None),
                 "pool_sha256": pool_manifest["pool_sha256"] if pool_manifest else None,
                 "candidate_checkpoint_sha256": report["checkpoint_sha256"] if report else None,
                 "decision_file_sha256": digest_file(run_dir / "decision.json"),
                 "submission_file_sha256": digest_file(run_dir / "submission.json"),
                 "decision_kind": decision["kind"], "accepted": accepted,
                 "reason": decision["reason"], "selection_reference": (
                     evidence["selection_reference"] if evidence else None)}
        record(run_dir / "event.json", event)
        if snapshot_manifest is not None and snapshot_manifest["usable_for_training"]:
            state["snapshot"] = snapshot_manifest
        finish_round(state_path, state, context["round_id"], request_sha, run_dir,
                     decision, report or {}, spec, checked)
        receipt = platform.submit_decision(submission)
        _save_json(run_dir / "platform_receipt.json", receipt)
        return {"status": "completed", "round_id": context["round_id"],
                "decision": decision, "receipt": receipt, "run_dir": str(run_dir)}


def run_local_stream(task_id, platform_root, baseline_root, config_root, runs_root, *,
                     strict_linux=False, max_rounds=None, roles_path=None):
    """顺序处理本地平台开放的轮次，返回各轮决定和当前 Champion。"""
    platform = LocalPlatform(platform_root)
    if platform.manifest["task_id"] != task_id:
        raise ValueError("local platform task differs from requested task")
    role_manifest = read_json(roles_path) if roles_path is not None else None
    role_sha = digest_file(roles_path) if roles_path is not None else None
    if role_manifest is not None and (role_manifest.get("task_id") != task_id or
                                      role_manifest.get("format") != "zhixun.public-stream.v1"):
        raise ValueError("research role manifest differs from task")
    _reconcile_receipts(platform, task_id, runs_root)
    results = []
    while max_rounds is None or len(results) < max_rounds:
        result = run_stream_round(platform, task_id, baseline_root, config_root, runs_root,
                                  strict_linux=strict_linux, role_manifest=role_manifest,
                                  role_sha=role_sha)
        if result is None:
            break
        results.append(result)
    state_path = Path(runs_root) / "state" / f"{task_id}.json"
    state = read_json(state_path) if state_path.is_file() else None
    return {"status": "completed" if platform.receive_round() is None else "paused",
            "task_id": task_id, "rounds": results,
            "champion_sha256": state["champion"]["checkpoint_sha256"] if state else None}


def _reconcile_receipts(platform, task_id, runs_root):
    """重启时逐轮核对提交物，并补交已结算但未获回执的决定。"""
    state_path = Path(runs_root) / "state" / f"{task_id}.json"
    if not state_path.is_file():
        return
    with task_lock(Path(runs_root) / "state" / f"{task_id}.lock"):
        state = read_json(state_path)
        for round_id, completed in state["rounds"].items():
            run_dir = Path(completed["run_dir"])
            event = read_json(run_dir / "event.json")
            if event.get("format") != "zhixun.stream-event.v1":
                continue
            if event["round_id"] != round_id:
                raise ValueError("recorded stream round ID changed")
            _submit_recorded(platform, run_dir, completed)


def _submit_recorded(platform, run_dir, completed):
    """核对已提交事件、决定和平台输出，并幂等取得本轮回执。"""
    event_path = run_dir / "event.json"
    if digest_file(event_path) != completed["event_sha256"]:
        raise ValueError("completed stream event changed")
    event = read_json(event_path)
    decision_path = run_dir / "decision.json"
    if digest_file(decision_path) != event["decision_file_sha256"]:
        raise ValueError("completed stream decision changed")
    decision = read_json(decision_path)
    if decision["decision_sha256"] != completed["decision_sha256"]:
        raise ValueError("completed stream decision identity changed")
    submission_path = run_dir / "submission.json"
    if ("submission_file_sha256" in event and
            digest_file(submission_path) != event["submission_file_sha256"]):
        raise ValueError("completed stream submission changed")
    submission = read_json(submission_path)
    if submission["round_id"] != event["round_id"] or submission["action"] != (
            "promote" if decision["accepted"] else "keep"):
        raise ValueError("completed stream submission differs from decision")
    receipt = platform.submit_decision(submission)
    _save_json(run_dir / "platform_receipt.json", receipt)
    return receipt
