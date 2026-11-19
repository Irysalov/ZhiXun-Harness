"""把 SDK 单轮入口连接到监测、方案、原模型续训、门控和状态继承。"""

from __future__ import annotations

import os
from pathlib import Path
import tempfile

from .industrial import load_model, predict_rows, profile, train_from_parent, verify_parent_code
from .monitoring import evidence
from .records import digest, read_state, receive_public, save_state, split_validation, write_jsonl
from .strategy import request_plan
from .training_pool import build_training_pool
from .verifier import local_gate, platform_gate


PREDICT_ARGV = ["python3", "/app/harness.py", "predict"]


def _workspace(rnd) -> Path:
    """在 SDK 指定可写区建立本轮独立目录，不覆盖前一次尝试。"""
    root = Path(os.environ.get("CONTEST_WORK", "/workspace"))
    if not root.is_dir():
        raise FileNotFoundError(f"工作目录不可用：{root}")
    return Path(tempfile.mkdtemp(prefix=f"zhixun-{rnd.dataset_key}-{rnd.round_index:02d}-", dir=root))


def _event(rnd, parent_sha: str, evidence_view: dict | None, plan: dict | None,
           decision: str, reason: str, selection_gain: float | None = None) -> dict:
    """只保存下轮可用的非 gate 事实，限制提示词读取范围。"""
    return {"round": rnd.round_index, "parent_sha256": parent_sha,
            "new_rows": evidence_view["new_rows"] if evidence_view else None,
            "supervised_level": evidence_view["supervised"]["level"] if evidence_view else None,
            "ks_alarm": evidence_view["input_ks"]["is_drift"] if evidence_view else None,
            "plan": plan, "decision": decision, "reason": reason,
            "selection_gain": selection_gain}


def _record_state(rnd, state: dict, work_dir: Path, event: dict,
                  selected_sha: str, pool_ids: list[str] | None, gate_record: dict | None) -> None:
    """接受时更新实际训练池；拒绝时保留父模型与合法旧历史。"""
    state["last_round"] = rnd.round_index
    state["expected_parent_sha256"] = selected_sha
    state["events"].append(event)
    state["events"] = state["events"][-10:]
    if pool_ids is not None:
        state["historical_ids"] = sorted(set(state["historical_ids"]) | set(pool_ids))
        state["trained_ids"] = pool_ids
    if gate_record is not None:
        state.setdefault("gate_ledger", []).append(gate_record)
    save_state(rnd, state, work_dir)


def _finish(rnd, chosen: str, plan: dict | None, reason: str, history: list[dict]) -> None:
    """只引用本轮 SDK 实际收到的模型调用 ID 与历史 ID。"""
    configuration = ({key: value for key, value in plan.items() if key != "reason"}
                     if plan else {"action": "NoTrain", "version": "sdk-plan-v1"})
    rnd.finish(selected_artifact_id=chosen,
               hypothesis="依据本轮可见数据判断是否续训工业模型",
               change_summary="从平台父检查点续训候选并比较，或保留父模型",
               reason=reason[:1500], configuration=configuration, seed=42,
               history_ids=[item["id"] for item in history[-3:]],
               model_call_ids=list(rnd.call_ids))


def _failure_call(rnd) -> None:
    """早期数据错误时尝试取得真实调用回执，供 SDK 允许的保留决定使用。"""
    if rnd.call_ids:
        return
    for _ in range(2):
        try:
            rnd.model([{"role": "user", "content": "本轮工业数据处理失败。请确认收到任务，并仅回复“已收到”。"}],
                      max_tokens=min(32, rnd.max_output_tokens), temperature=0)
            return
        except Exception:
            continue
    raise RuntimeError("模型调用均无回执；SDK 不允许无调用 ID 的轮次结束")


def run_round(rnd) -> None:
    """处理一个 SDK start 帧；所有路径均来自本轮挂载或可写工作区。"""
    work_dir = _workspace(rnd)
    state = None
    history = []
    view = None
    plan = None
    finalizing = False
    parent_sha = rnd.parent.checkpoint_sha256
    try:
        state = read_state(rnd)
        parent = verify_parent_code(rnd, rnd.dataset_key)
        config = profile(rnd.dataset_key, rnd.task)
        parent_model = load_model(rnd.dataset_key, str(parent))
        if parent_model.meta["task"] != rnd.task["task"]:
            raise ValueError("父模型任务类型与 SDK 合同不符")
        history = rnd.history()
        train, validation, new, pending = receive_public(rnd, state, config, parent_model)
        selection, gate_rows = split_validation(validation, rnd.dataset_key, config["classes"])
        reference = [row for row in train if row["id"] in set(state["trained_ids"])] or selection
        view = evidence(rnd.dataset_key, new, reference, selection, parent,
                        config["classes"], predict_rows)
        view["parent_sha256"] = parent_sha
        plan, model_note = request_plan(rnd, view, state["events"], config)
        if plan is None:
            reason = f"模型方案格式或边界不合法：{model_note}"
            event = _event(rnd, parent_sha, view, None, "Keep", reason)
            finalizing = True
            _record_state(rnd, state, work_dir, event, parent_sha, None, None)
            _finish(rnd, rnd.parent.artifact_id, None, reason, history)
            return
        if plan["action"] == "NoTrain":
            reason = f"本轮不训练：{plan['reason']}"
            event = _event(rnd, parent_sha, view, plan, "Keep", reason)
            finalizing = True
            _record_state(rnd, state, work_dir, event, parent_sha, None, None)
            _finish(rnd, rnd.parent.artifact_id, plan, reason, history)
            return

        pool, pool_note = build_training_pool(train, pending, state, plan,
                                               rnd.round_index, parent_sha)
        train_path, selection_path = work_dir / "training_pool.jsonl", work_dir / "selection.jsonl"
        write_jsonl(train_path, pool)
        write_jsonl(selection_path, selection)
        candidate_dir, report = train_from_parent(rnd.dataset_key, parent, train_path,
                                                   selection_path, work_dir, plan, rnd.round_index)
        candidate = candidate_dir / "checkpoint.npz"
        parent_gate = predict_rows(rnd.dataset_key, parent, gate_rows)
        candidate_gate = predict_rows(rnd.dataset_key, candidate, gate_rows)
        local = local_gate(rnd.dataset_key, gate_rows, parent_gate, candidate_gate,
                           config["classes"], report, rnd.wall_seconds)
        submission_config = {**plan, "pool": {key: value for key, value in pool_note.items()
                                               if key != "training_ids"},
                             "parent_sha256": parent_sha, "pool_sha256": digest(pool)}
        submitted = rnd.submit_candidate(candidate_dir,
                                          hypothesis=plan["reason"],
                                          change_summary="从 SDK 父检查点续训；实际配置和数据摘要见 configuration",
                                          configuration=submission_config,
                                          seed=config["seed"], checkpoint_paths=["checkpoint.npz"],
                                          code_paths=[], predict_argv=PREDICT_ARGV)
        platform = platform_gate(submitted, rnd.frame.get("current_validation"), local["metric"])
        accepted = local["accepted"] and platform["accepted"]
        chosen = submitted["artifact_id"] if accepted else rnd.parent.artifact_id
        child_sha = report["checkpoint_sha256"] if accepted else parent_sha
        selection_metric = "macro_f1" if rnd.dataset_key == "A" else "rmse"
        before = report["validation_before"][selection_metric]
        after = report["validation_after"][selection_metric]
        selection_gain = after - before if rnd.dataset_key == "A" else before - after
        reason = ("采纳候选：" if accepted else "保留父模型：") + local["reason"] + "；" + platform["reason"]
        event = _event(rnd, parent_sha, view, plan, "Promote" if accepted else "Keep",
                       reason, selection_gain)
        gate_record = {"round": rnd.round_index, "candidate_artifact_id": submitted["artifact_id"],
                       "selected_artifact_id": chosen, "local_gate": local, "platform_gate": platform,
                       "pool": {key: value for key, value in pool_note.items() if key != "training_ids"},
                       "training_report_sha256": digest(report)}
        finalizing = True
        _record_state(rnd, state, work_dir, event, child_sha,
                      pool_note["training_ids"] if accepted else None, gate_record)
        _finish(rnd, chosen, plan, reason, history)
    except Exception as error:
        if finalizing:
            raise
        _failure_call(rnd)
        reason = f"本轮执行失败，保留父模型：{type(error).__name__}: {str(error)[:350]}"
        if state is not None:
            event = _event(rnd, parent_sha, view, plan, "FallbackKeep", reason)
            _record_state(rnd, state, work_dir, event, parent_sha, None, None)
        _finish(rnd, rnd.parent.artifact_id, plan, reason, history)
