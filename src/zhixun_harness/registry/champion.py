"""只将通过独立门控且检查点完整的候选登记为活跃 Champion。"""

from zhixun_harness.common import atomic_json, digest_file


def finish_round(state_path, state, round_id, request_sha, run_dir, decision, report, spec, preflight):
    """提交轮次结果，并在 gate 接受候选时更新活跃 Champion。

    ``state`` 是持锁期间加载的任务状态；``decision`` 是 Verifier 的结论。
    若被拒绝，只登记本轮决定，原检查点和训练配置都保持不变；若被接受，
    先核对候选 SHA，再原子写入包含新检查点、配置和来源的状态。状态同时
    锁定不可变事件的 SHA，供后续经验检索核对。
    """
    if round_id in state["rounds"]:
        raise ValueError("round is already completed")
    event_path = run_dir / "event.json"
    if not event_path.is_file() or event_path.is_symlink():
        raise ValueError("round event is missing or linked")
    event_sha = digest_file(event_path)
    if decision["accepted"]:
        checkpoint = run_dir / "candidate" / "checkpoint.npz"
        if digest_file(checkpoint) != report["checkpoint_sha256"]:
            raise ValueError("candidate checkpoint changed before promotion")
        state["champion"] = {"checkpoint": str(checkpoint), "checkpoint_sha256": report["checkpoint_sha256"],
                             "profile": preflight["profile"], "profile_sha256": report["profile_sha256"],
                             "configuration": report["configuration"], "source_sha256": report["source_sha256"],
                             "parent_checkpoint_sha256": report["parent_checkpoint_sha256"], "origin": str(run_dir)}
    state["rounds"][round_id] = {"request_sha256": request_sha, "run_dir": str(run_dir),
                                 "accepted": decision["accepted"], "decision_sha256": decision["decision_sha256"],
                                 "event_sha256": event_sha}
    atomic_json(state_path, state)
    return state
