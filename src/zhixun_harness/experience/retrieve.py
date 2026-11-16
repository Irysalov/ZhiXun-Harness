"""从已提交轮次检索供本地计划使用的非 gate 经验视图。"""

from pathlib import Path

from zhixun_harness.common import digest_file, read_json


def retrieve_prior(state, prior_round_ids, spec):
    """按给定顺序读取历史事实，只返回白名单字段和事件来源。

    ``prior_round_ids`` 由回放编排器按轮次前缀提供，防止重跑早期轮次时
    读到未来实验。完整事件含 gate 事实，但此函数绝不将其写进返回值。
    """
    metric = spec["metric"]
    history = []
    for round_id in prior_round_ids:
        committed = state.get("rounds", {}).get(round_id)
        if committed is None:
            raise ValueError(f"prior replay round is not committed: {round_id}")
        run_dir = Path(committed["run_dir"])
        event_path = run_dir / "event.json"
        if digest_file(event_path) != committed.get("event_sha256"):
            raise ValueError("historical event changed after state commit")
        event = read_json(event_path)
        if (event.get("task_id") != spec["task_id"] or event.get("round_id") != round_id or
                event.get("decision_sha256") != committed["decision_sha256"]):
            raise ValueError("historical event and committed round disagree")
        plan_path = run_dir / "plan.json"
        if digest_file(plan_path) != event["plan_sha256"]:
            raise ValueError("historical plan changed")
        plan = read_json(plan_path)
        report = event["training_report"]
        before = report["validation_before"][metric]
        after = report["validation_after"][metric]
        batch = event.get("batch_evidence")
        if not isinstance(batch, dict) or batch.get("mode") != "public_train_interface_rehearsal":
            raise ValueError("historical round lacks replay batch evidence")
        history.append({"event_id": digest_file(event_path), "round_id": round_id,
                        "task_id": spec["task_id"], "selection_metric": metric,
                        "selection_before": before, "selection_after": after,
                        "learning_rate": plan["learning_rate"], "epochs": plan["epochs"],
                        "batch_size": plan["batch_size"],
                        "batch_metric": batch["metrics"][metric],
                        "batch_rows": batch["rows"]})
    return {"format": "zhixun.non-gate-experience.v1", "task_id": spec["task_id"],
            "history": history, "source_event_ids": [item["event_id"] for item in history]}


def retrieve_stream(state, spec):
    """读取累计流已结算轮次的非 gate 白名单事实，供下一轮使用。

    只检查并提取 evidence、plan 和训练器的 selection 报告；不读取
    decision.json、gate 预测或是否晋升。旧事件缺少某项时保留可验证部分。
    """
    history = []
    for round_id, committed in state.get("rounds", {}).items():
        run_dir = Path(committed["run_dir"])
        event_path = run_dir / "event.json"
        if digest_file(event_path) != committed["event_sha256"]:
            raise ValueError("historical stream event changed")
        event = read_json(event_path)
        if event.get("format") != "zhixun.stream-event.v1" or event.get("task_id") != spec["task_id"]:
            raise ValueError("historical stream event has wrong task or format")
        item = {"event_id": digest_file(event_path), "round_id": round_id}
        for field, filename in (("evidence_sha256", "evidence.json"), ("plan_sha256", "plan.json")):
            expected = event.get(field)
            if expected is None:
                continue
            path = run_dir / filename
            if digest_file(path) != expected:
                raise ValueError(f"historical stream {filename} changed")
            value = read_json(path)
            if field == "evidence_sha256":
                item["new_rows"] = value["new_rows"]
                item["reference_checkpoint_sha256"] = value.get("reference_checkpoint_sha256")
                item["warnings"] = value.get("warnings")
                item["mean_feature_shift"] = value["mean_feature_shift"]
                item["batch_metric"] = (value["current_metrics"] or {}).get(spec["metric"])
                drift = value.get("ks_drift")
                if drift is not None:
                    item["ks_drift"] = {"status": drift["status"], "is_drift": drift["is_drift"],
                                        "monitor_rows": drift["monitor_rows"],
                                        "affected_features": len(drift["drifted_feature_indices"])}
            else:
                item["action"] = value["action"]
                item["parameters"] = value["parameters"]
        expected_report = event.get("training_report_sha256")
        if expected_report is not None:
            path = run_dir / "candidate" / "training.json"
            if digest_file(path) != expected_report:
                raise ValueError("historical selection training report changed")
            report = read_json(path)
            item["selection_before"] = report["validation_before"][spec["metric"]]
            item["selection_after"] = report["validation_after"][spec["metric"]]
        history.append(item)
    return {"format": "zhixun.stream-experience.v1", "task_id": spec["task_id"],
            "scope": "committed_non_gate_facts", "history": history,
            "source_event_ids": [item["event_id"] for item in history]}
