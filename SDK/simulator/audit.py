"""把模拟平台的真实交互整理成逐轮日志和人工审阅报告。"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re


def _json(value) -> str:
    """用固定格式保存本地审阅数据，避免不可序列化的数值混入日志。"""
    return json.dumps(value, ensure_ascii=False, allow_nan=False, sort_keys=True)


def _redact(value):
    """递归遮蔽当前进程的 PyTRiO 密钥，再把模型响应写入本地文件。"""
    secret = os.environ.get("PYTRIO_API_KEY")
    if isinstance(value, str):
        return value.replace(secret, "[已隐藏密钥]") if secret else value
    if isinstance(value, list):
        return [_redact(item) for item in value]
    if isinstance(value, dict):
        return {_redact(key): _redact(item) for key, item in value.items()}
    return value


def _metric(value) -> str:
    """把单个指标或指标字典压缩成适合人工扫读的文本。"""
    if isinstance(value, dict):
        priority = ("macro_f1", "rmse", "mae", "accuracy")
        keys = [key for key in priority if key in value]
        keys += [key for key in value if key not in keys]
        return "、".join(f"{key}={_metric(value[key])}" for key in keys
                         if isinstance(value[key], (int, float)) and not isinstance(value[key], bool)) or "无"
    return f"{value:.4f}" if isinstance(value, (int, float)) and not isinstance(value, bool) else "无"


def _table(headers: list[str], rows: list[list]) -> list[str]:
    """用紧凑表格展示同一类信息，并处理模型文本中的换行与竖线。"""
    def cell(value) -> str:
        return str(value if value is not None else "无").replace("\n", " ").replace("|", "\\|")

    return ["| " + " | ".join(headers) + " |",
            "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(cell(value) for value in row) + " |" for row in rows)]


class RoundAudit:
    """只观察模拟平台实际收到的帧、状态和训练产物，不参与决策。"""

    def __init__(self, directory: Path, *, task: str, round_index: int, model_name: str,
                 model_action: str, parent_artifact_id: str, cumulative_rows: int, newly_visible_rows: int,
                 validation_rows: int):
        self.directory = directory  # 本轮本地审阅目录，位于模拟平台的 round-XX/logs。
        self.task = task  # A/B/C 任务代号，用来标注每轮记录。
        self.round_index = round_index  # 当前平台轮次；与状态和产物的轮次一致。
        self.model_name = model_name  # start 帧绑定的模型名称，真实调用按此名称发出。
        self.model_action = model_action  # PyTRiO 为真实调用，其余模式由本地规则产生模拟回复。
        self.parent_artifact_id = parent_artifact_id  # 进入本轮时的父模型产物 ID。
        self.data_counts = {"cumulative_train": cumulative_rows,
                            "first_visible_this_round": newly_visible_rows,
                            "public_validation": validation_rows}
        self.events = []  # 按实际发生顺序保存的小型事件；不包含原始提示或样本。
        self.monitoring = None  # 从发给模型的结构化上下文提取的非 gate 监测证据。
        self.model_responses = []  # 逐次原始响应，仅保存到本地审阅目录，不进入继承状态。
        self.request_purposes = {}  # 请求序号到首次方案、格式修复或错误回退的对应关系。
        self._event("round_started", data=self.data_counts, parent_artifact_id=parent_artifact_id)

    def _event(self, action: str, **details) -> None:
        """在内存中记一条事件；文件写入放到轮次结束后，避免影响平台协议。"""
        self.events.append({"time_utc": datetime.now(timezone.utc).isoformat(),
                            "action": action, **details})

    def model_request(self, frame: dict) -> None:
        """从结构化请求中提取监测结果；不保存系统提示或完整消息。"""
        purpose = "其他调用"
        for message in reversed(frame.get("messages", [])):
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, str) and content.startswith("本轮工业数据处理失败"):
                purpose = "错误回退"
            if isinstance(content, str) and content.startswith("上一个 JSON 无法执行"):
                purpose = "格式修复"
            try:
                context = json.loads(content)
            except (TypeError, ValueError):
                break
            evidence = context.get("evidence") if isinstance(context, dict) else None
            if isinstance(context, dict) and "diagnostic_request" in context:
                purpose = "经验诊断"
            if isinstance(evidence, dict):
                purpose = ("候选失败后修正" if "previous_trial" in context else
                           "首次方案" if not self.monitoring else "新方案")
                input_ks = evidence.get("input_ks") or {}
                self.monitoring = {
                    "monitor_rows": evidence.get("new_rows"),
                    "reference_rows": evidence.get("reference_rows"),
                    "supervised_rows": evidence.get("supervised_rows"),
                    "roles": evidence.get("data_roles"),
                    "supervised": evidence.get("supervised"),
                    "reference_metric": evidence.get("reference_metric"),
                    "current_metric": evidence.get("current_metric"),
                    "supervised_metric": evidence.get("supervised_metric"),
                    "history": evidence.get("monitoring_history"),
                    "input_ks": {key: input_ks.get(key) for key in
                                 ("status", "is_drift", "drifted_features", "reference_rows", "current_rows")},
                }
            break
        if purpose == "其他调用" and any(
                message.get("role") == "system" and "改写" in message.get("content", "")
                for message in frame.get("messages", [])):
            purpose = "格式修复"
        request_id = frame.get("id")
        self.request_purposes[request_id] = purpose
        self._event("model_requested", request_id=request_id, purpose=purpose)

    def model_response(self, response: dict) -> None:
        """暂存每次完整回复；合法方案仍以最终状态中的校验结果为准。"""
        choices = (response.get("response") or {}).get("choices") or []
        message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
        content = message.get("content") if isinstance(message, dict) else None
        content = content if isinstance(content, str) else ""
        sequence = len(self.model_responses) + 1
        request_id = response.get("id")
        file_name = f"model_calls/{sequence:03d}.json"
        self.model_responses.append({"sequence": sequence, "request_id": request_id,
                                     "purpose": self.request_purposes.get(request_id, "其他调用"),
                                     "call_id": response.get("call_id"), "model_name": self.model_name,
                                     "file": file_name, "response": response.get("response")})
        self._event("model_replied", call_id=response.get("call_id"),
                    reply_sha256=hashlib.sha256(content.encode("utf-8")).hexdigest(),
                    reply_chars=len(content), transcript=file_name)

    def _response_refs(self) -> list[dict]:
        """给摘要提供调用索引，不把回复正文复制进摘要或跨轮状态。"""
        return [{**{key: response[key] for key in ("sequence", "purpose", "call_id", "file")},
                 "readable_file": response["file"].replace(".json", ".md")}
                for response in self.model_responses]

    def candidate_uploaded(self, response: dict) -> None:
        """记录候选上传后的公开测量，不把上传成功误写成上线成功。"""
        self._event("candidate_uploaded", artifact_id=response.get("artifact_id"),
                    platform_metrics=(response.get("summary") or {}).get("metrics"))

    def state_saved(self, state_sha256: str) -> None:
        """记录平台确认保存的状态身份。"""
        self._event("state_saved", state_sha256=state_sha256)

    def completed(self, record: dict, state_directory: Path | None, round_directory: Path,
                  score_before: dict | None, score_after: dict | None) -> dict:
        """结合完成帧、已保存状态与原训练报告，形成可核对的本轮摘要。"""
        state = (json.loads((state_directory / "zhixun_state.json").read_text(encoding="utf-8"))
                 if state_directory else {})
        event = next((item for item in reversed(state.get("events", []))
                      if item.get("round") == self.round_index), {})
        gate = next((item for item in reversed(state.get("gate_ledger", []))
                     if item.get("round") == self.round_index), None)
        plan_trace = next((item for item in reversed(state.get("plan_traces", []))
                           if item.get("round") == self.round_index), None)
        if self.monitoring and isinstance(self.monitoring.get("roles"), dict):
            heldout = list(state.get("heldout_roles", {}).values())
            roles = self.monitoring["roles"]
            self.monitoring["selection_gate_source"] = (
                "本轮及历史新数据留出" if heldout.count("selection") == roles.get("selection") and
                heldout.count("gate") == roles.get("gate") else "公开 validation 临时拆分")
        reports = sorted((round_directory / "workspace").glob("zhixun-*/trial-*/candidate/training.json"))
        training = json.loads(reports[-1].read_text(encoding="utf-8")) if reports else None
        plan_requests = plan_trace.get("plan_requests", []) if plan_trace else []
        plan_attempts = [attempt for request in plan_requests for attempt in request.get("attempts", [])]
        gate_trials = gate.get("trials", []) if gate else []
        last_gate = gate_trials[-1] if gate_trials else {}
        selected_id = record["selected_artifact_id"]
        decision = "采纳候选" if selected_id != self.parent_artifact_id else "保留父模型"
        self._event("round_confirmed", selected_artifact_id=selected_id, decision=decision)
        return {"task": self.task, "round": self.round_index, "platform_status": "confirmed",
                "model_name": self.model_name, "model_action": self.model_action,
                "parent_artifact_id": self.parent_artifact_id,
                "data": self.data_counts, "monitoring": self.monitoring,
                "model_call_ids": record.get("model_call_ids", []), "plan": event.get("plan"),
                "plan_audit": ({"strategy_version": plan_requests[0].get("strategy_version") if plan_requests else None,
                                "platform_prompt_version": plan_requests[0].get("platform_prompt_version") if plan_requests else None,
                                "context_sha256": plan_requests[0].get("context_sha256") if plan_requests else None,
                                "attempts": [{key: attempt.get(key) for key in
                                              ("purpose", "call_id", "validation", "error")}
                                             for attempt in plan_attempts]}
                               if plan_trace else None),
                "model_replies": self._response_refs(),
                "training": ({"report": {key: training.get(key) for key in
                                          ("initial_steps", "final_steps", "initial_epochs", "final_epochs",
                                           "learning_rate", "batch_size", "training_seconds",
                                           "validation_before", "validation_after")},
                              "pool": last_gate.get("pool")} if training else None),
                "gate": ({"local": last_gate.get("evaluation"),
                          "platform": last_gate.get("platform_measurement"),
                          "group": last_gate.get("group_check"),
                          "candidate_artifact_id": last_gate.get("candidate_artifact_id"),
                          "trial_count": len(gate_trials)} if gate_trials else None),
                "decision": {"result": decision, "selected_artifact_id": selected_id,
                             "reason": record.get("reason")},
                "independent_score": ({"before": score_before, "after": score_after}
                                      if score_before is not None else None),
                "source": "../../source_manifest.json"}

    def failed(self, error: Exception) -> dict:
        """平台或选手轮次失败时保留已观察到的事件与简短错误。"""
        self._event("round_failed", error_type=type(error).__name__)
        detail = str(error)
        api_key = os.environ.get("PYTRIO_API_KEY")
        if api_key:
            detail = detail.replace(api_key, "[已隐藏密钥]")
        return {"task": self.task, "round": self.round_index, "platform_status": "failed",
                "model_name": self.model_name, "model_action": self.model_action,
                "parent_artifact_id": self.parent_artifact_id,
                "data": self.data_counts, "monitoring": self.monitoring,
                "model_replies": self._response_refs(),
                "decision": None, "error": {"type": type(error).__name__, "detail": detail[:500]},
                "source": "../../source_manifest.json"}

    def save(self, summary: dict) -> dict:
        """轮次结束后写出已遮蔽的原始回复、事件和说明，返回安全摘要。"""
        self.directory.mkdir(parents=True, exist_ok=True)
        model_calls_dir = self.directory / "model_calls"
        if self.model_responses:
            model_calls_dir.mkdir(exist_ok=True)
        for response in self.model_responses:
            transcript = _redact({key: value for key, value in response.items() if key != "file"})
            (self.directory / response["file"]).write_text(
                json.dumps(transcript, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
                encoding="utf-8")
            (self.directory / response["file"].replace(".json", ".md")).write_text(
                response_review(transcript), encoding="utf-8")
        safe_summary = _redact(summary)
        (self.directory / "events.jsonl").write_text(
            "".join(_json(_redact(event)) + "\n" for event in self.events), encoding="utf-8")
        (self.directory / "summary.json").write_text(
            json.dumps(safe_summary, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        (self.directory / "review.md").write_text(round_review(safe_summary), encoding="utf-8")
        return safe_summary


def round_review(summary: dict) -> str:
    """先展示结论，再按数据、训练、门控、模型回复组织逐轮审阅。"""
    data = summary["data"]
    decision = summary.get("decision") or {}
    status = "平台已确认" if summary["platform_status"] == "confirmed" else "运行失败"
    model_source = "真实 PyTRiO" if summary["model_action"] == "PyTRiO" else "本地模拟"
    lines = [f"# {summary['task']} · 第 {summary['round']} 轮", "",
             f"**{decision.get('result', status)}** · 选中模型 `{decision.get('selected_artifact_id', '无')}`", "",
             *_table(["平台", "父模型", "模型回复来源"],
                     [[status, summary["parent_artifact_id"], f"{model_source}（{summary['model_name']}）"]]),
             "", "## 数据与监测", ""]
    arrival_label = "本轮新增"
    monitoring = summary.get("monitoring") or {}
    roles = monitoring.get("roles") or {}
    lines.extend(_table(["累计训练行", arrival_label, "实际监测", "selection", "gate"],
                        [[data["cumulative_train"], data["first_visible_this_round"],
                          monitoring.get("monitor_rows"), roles.get("selection"), roles.get("gate")]]))
    if monitoring:
        signal = monitoring.get("supervised") or {}
        ks = monitoring.get("input_ks") or {}
        history = monitoring.get("history") or {}
        level = {"insufficient": "证据不足", "no_reference": "无可比历史", "safe": "正常", "warning": "预警",
                 "drift": "退化"}.get(signal.get("level"), signal.get("level"))
        ks_alarm = "证据不足" if ks.get("is_drift") is None else "是" if ks["is_drift"] else "否"
        # A 的阈值按前后两段共同覆盖的气体类别算 F1，不能直接展示全六类 Macro-F1 代替比较值。
        if signal.get("compared_classes"):
            reference_score = f"{monitoring.get('reference_rows')} 行；可比类别 F1 {signal['reference_f1']:.3f}"
            current_score = f"{monitoring.get('supervised_rows')} 行；可比类别 F1 {signal['current_f1']:.3f}"
        else:
            reference_score = f"{monitoring.get('reference_rows')} 行；{_metric(monitoring.get('reference_metric'))}"
            current_score = f"{monitoring.get('supervised_rows')} 行；{_metric(monitoring.get('supervised_metric'))}"
        history_mode = "全部" if history.get("mode") == "all" else f"最近至多 {history.get('max_batches')} 批"
        history_rounds = "、".join(str(number) for number in history.get("selected_rounds", [])) or "无"
        lines.extend(["", *_table(["监督信号", "K-S 报警", "历史性能池", "本轮监测"],
                                    [[level, ks_alarm, reference_score, current_score]]),
                      "", f"历史监测：可用 {history.get('available_rows', 0)} 行；本轮采用{history_mode}，"
                      f"所用批次：{history_rounds}。",
                      f"selection/gate 来源：{monitoring.get('selection_gate_source', '未记录')}。"])
    lines.extend(["", "## 方案与训练", ""])
    plan = summary.get("plan")
    if plan:
        lines.append(f"**{plan['action']}** · {plan.get('reason', '')}")
        if plan["action"] == "Train":
            lines.extend(["", *_table(["epoch", "学习率", "批大小", "新数据范围", "旧/新回放比"],
                                        [[plan.get("epochs"), plan.get("learning_rate"),
                                          plan.get("batch_size"), plan.get("pool_mode"),
                                          plan.get("old_new_ratio", "完整旧池")]])])
    else:
        lines.append("本轮没有通过校验的训练方案。")
    training = summary.get("training")
    if training:
        report = training["report"]
        pool = training.get("pool") or {}
        lines.extend(["", *_table(["历史回放", "本轮选中新样本", "续训步骤", "gate 训练前", "gate 训练后"],
                                    [[pool.get("selected_old", "未记录"), pool.get("selected_new", "未记录"),
                                      f"{report['initial_steps']} → {report['final_steps']}",
                                      _metric(report["validation_before"]),
                                      _metric(report["validation_after"])]])])
    gate = summary.get("gate")
    if gate:
        local = gate["local"] or {}
        platform = gate["platform"] or {}
        group = gate.get("group") or {}
        lines.extend(["", "## 上线判断", "",
                      *_table(["检查", "父模型", "候选", "结论"],
                              [["开发 gate", _metric(local.get("parent")),
                                _metric(local.get("candidate")), "通过" if local.get("accepted") else "拒绝"],
                               ["平台公开测量", _metric(platform.get("parent")),
                                _metric(platform.get("candidate")),
                                "通过" if platform.get("accepted") else "拒绝"]])])
        if group.get("status") == "tested":
            lines.extend(["", f"公开 validation 分组检查：{group['reason']}。"])
    if decision.get("reason") and not (plan and plan.get("action") == "NoTrain"):
        reason = decision["reason"]
        for prefix in ("采纳候选：", "保留父模型："):
            if reason.startswith(prefix):
                reason = reason[len(prefix):]
        lines.extend(["", f"决定依据：{reason}"])
    if summary.get("independent_score"):
        score = summary["independent_score"]
        lines.extend(["", f"本地独立评分：更新前 {_metric(score['before'])}；"
                      f"更新后 {_metric(score['after'])}。"])
    if summary.get("error"):
        error = summary["error"]
        lines.extend(["", f"失败原因：{error['type']} · {error['detail']}"])
    replies = summary.get("model_replies") or []
    if replies:
        lines.extend(["", "## 模型回复", ""])
        plan_audit = summary.get("plan_audit") or {}  # 正式状态中的校验结果，不含回复正文。
        if plan_audit:
            lines.append(f"策略版本：`{plan_audit['strategy_version']}`。")
        validation_by_call = {attempt["call_id"]: attempt for attempt in plan_audit.get("attempts", [])}
        for reply in replies:
            checked = validation_by_call.get(reply["call_id"], {})
            result = ("；方案校验通过" if checked.get("validation") == "accepted" else
                      f"；方案校验失败：{checked.get('error', '未知原因')}" if checked else "")
            lines.append(f"- [第 {reply['sequence']} 次 · {reply['purpose']}]({reply['readable_file']}) "
                         f"(`{reply['call_id']}`{result}；[原始响应 JSON]({reply['file']}))")
    lines.extend(["", "[事件顺序](events.jsonl) · [完整结构化摘要](summary.json)", ""])
    return "\n".join(lines)


def response_review(transcript: dict) -> str:
    """把模型正文单独排版；原始响应对象仍保存在同名 JSON 文件。"""
    choices = (transcript.get("response") or {}).get("choices") or []
    message = choices[0].get("message") if choices and isinstance(choices[0], dict) else {}
    content = message.get("content") if isinstance(message, dict) else None
    content = content if isinstance(content, str) else ""
    try:
        formatted = json.dumps(json.loads(content), ensure_ascii=False, indent=2, allow_nan=False)
        language = "json"
    except (ValueError, TypeError):
        formatted, language = content or "（本次回复没有文本内容）", "text"
    longest_ticks = max((len(match.group()) for match in re.finditer(r"`+", formatted)), default=0)
    fence = "`" * max(3, longest_ticks + 1)
    sequence = transcript["sequence"]
    return "\n".join([f"# 第 {sequence} 次模型回复 · {transcript['purpose']}", "",
                      f"模型：`{transcript['model_name']}` · 调用号：`{transcript['call_id']}`", "",
                      f"{fence}{language}", formatted, fence, "",
                      f"[查看完整原始响应](./{sequence:03d}.json)", ""])


def save_run_review(path: Path, summaries: list[dict]) -> None:
    """汇总已结束的轮次；每轮审阅文件仍保留完整细节。"""
    lines = [f"# {summaries[0]['task']} 任务 · 本地运行审阅", "",
             "平台确认表示本轮协议已完成；模型决定单独列出。", "",
             "| 轮次 | 平台结果 | 模型决定 | 选中模型 | 监测行 | 方案 | 本地独立评分 |",
             "|---:|---|---|---|---:|---|---|"]
    for summary in summaries:
        decision = summary.get("decision") or {}
        monitoring = summary.get("monitoring") or {}
        score = summary.get("independent_score") or {}
        plan = summary.get("plan") or {}
        score_text = (f"{_metric(score['before'])} → {_metric(score['after'])}"
                      if score else "未设置")
        platform_status = "已确认" if summary["platform_status"] == "confirmed" else "失败"
        round_index = summary["round"]
        lines.append(f"| [{round_index}](round-{round_index:02d}/logs/review.md) | {platform_status} | "
                     f"{decision.get('result', '无')} | {decision.get('selected_artifact_id', '无')} | "
                     f"{monitoring.get('monitor_rows', '无')} | "
                     f"{plan.get('action', '无')} | {score_text} |")
    lines.extend(["", "逐轮细节位于 `round-XX/logs/review.md`；源码身份见 `source_manifest.json`。", ""])
    path.write_text("\n".join(lines), encoding="utf-8")
