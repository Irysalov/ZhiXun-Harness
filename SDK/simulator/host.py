"""按官方 workspace.v2 的 JSONL 帧顺序模拟宿主、模型网关与测量。"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import os
from pathlib import Path
from queue import Queue
import shutil
from threading import Thread

from contest_harness.predict import Sample, normalize_output
from contest_harness.round import Round

import contest_submission
from zhixun_sdk.industrial import package_root, predict_rows


def _sha(raw: bytes) -> str:
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def _frame(value: dict) -> str:
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n"


class _Reader:
    """给 SDK 的 read_frame 提供阻塞式逐行输入。"""

    def __init__(self, queue: Queue):
        self.queue = queue

    def readline(self):
        return self.queue.get(timeout=600)


class _Writer:
    """每次写入一帧立即转给宿主，不等待 EOF。"""

    def __init__(self, queue: Queue):
        self.queue = queue

    def write(self, value: str):
        self.queue.put(value)

    def flush(self):
        pass


def _receipt(artifact_id: str, directory: Path, descriptor: dict) -> dict:
    """生成与 SDK restore_artifact 一致的文件 SHA 清单。"""
    files = [{"path": item.relative_to(directory).as_posix(), "sha256": _sha(item.read_bytes()),
              "size_bytes": item.stat().st_size}
             for item in sorted(directory.rglob("*")) if item.is_file()]
    encoded = json.dumps({"files": files, "artifact": descriptor}, allow_nan=False,
                         sort_keys=True, separators=(",", ":")).encode()
    return {"artifact_id": artifact_id, "artifact_sha256": _sha(encoded),
            "artifact": descriptor, "files": files}


def _score(task_id: str, rows: list[dict], outputs: list[dict], classes: list[str]) -> dict:
    """宿主独立计算公开验证主指标，不引用选手的 Verifier。"""
    if task_id == "A":
        expected = [row["answer"] for row in rows]
        predicted = [max(output["outputs"], key=lambda item: item["score"])["label"] for output in outputs]
        f1 = []
        for label in classes:
            tp = sum(a == label and p == label for a, p in zip(expected, predicted))
            a_count = expected.count(label)
            p_count = predicted.count(label)
            f1.append(2 * tp / (a_count + p_count) if a_count + p_count else 0)
        return {"macro_f1": sum(f1) / len(classes)}
    errors = [output["outputs"]["value"] - row["answer"] for row, output in zip(rows, outputs)]
    return {"rmse": math.sqrt(sum(value * value for value in errors) / len(errors))}


class SimulatedPlatform:
    """每次只开放一轮：严格检查 RPC 序号、候选文件和完成引用。"""

    def __init__(self, task_id: str, train_snapshots: list[list[dict]], validation: list[dict],
                 root: Path, *, model_action: str = "NoTrain", score_rows: list[dict] | None = None,
                 train_rounds: tuple[int, ...] = ()):
        if task_id not in ("A", "B", "C") or model_action not in ("Train", "NoTrain", "InvalidPlan", "Scheduled"):
            raise ValueError("模拟任务或模型响应模式无效")
        self.task_id = task_id
        self.train_snapshots = train_snapshots
        self.validation = validation
        self.root = Path(root)
        self.model_action = model_action
        self.train_rounds = train_rounds
        self.score_rows = score_rows or []
        self.score_history = []
        self._score_cache = {}
        self.root.mkdir(parents=True, exist_ok=False)
        self.artifacts = {}
        self.history = []
        self.saved_state = None
        self.parent_id = "baseline"
        original = package_root(task_id) / "checkpoint.npz"
        first = self.root / "artifacts" / "baseline"
        first.mkdir(parents=True)
        shutil.copyfile(original, first / "checkpoint.npz")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                      "predict_argv": ["python3", "/app/harness.py", "predict"]}
        self.artifacts[self.parent_id] = (_receipt(self.parent_id, first, descriptor), first)

    def _measure(self, artifact_id: str, directory: Path, rows: list[dict] | None = None) -> dict:
        """使用选手的工业模型预测代码与 SDK 输出形状检查来测量指定数据。"""
        rows = self.validation if rows is None else rows
        cache_key = (artifact_id, id(rows))
        if cache_key in self._score_cache:
            return self._score_cache[cache_key]
        config = json.loads((package_root(self.task_id) / "baselines" / "configs" /
                             f"{self.task_id}.json").read_text(encoding="utf-8"))
        prior = os.environ.get("CONTEST_ARTIFACT_PATH")
        os.environ["CONTEST_ARTIFACT_PATH"] = str(directory / "checkpoint.npz")
        try:
            context = {"dataset_key": self.task_id, "artifact_id": artifact_id}
            first = Sample(config["task"], rows[0]["inputs"], context)
            normalize_output(config["task"], contest_submission.predict(first, directory))
            raw = predict_rows(self.task_id, directory / "checkpoint.npz", rows)
            outputs = [normalize_output(config["task"], item["outputs"]) for item in raw]
            measured = _score(self.task_id, rows, outputs, config["classes"])
            self._score_cache[cache_key] = measured
            return measured
        finally:
            if prior is None:
                os.environ.pop("CONTEST_ARTIFACT_PATH", None)
            else:
                os.environ["CONTEST_ARTIFACT_PATH"] = prior

    def _model(self, frame: dict) -> dict:
        """以结构化假回复替代收费 Qwen，只测试调用帧和方案解析。"""
        messages = frame["messages"]
        if not messages or messages[0]["role"] != "system" or not any(item["role"] == "user" for item in messages):
            raise ValueError("模型请求没有选手提示或证据")
        user = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        if "本轮工业数据处理失败" in user:
            content = "已收到"
        elif self.model_action == "InvalidPlan":
            content = "不是有效的方案 JSON"
        else:
            context = json.loads(user)
            if "base_training" not in context:
                content = json.dumps({"action": "NoTrain", "reason": "模拟模型修复了证据不足时的方案"},
                                     ensure_ascii=False)
            else:
                config = context["base_training"]
                action = ("Train" if context["round"] in self.train_rounds else "NoTrain"
                          if self.model_action == "Scheduled" else self.model_action)
                if context["evidence"]["supervised"]["level"] == "insufficient":
                    action = "NoTrain"
                content = json.dumps({"action": action,
                                      "reason": "模拟模型根据本轮可见证据形成的训练决定",
                                      "epochs": 1, "learning_rate": config["learning_rate"],
                                      "batch_size": config["batch_size"],
                                      "pool_mode": "all-untrained", "history_mode": "full"}, ensure_ascii=False)
        return {"type": "model_response", "id": frame["id"],
                "call_id": f"mock-{len(self.history) + 1}-{frame['id']}",
                "response": {"choices": [{"message": {"role": "assistant", "content": content}}]}}

    def _upload(self, frame: dict, round_dir: Path) -> tuple[dict, Path]:
        """核对父血缘、路径、大小与文件 SHA 后保存候选并返回公开测量。"""
        parent_receipt, _ = self.artifacts[self.parent_id]
        parent_sha = next(item["sha256"] for item in parent_receipt["files"]
                          if item["path"] == "checkpoint.npz")
        if (frame.get("parent_artifact_id") != self.parent_id or
                frame.get("parent_checkpoint_sha256") != parent_sha):
            raise ValueError("候选使用了错误父模型")
        descriptor = frame["artifact"]
        if (descriptor.get("checkpoint_paths") != ["checkpoint.npz"] or
                descriptor.get("code_paths") != [] or
                descriptor.get("predict_argv") != ["python3", "/app/harness.py", "predict"]):
            raise ValueError("候选声明与当前工业模型协议不一致")
        files = frame.get("files")
        if not isinstance(files, list) or not 1 <= len(files) <= 64:
            raise ValueError("候选文件数量非法")
        identifier = f"candidate-{len(self.history) + 1}-{len(self.artifacts)}"
        directory = round_dir / identifier
        directory.mkdir()
        total = 0
        for item in files:
            name = item.get("path")
            if name not in ("checkpoint.npz", "training.json", "history.jsonl"):
                raise ValueError("候选含未声明的额外文件")
            raw = base64.b64decode(item["data_base64"], validate=True)
            total += len(raw)
            if total > 64 * 1024 * 1024 or (directory / name).exists():
                raise ValueError("候选大小超限或路径重复")
            (directory / name).write_bytes(raw)
        if not (directory / "checkpoint.npz").is_file():
            raise ValueError("候选缺少检查点")
        report = json.loads((directory / "training.json").read_text(encoding="utf-8"))
        if (report.get("parent_checkpoint_sha256") != parent_sha or
                report.get("checkpoint_sha256") != _sha((directory / "checkpoint.npz").read_bytes()) or
                report.get("final_steps", 0) <= report.get("initial_steps", 0)):
            raise ValueError("候选没有可核验的父检查点续训记录")
        receipt = _receipt(identifier, directory, descriptor)
        self.artifacts[identifier] = (receipt, directory)
        return {"type": "candidate_response", "id": frame["id"], "artifact_id": identifier,
                "summary": {"metrics": self._measure(identifier, directory)}}, directory

    def run_round(self, index: int) -> dict:
        """下发本轮公开投影；收到 round_complete 和合法引用后才返回。"""
        if index != len(self.history) + 1:
            raise ValueError("不得跳过或重复下发轮次")
        score_before = self._measure(self.parent_id, self.artifacts[self.parent_id][1], self.score_rows) if self.score_rows else None
        round_dir = self.root / f"round-{index:02d}"
        round_dir.mkdir()
        train_path, validation_path = round_dir / "train.jsonl", round_dir / "validation.jsonl"
        for path, rows in ((train_path, self.train_snapshots[index - 1]),
                           (validation_path, self.validation)):
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    clean = {key: row[key] for key in ("id", "inputs", "answer")}
                    stream.write(_frame(clean))
        previous = round_dir / "previous"
        shutil.copytree(self.artifacts[self.parent_id][1], previous)
        parent_receipt = self.artifacts[self.parent_id][0]
        parent_sha = next(item["sha256"] for item in parent_receipt["files"]
                          if item["path"] == "checkpoint.npz")
        contract = {"dataset_key": self.task_id,
                    "task": "classification" if self.task_id == "A" else "regression",
                    "metric": "macro_f1" if self.task_id == "A" else "rmse",
                    "metric_direction": "higher" if self.task_id == "A" else "lower",
                    "public_projection": {"train_path": str(train_path),
                                          "validation_path": str(validation_path),
                                          "row_fields": ["id", "inputs", "answer"],
                                          "source_metadata": False}}
        start = {"type": "start", "protocol": "contest.harness.workspace.v2",
                 "run_id": "local-simulation", "dataset_key": self.task_id, "round_index": index,
                 "stage_id": "offline-simulation", "prompt": "只使用当前公开数据与父模型改进工业模型。",
                 "prompt_version": "industrial-workspace-flexible-v3", "task_contract": contract,
                 "model_name": "base:Qwen3.8-27B", "max_output_tokens": 1024,
                 "parent_checkpoint_sha256": parent_sha, "parent_artifact": parent_receipt,
                 "artifacts": [item[0] for item in self.artifacts.values()],
                 "state_path": str(self.saved_state) if self.saved_state else None,
                 "state_sha256": self._state_sha(), "current_validation": {"metrics": self._measure(self.parent_id, previous)},
                 "resource_limits": {"candidate_upload_bytes_per_round": 64 * 1024 * 1024},
                 "wall_seconds": 600}
        inbox, outbox = Queue(), Queue()
        inbox.put(_frame(start))
        participant_error = []
        work = round_dir / "workspace"
        work.mkdir()
        prior_work = os.environ.get("CONTEST_WORK")
        os.environ["CONTEST_WORK"] = str(work)

        def participant():
            try:
                rnd = Round.start(_Reader(inbox), _Writer(outbox))
                rnd.parent.root = previous  # 本地挂载路径；官方运行时 SDK 默认读取 /previous。
                contest_submission.train(rnd)
            except Exception as exc:
                participant_error.append(exc)
                outbox.put(_frame({"type": "round_failed", "error": type(exc).__name__,
                                   "detail": str(exc)}))

        worker = Thread(target=participant, daemon=True)
        worker.start()
        sequence = 0
        call_ids = []
        saved = None
        try:
            while True:
                frame = json.loads(outbox.get(timeout=600))
                kind = frame.get("type")
                if kind == "round_failed":
                    raise RuntimeError(f"选手轮次失败：{frame['detail']}")
                if kind == "round_complete":
                    record = frame["record"]
                    if (not record["model_call_ids"] or
                            not set(record["model_call_ids"]) <= set(call_ids) or
                            record["selected_artifact_id"] not in self.artifacts or
                            not set(record["history_ids"]) <= {item["id"] for item in self.history}):
                        raise ValueError("完成帧引用了未知模型调用、历史或产物")
                    if saved is not None:
                        self.saved_state = saved
                    self.parent_id = record["selected_artifact_id"]
                    if self.score_rows:
                        self.score_history.append({"round": index, "selected_artifact_id": self.parent_id,
                                                   "before": score_before,
                                                   "after": self._measure(self.parent_id,
                                                                          self.artifacts[self.parent_id][1],
                                                                          self.score_rows)})
                    self.history.append({"id": f"round-{index:02d}", "round_index": index,
                                         "selected_artifact_id": self.parent_id,
                                         "model_call_ids": record["model_call_ids"]})
                    inbox.put(_frame({"type": "round_ack", "accepted": True}))
                    worker.join(timeout=30)
                    if participant_error or worker.is_alive():
                        raise RuntimeError("选手未在平台确认后正常结束")
                    return record
                if frame.get("id") != sequence:
                    raise ValueError("RPC 序号错误")
                sequence += 1
                if kind == "history_request":
                    response = {"type": "history_response", "id": frame["id"],
                                "records": self.history}
                elif kind == "model_request":
                    response = self._model(frame)
                    call_ids.append(response["call_id"])
                elif kind == "candidate_request":
                    response, _ = self._upload(frame, round_dir)
                elif kind == "state_request":
                    if frame.get("parent_state_sha256") != self._state_sha():
                        raise ValueError("状态保存引用了错误的轮次初始状态")
                    state_dir = round_dir / "saved_state"
                    state_dir.mkdir(exist_ok=False)
                    if len(frame.get("files", [])) != 1:
                        raise ValueError("状态必须包含一份本轮状态文件")
                    for item in frame["files"]:
                        if item["path"] != "zhixun_state.json":
                            raise ValueError("状态包含未声明的文件")
                        (state_dir / item["path"]).write_bytes(base64.b64decode(item["data_base64"], validate=True))
                    saved = state_dir
                    response = {"type": "state_response", "id": frame["id"],
                                "state_sha256": self._state_sha(state_dir)}
                else:
                    raise ValueError(f"未知协议帧：{kind}")
                inbox.put(_frame(response))
        finally:
            if prior_work is None:
                os.environ.pop("CONTEST_WORK", None)
            else:
                os.environ["CONTEST_WORK"] = prior_work

    def _state_sha(self, directory: Path | None = None) -> str:
        """计算模拟状态摘要；首轮用空摘要。"""
        source = self.saved_state if directory is None else directory
        if source is None:
            return ""
        return _sha((source / "zhixun_state.json").read_bytes())
