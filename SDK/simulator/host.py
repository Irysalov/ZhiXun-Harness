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
import subprocess
import sys
from threading import Thread
import time
import urllib.error
import urllib.request

from contest_harness.predict import Sample, normalize_output
from contest_harness.round import Round

import contest_submission
from simulator.audit import RoundAudit, save_run_review
from zhixun_sdk.industrial import (PACKAGE_NAMES, load_model, package_root, predict_rows,
                                   reset_online_prediction_state)


SDK_ROOT = Path(__file__).resolve().parents[1]
PYTRIO_MODEL_ID = "Qwen/Qwen3.8-27B"
PYTRIO_MODEL_IDS = ("Qwen/Qwen3.5-4B", PYTRIO_MODEL_ID)


def simulated_task_prompt(task_id: str, contract: dict) -> str:
    """用官方 SDK 给出的字段生成本地宿主任务介绍；请求模型时只由宿主附加一次。"""
    descriptions = {
        "A": "气体传感器漂移下的六类气体识别；预测一种气体类别。",
        "B": "轴承健康退化的剩余寿命预测；预测剩余分钟数。",
        "C": "发动机工况变化下的剩余寿命预测；预测剩余循环数。",
    }
    return (
        f"本地模拟平台任务介绍：{descriptions[task_id]}"
        f"任务类型为 {contract['task']}，主指标 {contract['metric']}，"
        f"方向为 {contract['metric_direction']}。"
        "每轮只提供截至当前的累计公开数据、标签和平台父检查点；"
        "选手须先输出本轮模型选择，再接收下一轮。"
        "从 /previous 所声明的 checkpoint.npz 真实续训；/app、/data、/previous、/state、/model 只读。"
        "训练池、候选检查点和状态副本只写 /workspace。"
        "隐藏评分数据和标签不提供给选手。正式评测限 2 核 CPU、4 GiB 内存、无 GPU。"
    )


def verify_local_sources(expected_sdk_root: Path | None = None) -> dict[str, str]:
    """核对当前运行的模拟器、选手代码和官方 SDK 均来自同一份 SDK 目录。

    ``expected_sdk_root`` 由编辑器或命令行明确指定；若启动了另一份项目，
    在读取数据和调用模型前报错。返回实际模块路径，供运行记录使用。
    """
    actual_root = SDK_ROOT.resolve()
    if expected_sdk_root is not None and Path(expected_sdk_root).resolve() != actual_root:
        raise RuntimeError(f"启动了错误的 SDK 副本：期望 {Path(expected_sdk_root).resolve()}，"
                           f"实际 {actual_root}")
    module_paths = {
        "simulator.host": Path(__file__).resolve(),
        "contest_submission": Path(contest_submission.__file__).resolve(),
        "zhixun_sdk.industrial": Path(sys.modules[predict_rows.__module__].__file__).resolve(),
        "contest_harness.round": Path(sys.modules[Round.__module__].__file__).resolve(),
    }
    expected_paths = {
        "simulator.host": actual_root / "simulator" / "host.py",
        "contest_submission": actual_root / "submission" / "contest_submission.py",
        "zhixun_sdk.industrial": actual_root / "submission" / "zhixun_sdk" / "industrial.py",
        "contest_harness.round": actual_root / "contest-harness-sdk-1.0.5" / "contest_harness" / "round.py",
    }
    for name, actual_path in module_paths.items():
        if actual_path != expected_paths[name]:
            raise RuntimeError(f"{name} 从另一份项目加载：{actual_path}；期望 {expected_paths[name]}")
    return {name: str(path) for name, path in module_paths.items()}


def source_manifest() -> dict:
    """记录本次运行使用的源码身份；只保存路径和哈希，不保存密钥或源码内容。"""
    module_paths = verify_local_sources()
    source_files = sorted((SDK_ROOT / "simulator").glob("*.py"))
    source_files += sorted((SDK_ROOT / "submission").glob("*.py"))
    source_files += sorted((SDK_ROOT / "submission" / "zhixun_sdk").rglob("*.py"))
    source_files += sorted((SDK_ROOT / "submission" / "industrial_models").rglob("*.py"))
    source_files += sorted((SDK_ROOT / "submission" / "industrial_models").rglob("*.json"))
    source_files += sorted((SDK_ROOT / "contest-harness-sdk-1.0.5" / "contest_harness").rglob("*.py"))
    hashes = {str(path.relative_to(SDK_ROOT)).replace("\\", "/"):
              hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files}
    fingerprint = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode("utf-8")).hexdigest()
    git_commit = None
    try:
        result = subprocess.run(["git", "rev-parse", "--show-toplevel", "HEAD"],
                                cwd=SDK_ROOT.parent, capture_output=True, text=True,
                                encoding="utf-8", errors="replace",
                                timeout=5, check=False)
        lines = result.stdout.splitlines()
        if result.returncode == 0 and len(lines) == 2 and Path(lines[0]).resolve() == SDK_ROOT.parent.resolve():
            git_commit = lines[1]
    except (OSError, subprocess.TimeoutExpired):
        pass
    return {"sdk_root": str(SDK_ROOT.resolve()), "entry_script": str(Path(sys.argv[0]).resolve()),
            "python_executable": str(Path(sys.executable).resolve()), "git_commit": git_commit,
            "loaded_modules": module_paths, "source_sha256": hashes, "source_fingerprint": fingerprint}


def baseline_fixture_root(task_id: str) -> Path:
    """定位模拟平台持有的原始基线资料，选手镜像不读取这个目录。"""
    return SDK_ROOT / "industrial_baselines" / PACKAGE_NAMES[task_id]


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


class _ChunkedUpload:
    """接收 SDK 1.0.5 的分块文件，并在交给候选或状态处理前核对清单。"""

    def __init__(self, kind: str, files: list[dict], directory: Path):
        """固定本次上传的文件名、大小和摘要，创建独立暂存目录。"""
        allowed = ({"checkpoint.npz", "extension.npz", "training.json", "history.jsonl"} if kind == "candidate"
                   else {"zhixun_state.json"} if kind == "state" else set())
        if not allowed or not isinstance(files, list) or not 1 <= len(files) <= 64:
            raise ValueError("上传类型或文件数量非法")
        self.manifest = {}  # 文件名到 SDK 声明的大小与 SHA；仅允许当前任务使用的文件。
        for item in files:
            if (not isinstance(item, dict) or item.get("path") not in allowed or
                    type(item.get("size_bytes")) is not int or item["size_bytes"] < 0 or
                    not isinstance(item.get("sha256"), str) or item["path"] in self.manifest):
                raise ValueError("上传清单含非法文件")
            self.manifest[item["path"]] = item
        if sum(item["size_bytes"] for item in files) > 512 * 1024 * 1024:
            raise ValueError("单次上传超过 SDK 1.0.5 的文件预算")
        self.kind = kind
        self.directory = directory
        self.directory.mkdir(parents=True)
        self.complete = False  # 只有逐文件大小与摘要全部匹配后才能用于候选或状态请求。

    def append(self, name: str, offset: int, encoded: str) -> int:
        """按声明路径和偏移追加一个块，返回当前已接收的字节数。"""
        if self.complete or name not in self.manifest or type(offset) is not int:
            raise ValueError("上传块引用了未知或已完成的文件")
        path = self.directory / name
        current_size = path.stat().st_size if path.exists() else 0
        raw = base64.b64decode(encoded, validate=True)
        if (offset != current_size or not raw or len(raw) > 64 * 1024 or
                current_size + len(raw) > self.manifest[name]["size_bytes"]):
            raise ValueError("上传块偏移或大小不符合清单")
        with path.open("ab") as stream:
            stream.write(raw)
        return current_size + len(raw)

    def finish(self) -> None:
        """逐块重新计算本地文件摘要，完成后允许对应的 SDK 请求引用。"""
        for name, item in self.manifest.items():
            path = self.directory / name
            if not path.is_file() or path.stat().st_size != item["size_bytes"]:
                raise ValueError("上传文件缺失或大小不符")
            checksum = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(64 * 1024), b""):
                    checksum.update(chunk)
            if "sha256:" + checksum.hexdigest() != item["sha256"]:
                raise ValueError("上传文件 SHA 与清单不符")
        self.complete = True


class SimulatedPlatform:
    """每次只开放一轮：严格检查 RPC 序号、候选文件和完成引用。"""

    def __init__(self, task_id: str, train_snapshots: list[list[dict]], validation: list[dict],
                 root: Path, *, model_action: str = "NoTrain", score_rows: list[dict] | None = None,
                 train_rounds: tuple[int, ...] = (), model_id: str | None = None,
                 resume: bool = False, plan_replay: Path | None = None):
        if task_id not in ("A", "B", "C") or model_action not in ("Train", "NoTrain", "InvalidPlan", "Scheduled", "Rule", "PyTRiO", "Replay"):
            raise ValueError("模拟任务或模型响应模式无效")
        if model_id is not None and model_action != "PyTRiO":
            raise ValueError("仅真实 PyTRiO 模式可指定模型 ID")
        if model_action == "PyTRiO" and model_id is not None and model_id not in PYTRIO_MODEL_IDS:
            raise ValueError("模型 ID 不在允许的 PyTRiO 列表中")
        if model_action == "PyTRiO" and not os.environ.get("PYTRIO_API_KEY"):
            raise ValueError("真实模型模式需要当前进程的 PYTRIO_API_KEY")
        if (model_action == "Replay") != (plan_replay is not None):
            raise ValueError("固定方案回放模式必须提供先前 4B 实验摘要")
        self.replay_plans = {}  # 只保存此前 4B 提出的训练参数；回放文件不含封存评分。
        if plan_replay is not None:
            source = json.loads(Path(plan_replay).read_text(encoding="utf-8"))
            if source.get("task") != task_id or source.get("model_name") != "Qwen/Qwen3.5-4B":
                raise ValueError("回放源必须是同任务真实 4B 实验")
            self.replay_plans = {int(round_number): plan
                                 for round_number, plan in source["plans"].items()}
            if (any(not 1 <= number <= 10 for number in self.replay_plans) or
                    any(plan.get("action") != "Train" for plan in self.replay_plans.values())):
                raise ValueError("回放训练方案无效")
        self.task_id = task_id
        self.train_snapshots = train_snapshots
        self.validation = validation
        self.root = Path(root)
        self.model_action = model_action
        self.model_name = ((model_id or PYTRIO_MODEL_ID) if model_action == "PyTRiO" else
                           "replay:Qwen3.5-4B" if model_action == "Replay" else "base:Qwen3.8-27B")
        self.train_rounds = train_rounds
        self.score_rows = score_rows or []
        self.score_history = []
        self.audit_summaries = []
        self._score_cache = {}
        manifest = source_manifest()
        if resume and self.root.exists():
            self._restore_run(manifest)
            return
        self.root.mkdir(parents=True, exist_ok=False)
        (self.root / "source_manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        self.artifacts = {}
        self.history = []
        self.saved_state = None
        self.parent_id = "baseline"
        original = baseline_fixture_root(task_id) / "checkpoint.npz"
        first = self.root / "artifacts" / "baseline"
        first.mkdir(parents=True)
        shutil.copyfile(original, first / "checkpoint.npz")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                      "predict_argv": ["python3", "/app/harness.py", "predict"]}
        self.artifacts[self.parent_id] = (_receipt(self.parent_id, first, descriptor), first)

    def _restore_run(self, current_manifest: dict) -> None:
        """从已确认轮次恢复模拟平台；失败轮次归档后重新下发。"""
        original_manifest = json.loads((self.root / "source_manifest.json").read_text(encoding="utf-8"))
        for path, old_hash in original_manifest["source_sha256"].items():
            if path.startswith(("submission/", "contest-harness-sdk-1.0.5/")):
                if current_manifest["source_sha256"].get(path) != old_hash:
                    raise ValueError(f"续跑期间选手代码或官方 SDK 已变化：{path}")
        baseline = self.root / "artifacts" / "baseline"
        original = baseline_fixture_root(self.task_id) / "checkpoint.npz"
        if _sha((baseline / "checkpoint.npz").read_bytes()) != _sha(original.read_bytes()):
            raise ValueError("续跑的初始检查点与当前任务不一致")
        descriptor = {"checkpoint_paths": ["checkpoint.npz"], "code_paths": [],
                      "predict_argv": ["python3", "/app/harness.py", "predict"]}
        self.artifacts = {"baseline": (_receipt("baseline", baseline, descriptor), baseline)}
        self.history = []
        self.saved_state = None
        self.parent_id = "baseline"
        for number, expected_rows in enumerate(self.train_snapshots, 1):
            round_dir = self.root / f"round-{number:02d}"
            if not round_dir.exists():
                break
            summary_path = round_dir / "logs" / "summary.json"
            summary = (json.loads(summary_path.read_text(encoding="utf-8"))
                       if summary_path.is_file() else {})
            if summary.get("platform_status") != "confirmed":
                archive = self.root / f"round-{number:02d}-failed-01"
                suffix = 1
                while archive.exists():
                    suffix += 1
                    archive = self.root / f"round-{number:02d}-failed-{suffix:02d}"
                round_dir.rename(archive)
                break
            saved_rows = [json.loads(line) for line in
                          (round_dir / "data" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            if saved_rows != [{key: row[key] for key in ("id", "inputs", "answer")}
                              for row in expected_rows]:
                raise ValueError(f"续跑第 {number} 轮累计数据与原实验不一致")
            if (summary["parent_artifact_id"] != self.parent_id or
                    summary["data"]["public_validation"] != len(self.validation)):
                raise ValueError(f"续跑第 {number} 轮父模型或 validation 不一致")
            for candidate in sorted(round_dir.glob("candidate-*")):
                receipt = _receipt(candidate.name, candidate, descriptor)
                self.artifacts[candidate.name] = (receipt, candidate)
            selected_id = summary["decision"]["selected_artifact_id"]
            if selected_id not in self.artifacts:
                raise ValueError(f"续跑第 {number} 轮选中产物不存在")
            self.parent_id = selected_id
            score = summary.get("independent_score")
            if score is not None:
                self.score_history.append({"round": number, "selected_artifact_id": selected_id,
                                           "before": score["before"], "after": score["after"]})
            self.history.append({"id": f"round-{number:02d}", "round_index": number,
                                 "selected_artifact_id": selected_id,
                                 "model_call_ids": summary["model_call_ids"]})
            self.saved_state = round_dir / "saved_state"
            self.audit_summaries.append(summary)
        if self.history and current_manifest["source_fingerprint"] != original_manifest["source_fingerprint"]:
            index = len(list(self.root.glob("resume-source-manifest-*.json"))) + 1
            (self.root / f"resume-source-manifest-{index:02d}.json").write_text(
                json.dumps(current_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    def _measure(self, artifact_id: str, directory: Path, rows: list[dict] | None = None) -> dict:
        """使用选手的工业模型预测代码与 SDK 输出形状检查来测量指定数据。"""
        rows = self.validation if rows is None else rows
        if not rows:
            return {}  # 默认没有公开 validation 时，模拟平台不制造测量分数。
        cache_key = (artifact_id, id(rows))
        if cache_key in self._score_cache:
            return self._score_cache[cache_key]
        config = json.loads((package_root(self.task_id) / "baselines" / "configs" /
                             f"{self.task_id}.json").read_text(encoding="utf-8"))
        prior = os.environ.get("CONTEST_ARTIFACT_PATH")
        checkpoint = directory / "checkpoint.npz"  # 当前平台挂载的只读产物。
        os.environ["CONTEST_ARTIFACT_PATH"] = str(checkpoint)
        try:
            context = {"dataset_key": self.task_id, "artifact_id": artifact_id}
            model = load_model(self.task_id, str(checkpoint))
            if self.task_id == "B" and model.meta.get("temporal_window_length"):
                reset_online_prediction_state()  # 时间模型的每次测量对应一个新预测进程。
                outputs = []
                for row in rows:
                    sample = Sample(config["task"], row["inputs"], context)
                    result = contest_submission.predict(sample, directory)
                    outputs.append(normalize_output(config["task"], result))
            else:
                first = Sample(config["task"], rows[0]["inputs"], context)
                normalize_output(config["task"], contest_submission.predict(first, directory))
                raw = predict_rows(self.task_id, checkpoint, rows)
                outputs = [normalize_output(config["task"], item["outputs"]) for item in raw]
            measured = _score(self.task_id, rows, outputs, config["classes"])
            self._score_cache[cache_key] = measured
            return measured
        finally:
            if prior is None:
                os.environ.pop("CONTEST_ARTIFACT_PATH", None)
            else:
                os.environ["CONTEST_ARTIFACT_PATH"] = prior

    def _pytrio_response(self, frame: dict, start: dict) -> dict:
        """模拟宿主绑定官方提示后请求选定模型，原样转交模型响应。"""
        metadata = {key: start[key] for key in ("run_id", "dataset_key", "round_index", "stage_id",
                                                "prompt_version", "task_contract") if key in start}
        official_prompt = start["prompt"] + "\n" + json.dumps(
            metadata, sort_keys=True, separators=(",", ":"), allow_nan=False)
        messages = [dict(item) for item in frame["messages"]]
        if messages[0]["role"] == "system":
            if not isinstance(messages[0].get("content"), str):
                raise ValueError("system 提示必须是文本")
            messages[0]["content"] = official_prompt + "\n\n" + messages[0]["content"]
        else:
            messages.insert(0, {"role": "system", "content": official_prompt})
        request_body = {key: value for key, value in frame.items()
                        if key not in ("type", "id", "messages")}
        request_body.update(model=self.model_name, messages=messages, stream=False)
        api_key = os.environ["PYTRIO_API_KEY"]
        base_url = os.environ.get("PYTRIO_BASE_URL", "https://pytrio.com").rstrip("/")
        request = urllib.request.Request(
            base_url + "/api/openai/v1/chat/completions",
            data=json.dumps(request_body, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"Authorization": "Bearer " + api_key, "Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(request, timeout=120) as response:
                    payload = json.load(response)
                break
            except urllib.error.HTTPError as error:
                if error.code not in (429, 502, 503, 504) or attempt == 2:
                    raise RuntimeError(f"PyTRiO 请求失败：HTTP {error.code}") from None
            except (TimeoutError, ConnectionError, urllib.error.URLError) as error:
                if attempt == 2:
                    raise RuntimeError(f"PyTRiO 请求连续三次失败：{type(error).__name__}") from None
            time.sleep(attempt + 1)
        provider_call_id = payload.get("id") if isinstance(payload, dict) else None
        if not isinstance(provider_call_id, str) or not provider_call_id or not payload.get("choices"):
            raise ValueError("PyTRiO 未返回可核对的调用 ID 或回复")
        return {"type": "model_response", "id": frame["id"],
                "call_id": "pytrio-" + provider_call_id, "response": payload}

    def _model(self, frame: dict, start: dict) -> dict:
        """按显式模式返回模拟方案，或通过 PyTRiO 请求真实 Qwen 方案。"""
        messages = frame["messages"]
        if not messages or not any(item["role"] == "user" for item in messages):
            raise ValueError("模型请求没有选手提示或证据")
        if self.model_action == "PyTRiO":
            return self._pytrio_response(frame, start)
        user = next(item["content"] for item in reversed(messages) if item["role"] == "user")
        if '"fixed_training_plan"' in user:
            content = json.dumps({"action": "Train", "reason": "确认首轮固定方案启动 CNN"},
                                 ensure_ascii=False)
        elif "本轮工业数据处理失败" in user:
            content = "已收到"
        elif self.model_action == "InvalidPlan":
            content = "不是有效的方案 JSON"
        else:
            try:
                context = json.loads(user)
            except json.JSONDecodeError:
                context = {}  # 模拟模型把校验反馈当作纠错请求，返回可执行的停止决定。
            if context.get("decision_stage") == "gate_1":
                if self.model_action == "Scheduled":
                    need_train = context["round"] in self.train_rounds
                elif self.model_action == "Rule":
                    need_train = context["evidence"]["supervised"]["level"] == "drift"
                elif self.model_action == "Replay":
                    need_train = self.replay_plans.get(context["round"], {}).get("action") == "Train"
                else:
                    need_train = self.model_action == "Train"
                content = json.dumps({"need_train": need_train,
                                      "reason": "模拟模型依据公开证据判断训练时机"}, ensure_ascii=False)
            elif "gate" in context and "attempts_remaining" in context:
                approved = (context["gate"].get("accepted") and
                            context["device_groups"].get("accepted", True))
                action = "accept" if approved else "retry" if context["attempts_remaining"] else "keep"
                content = json.dumps({"action": action,
                                      "basis": "overall" if approved else "risk",
                                      "reason": "模拟模型核对同一 gate 上的父候选对照"}, ensure_ascii=False)
            elif "diagnostic_request" in context:
                facts = context["diagnostic_request"]
                codes = list(facts["hypothesis_options"])[:1]
                content = json.dumps({"hypothesis_codes": codes, "next_adjustments": []},
                                     ensure_ascii=False)
            elif "base_training" not in context:
                content = json.dumps({"action": "NoTrain", "reason": "模拟模型按校验反馈停止尝试"},
                                     ensure_ascii=False)
            elif self.model_action == "Replay":
                # 只回放本轮首个方案；候选反馈后的再次尝试统一停止，以固定试验次数。
                plan = (None if context.get("previous_trial") else
                        self.replay_plans.get(context["round"]))
                content = json.dumps(plan or {"action": "NoTrain",
                                              "reason": "4B 原方案本轮未训练或首轮尝试已完成"},
                                     ensure_ascii=False)
            else:
                config = context["base_training"]
                if self.model_action == "Scheduled":
                    action = "Train" if context["round"] in self.train_rounds else "NoTrain"
                elif self.model_action == "Rule":
                    action = ("Train" if context["evidence"]["supervised"]["level"] == "drift"
                              else "NoTrain")
                else:
                    action = self.model_action
                content = json.dumps({"action": action,
                                      "reason": "模拟模型根据本轮可见证据形成的训练决定",
                                      "epochs": 1, "learning_rate": config["learning_rate"],
                                      "batch_size": config["batch_size"],
                                      "pool_mode": "all-untrained"}, ensure_ascii=False)
        return {"type": "model_response", "id": frame["id"],
                "call_id": f"mock-{len(self.history) + 1}-{frame['id']}",
                "response": {"choices": [{"message": {"role": "assistant", "content": content}}]}}

    def _upload(self, frame: dict, round_dir: Path, staged: _ChunkedUpload) -> tuple[dict, Path]:
        """核对父血缘、路径、大小与文件 SHA 后保存候选并返回公开测量。"""
        parent_receipt, _ = self.artifacts[self.parent_id]
        parent_sha = next(item["sha256"] for item in parent_receipt["files"]
                          if item["path"] == "checkpoint.npz")
        if (frame.get("parent_artifact_id") != self.parent_id or
                frame.get("parent_checkpoint_sha256") != parent_sha):
            raise ValueError("候选使用了错误父模型")
        descriptor = frame["artifact"]
        if (descriptor.get("checkpoint_paths") not in (["checkpoint.npz"],
                                                      ["checkpoint.npz", "extension.npz"]) or
                descriptor.get("code_paths") != [] or
                descriptor.get("predict_argv") != ["python3", "/app/harness.py", "predict"]):
            raise ValueError("候选声明与当前工业模型协议不一致")
        if staged.kind != "candidate" or not staged.complete:
            raise ValueError("候选引用了未完成的上传")
        identifier = f"candidate-{len(self.history) + 1}-{len(self.artifacts)}"
        directory = round_dir / identifier
        staged.directory.replace(directory)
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
        previous_ids = ({row["id"] for row in self.train_snapshots[index - 2]}
                        if index > 1 else set())
        audit = RoundAudit(round_dir / "logs", task=self.task_id, round_index=index,
                           model_name=self.model_name, model_action=self.model_action,
                           parent_artifact_id=self.parent_id,
                           cumulative_rows=len(self.train_snapshots[index - 1]),
                           newly_visible_rows=sum(row["id"] not in previous_ids
                                                  for row in self.train_snapshots[index - 1]),
                           validation_rows=len(self.validation))
        data_dir = round_dir / "data"
        data_dir.mkdir()
        train_path, validation_path = data_dir / "train.jsonl", data_dir / "validation.jsonl"
        for path, rows in ((train_path, self.train_snapshots[index - 1]),
                           (validation_path, self.validation)):
            with path.open("x", encoding="utf-8") as stream:
                for row in rows:
                    clean = {key: row[key] for key in ("id", "inputs", "answer")}
                    stream.write(_frame(clean))
        previous = round_dir / "previous"
        shutil.copytree(self.artifacts[self.parent_id][1], previous)
        state_mount = round_dir / "state" if self.saved_state else None
        if state_mount is not None:
            shutil.copytree(self.saved_state, state_mount)
        parent_receipt = self.artifacts[self.parent_id][0]
        parent_sha = next(item["sha256"] for item in parent_receipt["files"]
                          if item["path"] == "checkpoint.npz")
        contract = {"dataset_key": self.task_id,
                    "task": "classification" if self.task_id == "A" else "regression",
                    "metric": "macro_f1" if self.task_id == "A" else "rmse",
                    "metric_direction": "higher" if self.task_id == "A" else "lower",
                    "target_unit": "minutes" if self.task_id == "B" else
                                   "cycles" if self.task_id == "C" else "class",
                    "public_projection": {"train_path": str(train_path),
                                          "validation_path": str(validation_path),
                                          "row_fields": ["id", "inputs", "answer"],
                                          "source_metadata": False}}
        start = {"type": "start", "protocol": "contest.harness.workspace.v2",
                 "run_id": "local-simulation", "dataset_key": self.task_id, "round_index": index,
                 "stage_id": "local-pytrio" if self.model_action == "PyTRiO" else "offline-simulation",
                 "prompt": simulated_task_prompt(self.task_id, contract),
                 "prompt_version": "industrial-workspace-flexible-v3", "task_contract": contract,
                 "model_name": self.model_name, "max_output_tokens": 1024,
                 "parent_checkpoint_sha256": parent_sha, "parent_artifact": parent_receipt,
                 "artifacts": [item[0] for item in self.artifacts.values()],
                 "state_path": str(state_mount) if state_mount else None,
                 "state_sha256": self._state_sha(), "current_validation": {"metrics": self._measure(self.parent_id, previous)},
                 "resource_limits": {"artifact_upload_protocol": "chunked-v1",
                                     "artifact_bytes": 512 * 1024 * 1024,
                                     "state_bytes": 512 * 1024 * 1024,
                                     "candidate_upload_bytes_per_round": 1024 * 1024 * 1024,
                                     "state_upload_bytes_per_round": 512 * 1024 * 1024,
                                     "upload_chunk_bytes": 64 * 1024},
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
        uploads: dict[str, _ChunkedUpload] = {}  # 本轮 SDK 已开始的分块上传及完成状态。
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
                    score_after = (self._measure(self.parent_id, self.artifacts[self.parent_id][1],
                                                 self.score_rows) if self.score_rows else None)
                    if score_after is not None:
                        self.score_history.append({"round": index, "selected_artifact_id": self.parent_id,
                                                   "before": score_before, "after": score_after})
                    self.history.append({"id": f"round-{index:02d}", "round_index": index,
                                         "selected_artifact_id": self.parent_id,
                                         "model_call_ids": record["model_call_ids"]})
                    inbox.put(_frame({"type": "round_ack", "accepted": True}))
                    worker.join(timeout=30)
                    if participant_error or worker.is_alive():
                        raise RuntimeError("选手未在平台确认后正常结束")
                    self._save_audit(audit, lambda: audit.completed(record, saved, round_dir,
                                                                    score_before, score_after))
                    return record
                if frame.get("id") != sequence:
                    raise ValueError("RPC 序号错误")
                sequence += 1
                if kind == "history_request":
                    response = {"type": "history_response", "id": frame["id"],
                                "records": self.history}
                elif kind == "model_request":
                    self._observe_audit(audit.model_request, frame)
                    response = self._model(frame, start)
                    self._observe_audit(audit.model_response, response)
                    call_ids.append(response["call_id"])
                elif kind == "upload_begin_request":
                    upload_id = f"upload-{len(uploads) + 1}"
                    uploads[upload_id] = _ChunkedUpload(
                        frame.get("kind"), frame.get("files"), round_dir / "uploads" / upload_id)
                    response = {"type": "upload_begin_response", "id": frame["id"],
                                "upload_id": upload_id}
                elif kind == "upload_chunk_request":
                    staged = uploads.get(frame.get("upload_id"))
                    if staged is None:
                        raise ValueError("上传块引用了未知上传 ID")
                    offset = staged.append(frame.get("path"), frame.get("offset"),
                                           frame.get("data_base64"))
                    response = {"type": "upload_chunk_response", "id": frame["id"],
                                "offset": offset}
                elif kind == "upload_finish_request":
                    staged = uploads.get(frame.get("upload_id"))
                    if staged is None:
                        raise ValueError("上传完成帧引用了未知上传 ID")
                    staged.finish()
                    response = {"type": "upload_finish_response", "id": frame["id"],
                                "upload_id": frame["upload_id"]}
                elif kind == "candidate_request":
                    staged = uploads.get(frame.get("upload_id"))
                    if staged is None:
                        raise ValueError("候选引用了未知上传 ID")
                    response, _ = self._upload(frame, round_dir, staged)
                    self._observe_audit(audit.candidate_uploaded, response)
                elif kind == "state_request":
                    if frame.get("parent_state_sha256") != self._state_sha():
                        raise ValueError("状态保存引用了错误的轮次初始状态")
                    staged = uploads.get(frame.get("upload_id"))
                    if (staged is None or staged.kind != "state" or not staged.complete or
                            set(staged.manifest) != {"zhixun_state.json"}):
                        raise ValueError("状态引用了未完成的上传")
                    state_dir = round_dir / "saved_state"
                    staged.directory.replace(state_dir)
                    saved = state_dir
                    response = {"type": "state_response", "id": frame["id"],
                                "state_sha256": self._state_sha(state_dir)}
                    self._observe_audit(audit.state_saved, response["state_sha256"])
                else:
                    raise ValueError(f"未知协议帧：{kind}")
                inbox.put(_frame(response))
        except Exception as error:
            self._save_audit(audit, lambda: audit.failed(error))
            raise
        finally:
            inbox.put("")  # 宿主调用出错时关闭 SDK 输入，避免选手线程长期等待回执。
            if prior_work is None:
                os.environ.pop("CONTEST_WORK", None)
            else:
                os.environ["CONTEST_WORK"] = prior_work

    @staticmethod
    def _observe_audit(operation, value) -> None:
        """本地观察失败时只报告，不影响 SDK 帧交互。"""
        try:
            operation(value)
        except Exception as error:
            print(f"本地审阅事件记录失败：{type(error).__name__}: {error}", file=sys.stderr)

    def _save_audit(self, audit: RoundAudit, summary_builder) -> None:
        """本地审阅文件写入失败时报告问题，但不改变已形成的模型决定。"""
        try:
            summary = summary_builder()
            safe_summary = audit.save(summary)
            self.audit_summaries.append(safe_summary)
            save_run_review(self.root / "review.md", self.audit_summaries)
        except Exception as error:
            print(f"本地审阅记录写入失败：{type(error).__name__}: {error}", file=sys.stderr)

    def _state_sha(self, directory: Path | None = None) -> str:
        """计算模拟状态摘要；首轮用空摘要。"""
        source = self.saved_state if directory is None else directory
        if source is None:
            return ""
        return _sha((source / "zhixun_state.json").read_bytes())
