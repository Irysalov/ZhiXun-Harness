"""从合法样本构造训练池，并调用原基线训练器生成续训候选。"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from .data_roles import RoundData
from .industrial import load_model, package_root
from .platform_data import write_jsonl
from .system_state import digest


CODE_FILES = ("model.py", "data.py", "train.py", "predict.py")


@dataclass(frozen=True)
class Candidate:
    """Target 的输出：候选产物、训练报告、实际选样摘要与训练池身份。"""

    directory: Path  # 本轮候选产物目录，供 SDK 上传。
    checkpoint: Path  # 训练后的 checkpoint.npz，供 Verifier 预测。
    training_report: dict  # 原训练器生成并已核对的 training.json 内容。
    pool_summary: dict  # 实际新旧选样数量及训练样本 ID。
    pool_sha256: str  # 本轮实际训练池的稳定摘要，供提交配置溯源。


def _rank(row: dict) -> bytes:
    """稳定 ID 哈希抽样；同一输入重跑得到完全相同的旧行。"""
    return hashlib.sha256(row["id"].encode("utf-8")).digest()


def build_training_pool(training_rows: list[dict], pending_rows: list[dict], state: dict,
                        plan: dict, round_index: int, parent_sha: str) -> tuple[list[dict], dict]:
    """按方案选未训新行，再从活跃父模型真实训练 ID 中回放旧行。"""
    # pending_rows 仅含本轮已下发、尚未进入任何已采纳训练历史的训练角色样本。
    pending_ids = {row["id"] for row in pending_rows}
    if plan["pool_mode"] == "all-untrained":
        selected_pending_rows = pending_rows
        selected_rounds = sorted({state["first_seen"][row["id"]] for row in pending_rows})
    else:
        # 当前轮加同一父模型下最近两轮报警，总窗口最多三轮。
        recent_alarms = [item for item in state["events"][-2:]
                         if item.get("parent_sha256") == parent_sha and
                         (item.get("supervised_level") in ("warning", "drift") or item.get("ks_alarm"))]
        selected_rounds = sorted({round_index, *(item["round"] for item in recent_alarms)})
        selected_pending_rows = [row for row in pending_rows
                                 if state["first_seen"][row["id"]] in selected_rounds]
    if not selected_pending_rows:
        raise ValueError("训练方案未选到任何父模型未训样本")

    # historical_ids 是已采纳候选实际用过的合法旧样本，不含未被采纳的训练尝试。
    historical_ids = set(state["historical_ids"])
    historical_rows = [row for row in training_rows if row["id"] in historical_ids]
    if plan["history_mode"] == "full":
        selected_historical_rows = historical_rows
    else:
        # 抽样旧行至少达到新行两倍；sampled-half 再保留至少一半合法旧池。
        replay_count = min(len(historical_rows), max(
            2 * len(selected_pending_rows),
            math.ceil(len(historical_rows) * .5) if plan["history_mode"] == "sampled-half" else 0))
        replay_ids = {row["id"] for row in sorted(historical_rows, key=_rank)[:replay_count]}
        selected_historical_rows = [row for row in historical_rows if row["id"] in replay_ids]
    pool_rows = selected_historical_rows + selected_pending_rows
    if (len({row["id"] for row in pool_rows}) != len(pool_rows) or
            not {row["id"] for row in selected_pending_rows} <= pending_ids):
        raise ValueError("训练池存在重复或未授权样本")
    return pool_rows, {"pool_mode": plan["pool_mode"], "history_mode": plan["history_mode"],
                       "warning_rounds": selected_rounds, "available_old": len(historical_rows),
                       "selected_old": len(selected_historical_rows), "pending_new": len(pending_rows),
                       "selected_new": len(selected_pending_rows),
                       "training_ids": [row["id"] for row in pool_rows]}


def train_from_parent(task_id: str, parent_checkpoint: Path, train_path: Path,
                      selection_path: Path, work_dir: Path, plan: dict,
                      round_index: int) -> tuple[Path, dict]:
    """从 SDK 当前父检查点调用原 baselines.train，并核对候选及训练报告。"""
    baseline_root = package_root(task_id)
    candidate_dir = work_dir / "candidate"
    if candidate_dir.exists():
        raise FileExistsError("候选目录已存在，不覆盖旧实验")
    trainer_env = os.environ.copy()
    trainer_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", BASELINE_CPU_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", task_id,
               "--train", str(train_path), "--validation", str(selection_path),
               "--resume", str(parent_checkpoint), "--output", str(candidate_dir),
               "--stage-id", f"sdk-round-{round_index:02d}", "--epochs", str(plan["epochs"]),
               "--learning-rate", str(plan["learning_rate"]),
               "--batch-size", str(plan["batch_size"])]
    timeout = int(os.environ.get("ZHIXUN_TRAIN_TIMEOUT", "600"))
    training_process = subprocess.run(command, cwd=baseline_root, env=trainer_env,
                                      text=True, encoding="utf-8", errors="replace",
                                      capture_output=True, timeout=timeout, check=False)
    if training_process.returncode:
        (work_dir / "trainer_failure.txt").write_text(
            f"exit_code={training_process.returncode}\n{training_process.stderr or ''}\n"
            f"{training_process.stdout or ''}", encoding="utf-8")
        raise RuntimeError(f"原训练器失败：{(training_process.stderr or training_process.stdout or '')[-1500:]}")
    training_report = json.loads((candidate_dir / "training.json").read_text(encoding="utf-8"))
    candidate_checkpoint = candidate_dir / "checkpoint.npz"
    parent_hash = "sha256:" + hashlib.sha256(parent_checkpoint.read_bytes()).hexdigest()
    candidate_hash = "sha256:" + hashlib.sha256(candidate_checkpoint.read_bytes()).hexdigest()
    source_hashes = {name: "sha256:" + hashlib.sha256((baseline_root / "baselines" / name).read_bytes()).hexdigest()
                     for name in CODE_FILES}
    config_hash = "sha256:" + hashlib.sha256((baseline_root / "baselines" / "configs" /
                                               f"{task_id}.json").read_bytes()).hexdigest()
    parent_model = load_model(task_id, str(parent_checkpoint))
    parent_steps = parent_model.meta["steps"]
    parent_epochs = parent_model.meta["epochs"]
    if (training_report.get("parent_checkpoint_sha256") != parent_hash or
            training_report.get("checkpoint_sha256") != candidate_hash or
            training_report.get("profile") != task_id or
            training_report.get("source_sha256") != source_hashes or
            training_report.get("profile_sha256") != config_hash or
            training_report.get("train_sha256") != "sha256:" + hashlib.sha256(train_path.read_bytes()).hexdigest() or
            training_report.get("validation_sha256") != "sha256:" + hashlib.sha256(selection_path.read_bytes()).hexdigest() or
            training_report.get("initial_steps") != parent_steps or
            training_report.get("initial_epochs") != parent_epochs or
            training_report.get("final_steps", 0) <= parent_steps or
            training_report.get("final_epochs") != parent_epochs + plan["epochs"] or
            training_report.get("learning_rate") != plan["learning_rate"] or
            training_report.get("batch_size") != plan["batch_size"] or
            not math.isfinite(training_report.get("training_seconds", float("nan")))):
        raise ValueError("候选训练报告未证明真实续训")
    if candidate_checkpoint.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("候选检查点超过 SDK 产物限制")
    return candidate_dir, training_report


def prepare_candidate(rnd, round_data: RoundData, state: dict, plan: dict,
                      parent_checkpoint: Path, work_dir: Path, parent_sha: str) -> Candidate:
    """把已批准方案变成一个真实续训候选。

    输入角色隔离后的 ``RoundData``、合法方案和 SDK 父检查点；
    在 ``work_dir`` 写实际训练池与 selection，调用原训练器后返回 ``Candidate``。
    候选含检查点、训练报告和选样摘要，供 Verifier 独立判断。
    """
    pool_rows, pool_summary = build_training_pool(
        round_data.training_rows, round_data.pending_training_rows, state, plan,
        rnd.round_index, parent_sha)
    train_path = work_dir / "training_pool.jsonl"
    selection_path = work_dir / "selection.jsonl"
    write_jsonl(train_path, pool_rows)
    write_jsonl(selection_path, round_data.selection_rows)
    candidate_dir, training_report = train_from_parent(
        rnd.dataset_key, parent_checkpoint, train_path, selection_path,
        work_dir, plan, rnd.round_index)
    return Candidate(candidate_dir, candidate_dir / "checkpoint.npz", training_report,
                     pool_summary, digest(pool_rows))

