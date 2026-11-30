"""从合法样本构造训练池，并调用原基线训练器生成续训候选。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

from .cnn_adaptation import DEFAULT_SINGLE_ARCHITECTURE, SINGLE_ARCHITECTURES
from .data_roles import BEARING_SNAPSHOT_ID, ENGINE_CYCLE_ID, RoundData
from .industrial import load_model, package_root
from .platform_data import write_jsonl
from .system_state import digest


CODE_FILES = ("model.py", "data.py", "train.py", "predict.py")
TRAINING_PARAMETERS = ("epochs", "learning_rate", "batch_size", "optimizer", "weight_decay",
                       "regularization", "regularization_strength", "normalization_blend")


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


def _select_rows(rows: list[dict], count: int, window_length: int | None,
                 task_id: str | None = None) -> tuple[list[dict], str]:
    """按指定数量选合法行；B/C 序列实验优先取跨设备、跨阶段的连续片段。

    ``window_length`` 为 None 时沿用单点哈希抽样。连续片段仅从传入行构成，
    因而不能越过未下发、gate 或其他未获准训练的快照；末段允许短于窗口。
    """
    if count == 0:
        return [], "none"
    if count >= len(rows):
        return rows, "all"
    if window_length is None:
        chosen = {row["id"] for row in sorted(rows, key=_rank)[:count]}
        return [row for row in rows if row["id"] in chosen], "hash"

    by_device = defaultdict(list)  # 每台可识别设备的合法时点编号与原始行。
    for row in rows:
        pattern = ENGINE_CYCLE_ID if task_id == "C" else BEARING_SNAPSHOT_ID
        match = pattern.fullmatch(row["id"])
        if match is None:
            chosen = {item["id"] for item in sorted(rows, key=_rank)[:count]}
            return [item for item in rows if item["id"] in chosen], "hash-unrecognized-id"
        device = ":".join(match.group(1, 2)) if task_id == "C" else match.group(1)
        number = int(match.group(3)) if task_id == "C" else int(match.group(2))
        by_device[device].append((number, row))

    chunks = defaultdict(list)  # (寿命阶段、设备) 到可选择的连续时点片段。
    for device, numbered_rows in by_device.items():
        ordered = sorted(numbered_rows, key=lambda item: item[0])
        position_by_id = {row["id"]: index for index, (_, row) in enumerate(ordered)}
        runs = []  # 缺少相邻合法快照时必须断开，不能借用 gate 作为窗口上下文。
        current_run = []
        previous_number = None
        for number, row in ordered:
            if current_run and number != previous_number + 1:
                runs.append(current_run)
                current_run = []
            current_run.append(row)
            previous_number = number
        if current_run:
            runs.append(current_run)
        for run in runs:
            chunk_count = max(1, len(run) // window_length)  # 尽量使每段至少容纳一个完整窗口。
            for index in range(chunk_count):
                chunk = run[index * len(run) // chunk_count:
                            (index + 1) * len(run) // chunk_count]
                midpoint = position_by_id[chunk[len(chunk) // 2]["id"]]
                stage = min(2, 3 * midpoint // len(ordered))  # 每根轴承内的早、中、晚三个阶段。
                chunks[(stage, device)].append(chunk)
    for candidates in chunks.values():
        candidates.sort(key=lambda chunk: (-len(chunk), _rank(chunk[0])))

    chosen = set()  # 轮流覆盖各设备和寿命阶段，最终行数严格等于方案要求。
    devices = sorted(by_device)
    while len(chosen) < count:
        for stage in range(3):
            for device in devices:
                candidates = chunks[(stage, device)]
                if not candidates or len(chosen) == count:
                    continue
                chunk = candidates.pop(0)
                take = min(len(chunk), count - len(chosen))
                start = (len(chunk) - take) // 2  # 最后不足一整段时仍取连续的中间片段。
                chosen.update(row["id"] for row in chunk[start:start + take])
    return [row for row in rows if row["id"] in chosen], (
        "engine-contiguous" if task_id == "C" else "bearing-contiguous")


def build_training_pool(training_rows: list[dict], pending_rows: list[dict], state: dict,
                        plan: dict, round_index: int, parent_sha: str,
                        *, task_id: str | None = None) -> tuple[list[dict], dict]:
    """按方案选未训新行，再从活跃父模型真实训练 ID 中回放旧行。"""
    replay_setting = (os.environ.get(f"ZHIXUN_{task_id}_CONTIGUOUS_REPLAY", "0")
                      if task_id in ("B", "C") else "0")  # 对应任务的连续片段选样开关。
    window_length = None  # None 表示保留现有单点哈希抽样。
    if task_id in ("B", "C") and replay_setting == "1":
        try:
            window_length = int(os.environ[f"ZHIXUN_{task_id}_SEQUENCE_LENGTH"])
        except (KeyError, ValueError) as error:
            raise ValueError(f"连续回放需要设置 {task_id} 时间窗口长度") from error
        maximum_length = 30 if task_id == "B" else 10  # B 比较 5/10/30 步，C 保留原上限。
        if not 2 <= window_length <= maximum_length:
            raise ValueError(f"{task_id} 时间窗口长度必须在 2..{maximum_length}")
    elif task_id in ("B", "C") and replay_setting != "0":
        raise ValueError(f"{task_id} 连续回放开关只能是 0 或 1")
    # pending_rows 仅含本轮已下发、尚未进入任何已采纳训练历史的训练角色样本。
    pending_ids = {row["id"] for row in pending_rows}
    if plan["pool_mode"] == "all-untrained":
        selected_pending_rows = pending_rows
        selected_rounds = sorted({state["first_seen"][row["id"]] for row in pending_rows})
    else:
        # 近期窗口仅由到达轮次决定，报警信号只供大模型参考。
        selected_rounds = list(range(max(1, round_index - 2), round_index + 1))
        selected_pending_rows = [row for row in pending_rows
                                 if state["first_seen"][row["id"]] in selected_rounds]
    if not selected_pending_rows:
        raise ValueError("训练方案未选到任何父模型未训样本")
    # 比例由模型决定；选样算法由本地实验开关选择，重复执行会选中相同行。
    selected_new_count = max(1, math.ceil(len(selected_pending_rows) * plan["new_data_fraction"]))
    selected_pending_rows, new_sampling = _select_rows(
        selected_pending_rows, selected_new_count, window_length, task_id)

    # historical_ids 是已采纳候选实际用过的合法旧样本，不含未被采纳的训练尝试。
    historical_ids = set(state["historical_ids"])
    historical_rows = [row for row in training_rows if row["id"] in historical_ids]
    old_new_ratio = plan["old_new_ratio"]  # None 表示完整合法旧池；数值表示期望旧/新数量比。
    replay_count = (len(historical_rows) if old_new_ratio is None else
                    min(len(historical_rows), math.ceil(len(selected_pending_rows) * old_new_ratio)))
    selected_historical_rows, old_sampling = _select_rows(
        historical_rows, replay_count, window_length, task_id)
    pool_rows = selected_historical_rows + selected_pending_rows
    if (len({row["id"] for row in pool_rows}) != len(pool_rows) or
            not {row["id"] for row in selected_pending_rows} <= pending_ids):
        raise ValueError("训练池存在重复或未授权样本")
    return pool_rows, {"pool_mode": plan["pool_mode"],
                       "new_data_fraction": plan["new_data_fraction"],
                       "old_new_ratio": old_new_ratio,
                       "new_sampling": new_sampling, "old_sampling": old_sampling,
                       "warning_rounds": selected_rounds, "available_old": len(historical_rows),
                       "selected_old": len(selected_historical_rows), "pending_new": len(pending_rows),
                       "selected_new": len(selected_pending_rows),
                       "training_ids": [row["id"] for row in pool_rows]}


def candidate_fingerprint(task_id: str, parent_sha: str, pool_rows: list[dict], plan: dict) -> str:
    """用父检查点、实际有序训练行和有效训练参数识别重复候选。

    ``reason``、下轮划分比例及 C 被截断前的请求轮数不改变本次训练，
    因而不参与指纹；B/C 的时间模型实验设置则会改变训练结果。
    """
    if task_id == "C" and plan.get("model_type") == "c-l-tree":
        return digest({"task": task_id, "parent_checkpoint": parent_sha,
                       "ordered_training_pool": digest(pool_rows), "model_type": "c-l-tree",
                       "boosting_rounds": plan["epochs"], "learning_rate": plan["learning_rate"]})
    model_settings = {"model_type": plan.get("model_type", "baseline-mlp")}  # 候选类型决定是否拟合 C UKF 扩展。
    if task_id in ("B", "C"):
        sequence_length = os.environ.get(f"ZHIXUN_{task_id}_SEQUENCE_LENGTH")
        model_settings = {"sequence_length": int(sequence_length) if sequence_length else None,
                          "cnn_mode": os.environ.get(f"ZHIXUN_{task_id}_CNN_MODE"),
                          "cnn_initialization": os.environ.get(
                              f"ZHIXUN_{task_id}_CNN_INITIALIZATION", "parent"),
                          "single_architecture": os.environ.get(
                              f"ZHIXUN_{task_id}_SINGLE_ARCHITECTURE", DEFAULT_SINGLE_ARCHITECTURE),
                          "degradation_features": os.environ.get(
                              f"ZHIXUN_{task_id}_DEGRADATION_FEATURES") == "1"}
    if task_id == "B":
        model_settings.update(bearing_weighting=os.environ.get("ZHIXUN_B_BEARING_WEIGHTING", "sample"),
                              history_mode=os.environ.get("ZHIXUN_B_HISTORY_MODE", "none"),
                              cnn_ablation=os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline"))
    if task_id == "C":
        model_settings["input_preprocessing"] = os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none")
        model_settings["fpt_label_mode"] = os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none")
        model_settings["continuity_policy"] = os.environ.get("ZHIXUN_C_CONTINUITY_POLICY", "strict")
        model_settings["adaptation_mode"] = os.environ.get("ZHIXUN_C_ADAPTATION_MODE", "standard")
    return digest({"task": task_id, "parent_checkpoint": parent_sha,
                   "ordered_training_pool": digest(pool_rows),
                   "training_parameters": {key: plan[key] for key in TRAINING_PARAMETERS},
                   "model_settings": model_settings})


def _train_c_tree(parent_checkpoint: Path, train_path: Path, gate_path: Path,
                  work_dir: Path, plan: dict, round_index: int, trial_index: int,
                  remaining_seconds: int | None) -> tuple[Path, dict]:
    """在独立子进程拟合 C 的 L 树，再用同一公开 gate 留下训练前后指标。"""
    from .industrial import predict_rows
    from .monitoring import metrics

    candidate_dir = work_dir / "candidate"  # 与原基线训练器共用 SDK 候选目录格式。
    if candidate_dir.exists():
        raise FileExistsError("候选目录已存在，不覆盖旧实验")
    environment = os.environ.copy()
    environment.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
    command = [sys.executable, "-B", "-m", "zhixun_sdk.c_tree", "--train", str(train_path),
               "--parent", str(parent_checkpoint), "--output", str(candidate_dir),
               "--epochs", str(plan["epochs"]), "--learning-rate", str(plan["learning_rate"]),
               "--stage-id", f"sdk-round-{round_index:02d}-trial-{trial_index:02d}"]
    timeout = int(os.environ.get("ZHIXUN_TRAIN_TIMEOUT", "600"))
    if remaining_seconds is not None:
        timeout = max(1, min(timeout, remaining_seconds - 20))
    started = time.monotonic()
    process = subprocess.run(command, cwd=work_dir, env=environment, text=True,
                             encoding="utf-8", errors="replace", capture_output=True,
                             timeout=timeout, check=False)
    if process.returncode:
        raise RuntimeError(f"C 树训练失败：{(process.stderr or process.stdout)[-1500:]}")
    checkpoint = candidate_dir / "checkpoint.npz"
    if not checkpoint.is_file() or checkpoint.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("C 树检查点缺失或超过 SDK 产物限制")
    report = json.loads((candidate_dir / "training.json").read_text(encoding="utf-8"))
    parent_model = load_model("C", str(parent_checkpoint))
    if (report.get("train_rows") != sum(bool(line) for line in train_path.read_text(
            encoding="utf-8").splitlines()) or
            report.get("initial_steps") != parent_model.meta["steps"] or
            report.get("final_steps", 0) <= parent_model.meta["steps"] or
            report.get("completed_epochs") != plan["epochs"]):
        raise ValueError("C 树训练回执与父检查点或实际训练池不一致")
    gate_rows = [json.loads(line) for line in gate_path.read_text(encoding="utf-8").splitlines() if line]
    before = metrics(gate_rows, predict_rows("C", parent_checkpoint, gate_rows), "C", [])
    after = metrics(gate_rows, predict_rows("C", checkpoint, gate_rows), "C", [])
    report.update(parent_checkpoint_sha256="sha256:" + hashlib.sha256(parent_checkpoint.read_bytes()).hexdigest(),
                  checkpoint_sha256="sha256:" + hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                  train_sha256="sha256:" + hashlib.sha256(train_path.read_bytes()).hexdigest(),
                  validation_sha256="sha256:" + hashlib.sha256(gate_path.read_bytes()).hexdigest(),
                  source_sha256={"c_tree.py": "sha256:" + hashlib.sha256(
                      (Path(__file__).parent / "c_tree.py").read_bytes()).hexdigest()},
                  validation_before=before, validation_after=after,
                  validation_rows=len(gate_rows), training_seconds=time.monotonic() - started,
                  configuration={"model_type": "c-l-tree", "parent_weights_reused": False,
                                 "epochs": plan["epochs"], "learning_rate": plan["learning_rate"],
                                 "batch_size_used": False, "optimizer_used": "HistGradientBoostingRegressor"})
    (candidate_dir / "training.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                   encoding="utf-8")
    return candidate_dir, report


def train_from_parent(task_id: str, parent_checkpoint: Path, train_path: Path,
                      selection_path: Path, work_dir: Path, plan: dict,
                      round_index: int, trial_index: int = 1,
                      remaining_seconds: int | None = None) -> tuple[Path, dict]:
    """以 SDK 父检查点为来源启动训练；核对续训或显式权重重置的真实报告。"""
    if task_id == "C" and plan.get("model_type") == "c-l-tree":
        return _train_c_tree(parent_checkpoint, train_path, selection_path, work_dir,
                             plan, round_index, trial_index, remaining_seconds)
    baseline_root = package_root(task_id)
    candidate_dir = work_dir / "candidate"
    if candidate_dir.exists():
        raise FileExistsError("候选目录已存在，不覆盖旧实验")
    trainer_env = os.environ.copy()
    trainer_env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8", BASELINE_CPU_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    trainer_env["PYTHONPATH"] = str(baseline_root.parents[1]) + os.pathsep + trainer_env.get("PYTHONPATH", "")
    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", task_id,
               "--train", str(train_path), "--validation", str(selection_path),
               "--resume", str(parent_checkpoint), "--output", str(candidate_dir),
               "--stage-id", f"sdk-round-{round_index:02d}-trial-{trial_index:02d}", "--epochs", str(plan["epochs"]),
               "--learning-rate", str(plan["learning_rate"]),
               "--batch-size", str(plan["batch_size"]),
               "--optimizer", plan["optimizer"], "--weight-decay", str(plan["weight_decay"]),
               "--regularization", plan["regularization"],
               "--regularization-strength", str(plan["regularization_strength"]),
               "--normalization-blend", str(plan["normalization_blend"])]
    sequence_length = None  # B/C 实验开关只决定对应工业模型结构，不改变大模型方案字段。
    sequence_setting = os.environ.get(f"ZHIXUN_{task_id}_SEQUENCE_LENGTH") if task_id in ("B", "C") else None
    if sequence_setting:
        sequence_length = int(sequence_setting)
        maximum_length = 30 if task_id == "B" else 10  # 训练入口与训练池抽样使用同一任务边界。
        if not 2 <= sequence_length <= maximum_length:
            raise ValueError(f"{task_id} 时间窗口长度必须在 2..{maximum_length}")
        command.extend(("--sequence-length", str(sequence_length)))
    cnn_mode = os.environ.get(f"ZHIXUN_{task_id}_CNN_MODE") if task_id in ("B", "C") else None
    if cnn_mode:
        supported = (("residual", "converted", "paper", "single", "paper-first")
                     if task_id == "B" else ("residual", "converted", "paper", "single"))
        if cnn_mode not in supported or sequence_length is None:
            raise ValueError(f"{task_id} CNN 模式不受支持，且必须指定时间窗口长度")
        command.extend(("--cnn-mode", cnn_mode))
    cnn_initialization = (os.environ.get(f"ZHIXUN_{task_id}_CNN_INITIALIZATION", "parent")
                          if task_id in ("B", "C") else "parent")  # 首次单层建网可随机初始化。
    if cnn_initialization not in ("parent", "fresh") or (
            cnn_initialization == "fresh" and not (
                (task_id == "B" and cnn_mode in ("paper", "single", "paper-first")) or
                (task_id == "C" and cnn_mode == "single"))) or (
            cnn_mode in ("single", "paper-first") and cnn_initialization != "fresh"):
        raise ValueError("随机初始化只允许 B/C 的指定 CNN 模式")
    if task_id in ("B", "C") and cnn_mode:
        command.extend(("--cnn-initialization", cnn_initialization))
    cnn_ablation = os.environ.get("ZHIXUN_B_CNN_ABLATION", "baseline")  # 论文首层消融项，默认仅基础网络。
    if task_id == "B" and cnn_mode == "paper-first":
        if cnn_ablation not in ("baseline", "log", "smooth", "afcm", "dual", "mva"):
            raise ValueError("ZHIXUN_B_CNN_ABLATION 不受支持")
        command.extend(("--cnn-ablation", cnn_ablation))
    elif task_id == "B" and cnn_ablation != "baseline":
        raise ValueError("消融项需要同时启用 B 论文首层 CNN")
    single_architecture = os.environ.get(
        f"ZHIXUN_{task_id}_SINGLE_ARCHITECTURE", DEFAULT_SINGLE_ARCHITECTURE)  # 单层 CNN 的核宽、通道、汇聚和回归头。
    if task_id in ("B", "C") and cnn_mode == "single":
        if single_architecture not in SINGLE_ARCHITECTURES:
            raise ValueError(f"{task_id} 单层 CNN 结构不受支持")
        command.extend(("--single-architecture", single_architecture))
    elif task_id in ("B", "C") and single_architecture != DEFAULT_SINGLE_ARCHITECTURE:
        raise ValueError("单层结构选项需要启用对应任务的 single CNN")
    input_preprocessing = (os.environ.get("ZHIXUN_C_INPUT_PREPROCESSING", "none")
                           if task_id == "C" else "none")  # C 的固定对照开关，不由大模型方案临时改动。
    if input_preprocessing not in ("none", "smooth", "select", "smooth-select") or (
            input_preprocessing != "none" and (task_id != "C" or cnn_mode != "single")):
        raise ValueError("C 输入预处理仅支持十点单层 CNN 的四种对照模式")
    if task_id == "C":
        command.extend(("--input-preprocessing", input_preprocessing))
        fpt_label_mode = os.environ.get("ZHIXUN_C_FPT_LABEL_MODE", "none")  # 只修改本次训练目标。
        if fpt_label_mode not in ("none", "plateau") or (
                fpt_label_mode == "plateau" and cnn_mode != "single"):
            raise ValueError("C FPT 标签只支持单层 CNN 的 plateau 实验模式")
        command.extend(("--fpt-label-mode", fpt_label_mode))
        adaptation_mode = os.environ.get("ZHIXUN_C_ADAPTATION_MODE", "standard")
        if adaptation_mode not in ("standard", "head-parent", "full-device-parent",
                                   "full-device-parent-trend", "full-device-parent-highlife"):
            raise ValueError("ZHIXUN_C_ADAPTATION_MODE 不受支持")
        command.extend(("--adaptation-mode", adaptation_mode))
    else:
        fpt_label_mode = "none"
        adaptation_mode = "standard"
    degradation_features = (task_id in ("B", "C") and
                            os.environ.get(f"ZHIXUN_{task_id}_DEGRADATION_FEATURES") == "1")
    if degradation_features:
        if sequence_length is None:
            raise ValueError(f"{task_id} 退化特征实验必须同时指定时间窗口长度")
        command.append("--degradation-features")
    bearing_weighting = (os.environ.get("ZHIXUN_B_BEARING_WEIGHTING", "sample")
                         if task_id == "B" else "sample")  # B 损失实验开关；正式默认逐样本 MSE。
    if bearing_weighting not in ("sample", "bearing-equal"):
        raise ValueError("ZHIXUN_B_BEARING_WEIGHTING 必须为 sample 或 bearing-equal")
    if task_id == "B":
        command.extend(("--bearing-weighting", bearing_weighting))
        history_mode = os.environ.get("ZHIXUN_B_HISTORY_MODE", "none")  # B 的两种长历史实验模式。
        if history_mode not in ("none", "long-history", "trajectory-similarity"):
            raise ValueError("ZHIXUN_B_HISTORY_MODE 不受支持")
        command.extend(("--history-mode", history_mode))
    else:
        history_mode = "none"
    timeout = int(os.environ.get("ZHIXUN_TRAIN_TIMEOUT", "600"))
    if remaining_seconds is not None:
        timeout = max(1, min(timeout, remaining_seconds - 20))  # 给评估和 SDK 完成帧预留时间。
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
    source_files = CODE_FILES  # 默认提交路径只校验实际参与本次训练的源码。
    if task_id == "B" and history_mode != "none":
        source_files += ("history.py",)
    if task_id == "C" and fpt_label_mode == "plateau":
        source_files += ("fpt_labels.py",)
    source_hashes = {name: "sha256:" + hashlib.sha256((baseline_root / "baselines" / name).read_bytes()).hexdigest()
                     for name in source_files}
    if task_id in ("B", "C"):
        source_hashes["cnn_adaptation.py"] = "sha256:" + hashlib.sha256(
            (baseline_root.parents[1] / "zhixun_sdk" / "cnn_adaptation.py").read_bytes()).hexdigest()
    if task_id == "B" and cnn_mode == "paper-first":
        source_hashes["bearing_paper_first.py"] = "sha256:" + hashlib.sha256(
            (baseline_root.parents[1] / "zhixun_sdk" / "bearing_paper_first.py").read_bytes()).hexdigest()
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
            training_report.get("configuration", {}).get("optimizer") != plan["optimizer"] or
            training_report.get("configuration", {}).get("weight_decay") != plan["weight_decay"] or
            training_report.get("configuration", {}).get("regularization") != plan["regularization"] or
            training_report.get("configuration", {}).get("regularization_strength") != plan["regularization_strength"] or
            training_report.get("configuration", {}).get("normalization_blend") != plan["normalization_blend"] or
            (task_id == "B" and
             training_report.get("configuration", {}).get("bearing_weighting") != bearing_weighting) or
            (task_id == "B" and training_report.get("configuration", {}).get("history_mode") != history_mode) or
            training_report.get("normalization_update", {}).get("blend") != plan["normalization_blend"] or
            (sequence_length is not None and
             training_report.get("temporal_window", {}).get("length") != sequence_length) or
            (task_id in ("B", "C") and training_report.get("configuration", {}).get("cnn_mode") != cnn_mode) or
            (task_id in ("B", "C") and cnn_mode and
             training_report.get("configuration", {}).get("cnn_initialization") != cnn_initialization) or
            (task_id == "B" and cnn_mode == "paper-first" and
             training_report.get("configuration", {}).get("cnn_ablation") != cnn_ablation) or
            (task_id in ("B", "C") and cnn_mode == "single" and
             training_report.get("configuration", {}).get("single_architecture") != single_architecture) or
            (task_id == "C" and
             training_report.get("configuration", {}).get("input_preprocessing") != input_preprocessing) or
            (task_id == "C" and
             training_report.get("configuration", {}).get("fpt_label_mode") != fpt_label_mode) or
            (task_id == "C" and
             training_report.get("configuration", {}).get("adaptation_mode") != adaptation_mode) or
            (task_id == "C" and fpt_label_mode == "plateau" and
             (training_report.get("fpt_labels", {}).get("source_train_sha256") !=
              training_report.get("train_sha256") or
              training_report.get("fpt_labels", {}).get("changed_rows", 0) <= 0)) or
            (task_id in ("B", "C") and cnn_initialization == "fresh" and
             not parent_model.meta.get("cnn_mode") and
             (training_report.get("configuration", {}).get("parent_weights_reused") is not False or
              training_report.get("temporal_window", {}).get("fresh_initialized") is not True)) or
            (degradation_features and
             training_report.get("temporal_window", {}).get("degradation_features") !=
             ["positive_excess", "negative_excess", "window_spread"]) or
            not math.isfinite(training_report.get("training_seconds", float("nan")))):
        raise ValueError("候选训练报告未证明真实续训")
    if candidate_checkpoint.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("候选检查点超过 SDK 产物限制")
    if task_id == "C" and plan.get("model_type") == "c-ukf":
        from .c_ukf import fit_extension

        # 扩展只从本候选实际训练池拟合；父 MLP 已由原训练器真正续训。
        training_rows = [json.loads(line) for line in train_path.read_text(
            encoding="utf-8").splitlines() if line]
        extension = candidate_dir / "extension.npz"
        training_report["ukf_extension"] = fit_extension(
            training_rows, load_model("C", str(candidate_checkpoint)), extension)
        training_report["ukf_extension"]["sha256"] = "sha256:" + hashlib.sha256(
            extension.read_bytes()).hexdigest()
        # 这三个模块共同决定 UKF 拟合和逐行预测，来源摘要需覆盖完整实现。
        ukf_sources = ("c_ukf.py", "c_ukf_reference.py", "c_ukf_filters.py", "c_ukf_mixture.py")
        training_report["ukf_extension"]["source_sha256"] = "sha256:" + hashlib.sha256(
            b"".join((Path(__file__).parent / name).read_bytes() for name in ukf_sources)).hexdigest()
        (candidate_dir / "training.json").write_text(
            json.dumps(training_report, ensure_ascii=False, indent=2), encoding="utf-8")
    return candidate_dir, training_report


def prepare_candidate(rnd, round_data: RoundData, state: dict, plan: dict,
                      parent_checkpoint: Path, work_dir: Path, parent_sha: str,
                      trial_index: int = 1,
                      remaining_seconds: int | None = None,
                      prepared_pool: tuple[list[dict], dict] | None = None) -> Candidate:
    """把已批准方案变成一个真实续训候选。

    输入角色隔离后的 ``RoundData``、合法方案和 SDK 父检查点；
    在 ``work_dir`` 写实际训练池与 selection，调用原训练器后返回 ``Candidate``。
    候选含检查点、训练报告和选样摘要，供 Verifier 独立判断。
    """
    pool_rows, pool_summary = prepared_pool if prepared_pool is not None else build_training_pool(
        round_data.training_rows, round_data.pending_training_rows, state, plan,
        rnd.round_index, parent_sha, task_id=rnd.dataset_key)
    trial_dir = work_dir / f"trial-{trial_index:02d}"  # 独立工作目录让多次尝试互不覆盖。
    trial_dir.mkdir()
    train_path = trial_dir / "training_pool.jsonl"
    selection_path = trial_dir / "gate.jsonl"
    write_jsonl(train_path, pool_rows)
    write_jsonl(selection_path, round_data.gate_rows)
    candidate_dir, training_report = train_from_parent(
        rnd.dataset_key, parent_checkpoint, train_path, selection_path,
        trial_dir, plan, rnd.round_index, trial_index, remaining_seconds)
    return Candidate(candidate_dir, candidate_dir / "checkpoint.npz", training_report,
                     pool_summary, digest(pool_rows))

