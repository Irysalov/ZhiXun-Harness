"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import (OnlineWindows, bearing_equal_weights, continuity_threshold, detected_bearing_windows,
                       read_dataset, sha256)
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import (OnlineWindows, bearing_equal_weights, continuity_threshold, detected_bearing_windows,
                      read_dataset, sha256)
import numpy as np
from zhixun_sdk.cnn_adaptation import DEFAULT_SINGLE_ARCHITECTURE, SINGLE_ARCHITECTURES

ROOT = Path(__file__).resolve().parent
PAPER_FIRST_VARIANTS = ("baseline", "log", "smooth", "afcm", "dual", "mva")


def _paper_first():
    """只在 B 论文消融模式启用时加载对应实验模块。"""
    from zhixun_sdk import bearing_paper_first
    return bearing_paper_first


def _history_tools():
    """只在长历史或轨迹相似实验启用时加载对应模块。"""
    if __package__:
        from . import history
    else:
        import history
    return history


def metrics(model, data):
    """在验证行的实际顺序中逐条预测；B 时间模型不读取验证标签建窗口。"""
    if model.meta.get("history_support", {}).get("mode") in ("long-history", "trajectory-similarity"):
        predictor = _history_tools().HistoryPredictor(model, OnlineWindows)  # 与 SDK 逐行预测使用相同的状态机。
        predicted = np.asarray([predictor.predict(row) for row in data["x"]])
    elif model.meta.get("cnn_mode"):
        stream = OnlineWindows(model.meta["temporal_window_length"], model.scale,
                               model.meta["continuity_threshold"])
        windows = np.stack([stream.push(row) for row in data["x"]])
        predicted = model.predict(data["x"], windows)
    elif model.meta.get("temporal_window_length"):
        stream = OnlineWindows(model.meta["temporal_window_length"], model.scale,
                               model.meta["continuity_threshold"])
        predicted = np.asarray([model.predict(row[None, :],
                                              stream.push(row)[None, :, :])[0]
                                for row in data["x"]])
    else:
        predicted = model.predict(data["x"])
    expected = data["y"]
    if model.meta["task"] == "classification":
        labels = predicted.argmax(axis=1)
        observed = sorted(set(expected.tolist()) | set(labels.tolist()))
        f1 = [2 * np.sum((labels == label) & (expected == label)) /
              (np.sum(labels == label) + np.sum(expected == label)) for label in observed]
        result = {"accuracy": float(np.mean(labels == expected)), "macro_f1": float(np.mean(f1))}
        if "SevereFault" in model.meta["classes"]:
            severe = model.meta["classes"].index("SevereFault")
            count = int(np.sum(expected == severe))
            result["severe_miss_rate"] = float(np.sum((expected == severe) & (labels != severe)) / count) if count else None
        return result
    error = predicted - expected
    return {"mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2)))}


def train_run(profile, train_path, validation_path, output, *, resume=None, epochs=None,
              learning_rate=None, batch_size=None, seed=None, stage_id="baseline", label_provenance=None,
              optimizer="AdamW", weight_decay=None, regularization="none",
              regularization_strength=0.0, normalization_blend=None,
              sequence_length=None, degradation_features=False, bearing_weighting="sample",
              history_mode="none", cnn_mode=None, cnn_initialization="parent",
              cnn_ablation="baseline", single_architecture=DEFAULT_SINGLE_ARCHITECTURE):
    """载入父检查点后训练候选；随机 CNN 模式如实记录权重重置与归一化来源。"""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    bearing_rul = config["profile"] == "B" and config["task"] == "regression"
    if bearing_rul and config.get("target_unit") != "minutes":
        raise ValueError("B RUL requires target_unit=minutes")
    if bearing_weighting not in ("sample", "bearing-equal") or (bearing_weighting != "sample" and not bearing_rul):
        raise ValueError("bearing-equal weighting is available only for B regression")
    if config["profile"] == "B" and config["task"] == "classification":
        if label_provenance is None:
            raise ValueError("B requires explicit label provenance; do not silently derive official health labels from RUL")
        raw = Path(label_provenance).read_bytes()
        declared = json.loads(raw)
        if not isinstance(declared, dict) or declared.get("status") not in ("draft", "approved") or not isinstance(declared.get("method"), str) or not declared["method"].strip():
            raise ValueError("label provenance requires status=draft|approved and a nonempty method")
        provenance = {"sha256": sha256(raw), "declared_status": declared["status"], "method": declared["method"]}
    classes = config.get("classes", [])
    train = read_dataset(train_path, config["task"], classes)
    validation = read_dataset(validation_path, config["task"], classes, train["paths"])
    if set(train["ids"]) & set(validation["ids"]):
        raise ValueError("training and validation sample IDs overlap")
    parent = checkpoint_digest(resume) if resume else None
    model = Model.load(resume) if resume else Model(config["task"], train["paths"], classes,
        train["x"], train["y"], hidden=config["hidden"], seed=config["seed"] if seed is None else seed,
        learning_rate=config["learning_rate"], batch_size=config["batch_size"])
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if bearing_rul and resume and model.meta.get("target_unit") != "minutes":
        raise ValueError("B RUL checkpoint must use minutes")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    if bearing_rul:
        model.meta["target_unit"] = "minutes"
    if cnn_initialization not in ("parent", "fresh") or (
            cnn_initialization == "fresh" and (not bearing_rul or cnn_mode not in ("paper", "single", "paper-first"))) or (
            cnn_mode in ("single", "paper-first") and cnn_initialization != "fresh"):
        raise ValueError("随机初始化仅适用于 B 的 CNN 实验")
    if cnn_ablation not in PAPER_FIRST_VARIANTS or (cnn_mode != "paper-first" and
                                                             cnn_ablation != "baseline"):
        raise ValueError("消融选项仅适用于论文首层 CNN")
    if single_architecture not in SINGLE_ARCHITECTURES or (
            cnn_mode != "single" and single_architecture != DEFAULT_SINGLE_ARCHITECTURE):
        raise ValueError("单层结构选项仅适用于 B single CNN")
    if model.meta.get("cnn_mode") and model.meta.get("cnn_initialization", "parent") != cnn_initialization:
        raise ValueError("CNN 后续轮次必须沿用父检查点的初始化模式")
    migration_delta = None  # 新 CNN 初次迁移前后，同一输入的最大预测差值。
    defer_single_init = (cnn_mode == "single" and model.meta["format"] == "contest.cpu-mlp.v1")  # 先取训练池统计量，再创建单层随机网络。
    if cnn_mode is not None:
        if not bearing_rul or not resume or sequence_length is None or degradation_features or history_mode != "none":
            raise ValueError("B CNN 需要 B 父检查点和窗口长度，不能叠加旧时间或历史分支")
        parent_preview = model.predict(train["x"][:min(len(train["x"]), 32)])
        migrated = False if defer_single_init else model.enable_cnn(
            cnn_mode, sequence_length, cnn_ablation, single_architecture)
        if migrated and cnn_initialization == "parent":
            migrated_preview = model.predict(train["x"][:len(parent_preview)])
            migration_delta = float(np.max(np.abs(parent_preview - migrated_preview)))
            if migration_delta > 1e-8:
                raise ValueError("CNN 迁移改变了父模型预测")
    elif model.meta.get("cnn_mode"):
        raise ValueError("续训 CNN 父检查点须声明相同 CNN 模式")
    if sequence_length is not None and cnn_mode is None:
        if not bearing_rul or not resume:
            raise ValueError("B sequence mode requires a B parent checkpoint")
        migrated = model.enable_temporal_window(sequence_length)
    elif cnn_mode is None:
        migrated = False
        if model.meta.get("temporal_window_length"):
            sequence_length = model.meta["temporal_window_length"]
    if degradation_features and sequence_length is None:
        raise ValueError("B degradation features require a temporal parent")
    if history_mode not in ("none", "long-history", "trajectory-similarity") or (
            history_mode != "none" and (not bearing_rul or sequence_length is None)):
        raise ValueError("B history mode requires a B temporal parent")
    degradation_migrated = model.enable_degradation_features() if degradation_features else False
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    if weight_decay is None:
        weight_decay = .01 if optimizer == "AdamW" else 0.0
    model.meta["optimizer"] = optimizer  # AdamW 为新续训默认值；旧 checkpoint 的矩状态继续继承。
    model.meta["weight_decay"] = weight_decay  # AdamW 对原权重及可选时间分支权重作衰减。
    model.meta["regularization"] = regularization  # none、l2 或 A 分类任务可用的 kl。
    model.meta["regularization_strength"] = regularization_strength  # 正则化项的损失权重。
    if optimizer == "Adam" and weight_decay != 0:
        raise ValueError("Adam does not use decoupled weight decay")
    if regularization == "kl" and (config["task"] != "classification" or not resume):
        raise ValueError("KL regularization requires a classification parent checkpoint")
    if regularization == "none" and regularization_strength:
        raise ValueError("regularization strength requires l2 or kl")
    parent_model = Model.load(resume) if regularization == "kl" else None  # 教师分布固定为本轮父模型。
    model.validate()
    count = config["epochs"] if epochs is None else epochs
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("epochs must be in 1..10000")
    initial_steps, initial_epochs = model.meta["steps"], model.meta["epochs"]
    validation_before = metrics(model, validation)
    model.meta.pop("history_support", None)  # 训练中的逐 epoch 指标只看新候选主体，旧参考库不参与。
    started = time.monotonic()
    # 无证据时沿用父统计量；Harness 可指定混合比例生成自适应候选。
    blend = 0.0 if normalization_blend is None else normalization_blend
    if cnn_initialization == "fresh" and blend != 1:
        raise ValueError("从头初始化实验必须从本轮合法训练池计算归一化")
    normalization_rows = train["x"]  # 通常使用原始特征；消融实验改用网络实际收到的特征。
    if cnn_mode == "paper-first":
        preliminary_threshold, _ = continuity_threshold(train["ids"], train["x"], model.scale)
        preliminary_windows = detected_bearing_windows(
            train["ids"], train["x"], sequence_length, model.scale, preliminary_threshold)
        normalization_rows = _paper_first().scaler_rows(
            model, train["x"], preliminary_windows)
    normalization_update = model.adapt_normalization(normalization_rows, train["y"], blend)
    fresh_initialized = cnn_initialization == "fresh" and (migrated or defer_single_init)
    if defer_single_init:
        model.enable_cnn("single", sequence_length, "baseline",
                         single_architecture)  # 新统计量已算好，再创建随机网络。
    elif fresh_initialized and cnn_mode == "paper":
        from zhixun_sdk.cnn_adaptation import initialize_paper_from_scratch
        initialize_paper_from_scratch(model)
    sequence_diagnostics = None  # 时间分支的续接门槛仅用合法训练池标定。
    train_windows = None  # 每个窗口末端严格对应当前行的监督标签。
    if sequence_length is not None:
        threshold, sequence_diagnostics = continuity_threshold(
            train["ids"], train["x"], model.scale)
        model.meta["continuity_threshold"] = threshold
        train_windows = detected_bearing_windows(
            train["ids"], train["x"], sequence_length, model.scale, threshold)
    if cnn_mode == "paper-first" and cnn_ablation == "afcm":
        afcm_summary = _paper_first().fit_afcm(model, train["x"], train_windows, train["y"])
    else:
        afcm_summary = {}
    train_weights = None  # 默认逐样本 MSE；实验模式才按轴承行数重新加权。
    bearing_counts = {}  # 记录本轮训练池各轴承行数，便于复核权重来源。
    if bearing_weighting == "bearing-equal":
        train_weights, bearing_counts = bearing_equal_weights(train["ids"])
    records = []
    for _ in range(count):
        loss = model.fit(train["x"], train["y"], 1, parent_model=parent_model,
                         windows=train_windows, sample_weights=train_weights,
                         sample_ids=train["ids"])[0]
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": metrics(model, validation)})
    if not records:
        raise ValueError("at least one training epoch is required")
    history_summary = ({"mode": "none"} if history_mode == "none" else
                       _history_tools().fit_history_support(model, train["ids"], train["x"],
                                                            train["y"], history_mode, OnlineWindows))
    records[-1]["validation"] = metrics(model, validation)
    duration = time.monotonic() - started
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".baseline-", dir=output.parent) as temporary:
        staging = Path(temporary) / "result"
        staging.mkdir(mode=0o700)
        checkpoint = staging / "checkpoint.npz"
        model.save(checkpoint)
        report = {"format": "contest.cpu-baseline-report.v1", "profile": config["profile"], "task": config["task"],
                  "purpose": "development_reference", "official_scoring_ready": False, "device": "cpu", "cpu_threads_requested": _THREADS,
                  "numpy_version": np.__version__, "python_version": platform.python_version(), "machine": platform.machine(), "stage_id": stage_id, "seed": model.meta["seed"],
                  "parameter_count": model.meta["parameter_count"], "input_features": len(model.meta["paths"]),
                  "train_rows": len(train["ids"]), "validation_rows": len(validation["ids"]),
                  "train_sha256": train["sha256"], "validation_sha256": validation["sha256"],
                  "profile_sha256": sha256(config_raw), "parent_checkpoint_sha256": parent,
                  "checkpoint_sha256": checkpoint_digest(checkpoint), "initial_steps": initial_steps,
                  "initial_epochs": initial_epochs, "final_steps": model.meta["steps"], "final_epochs": model.meta["epochs"],
                  "training_seconds": duration, "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                  "validation_before": validation_before, "validation_after": records[-1]["validation"],
                  "normalization_update": normalization_update,
                  "history_support": history_summary,
                  "bearing_weighting": {"mode": ("sample" if bearing_weighting == "bearing-equal" and
                                                  not bearing_counts else bearing_weighting),
                                        "requested_mode": bearing_weighting,
                                        "bearing_counts": bearing_counts},
                  "paper_first": {"variant": cnn_ablation if cnn_mode == "paper-first" else None,
                                  "afcm": afcm_summary,
                                  "augmentation_count": model.meta.get("last_augmentation_count", 0)},
                  "temporal_window": {"length": sequence_length,
                                      "migrated_from_parent": migrated and cnn_initialization == "parent",
                                      "fresh_initialized": fresh_initialized,
                                      "cnn_mode": cnn_mode, "migration_max_prediction_delta": migration_delta,
                                      "degradation_features": model.meta.get("degradation_features"),
                                      "degradation_migrated_from_parent": degradation_migrated,
                                      "continuity_threshold": model.meta.get("continuity_threshold"),
                                      "calibration": sequence_diagnostics},
                  "configuration": {"hidden": model.meta["hidden"], "activation": "tanh", "optimizer": optimizer,
                      "weight_decay": weight_decay, "regularization": regularization,
                      "regularization_strength": regularization_strength,
                      "adam_beta1": .9, "adam_beta2": .999, "adam_epsilon": 1e-8, "gradient_clip_norm": 5.0,
                      "feature_clip": [-10.0, 10.0],
                      "normalization": ("training_pool_blend" if blend else
                                        "parent_checkpoint_fixed" if resume else "initial_training_mean_std"),
                      "normalization_blend": blend,
                      "sequence_length": sequence_length,
                      "cnn_mode": cnn_mode,
                      "cnn_ablation": cnn_ablation,
                      "single_architecture": (single_architecture if cnn_mode == "single" else None),
                      "cnn_initialization": cnn_initialization,
                      "parent_weights_reused": cnn_initialization == "parent" or not fresh_initialized,
                      "bearing_weighting": bearing_weighting,
                      "history_mode": history_mode,
                      "degradation_features": model.meta.get("degradation_features"),
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {**{name: sha256((ROOT / name).read_bytes()) for name in
                                    ("model.py", "data.py", "train.py", "predict.py")},
                                    **({"history.py": sha256((ROOT / "history.py").read_bytes())}
                                       if history_mode != "none" else {}),
                                    "cnn_adaptation.py": sha256((ROOT.parents[2] / "zhixun_sdk" /
                                                                  "cnn_adaptation.py").read_bytes()),
                                    **({"bearing_paper_first.py": sha256((ROOT.parents[2] / "zhixun_sdk" /
                                                                          "bearing_paper_first.py").read_bytes())}
                                       if cnn_mode == "paper-first" else {})},
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        if bearing_rul:
            report.update(target_unit="minutes", target_origin="remaining_time_from_lifecycle",
                target_definition="(last_snapshot - current_snapshot) * 1 minute; last observed snapshot has RUL 0")
        (staging / "training.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
        with (staging / "history.jsonl").open("w") as stream:
            for record in records:
                stream.write(json.dumps({"stage_id": stage_id, "seed": model.meta["seed"], **record}, allow_nan=False) + "\n")
        os.replace(staging, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True, help="A, B, C or explicit profile JSON")
    parser.add_argument("--train", required=True)
    parser.add_argument("--validation", required=True)
    parser.add_argument("--output", required=True)
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument("--resume", help="Previous round checkpoint; preserve weights, Adam, normalization and epoch")
    continuation.add_argument("--from-baseline", help="Official/reference starting checkpoint; identical continuation semantics")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--optimizer", choices=("AdamW", "Adam"), default="AdamW")
    parser.add_argument("--weight-decay", type=float)
    parser.add_argument("--regularization", choices=("none", "l2", "kl"), default="none")
    parser.add_argument("--regularization-strength", type=float, default=0.0)
    parser.add_argument("--normalization-blend", type=float,
                        help="0=固定父统计量，1=采用本次训练池统计量；默认 0")
    parser.add_argument("--sequence-length", type=int,
                        help="仅 B：从父模型迁移并续训因果时间分支，窗口长度 2..30")
    parser.add_argument("--cnn-mode", choices=("residual", "converted", "paper", "single", "paper-first"),
                        help="仅 B：残差分支、首层迁移、10 点三层或单层 CNN")
    parser.add_argument("--cnn-ablation", choices=PAPER_FIRST_VARIANTS, default="baseline",
                        help="仅 B 论文首层实验：单独启用一项预处理或训练消融")
    parser.add_argument("--single-architecture", choices=tuple(SINGLE_ARCHITECTURES),
                        default=DEFAULT_SINGLE_ARCHITECTURE,
                        help="仅 B single 模式：核宽×通道数、均值/展平和回归头宽度")
    parser.add_argument("--cnn-initialization", choices=("parent", "fresh"), default="parent",
                        help="三层 CNN 首次转换时继承父权重，或显式从随机权重开始")
    parser.add_argument("--degradation-features", action="store_true",
                        help="仅 B：在因果时间分支上迁移短窗口退化特征")
    parser.add_argument("--bearing-weighting", choices=("sample", "bearing-equal"), default="sample",
                        help="仅 B：逐样本 MSE 或每根轴承总贡献相同的加权 MSE")
    parser.add_argument("--history-mode", choices=("none", "long-history", "trajectory-similarity"),
                        default="none", help="仅 B 时间模型：长预测历史校正或训练轨迹相似匹配")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required only for historical B classification profiles: JSON with status and method")
    args = parser.parse_args()
    if args.epochs is not None and not 1 <= args.epochs <= 10000:
        parser.error("epochs must be in 1..10000")
    report = train_run(args.profile, args.train, args.validation, args.output, resume=args.resume or args.from_baseline,
        epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size, seed=args.seed,
        stage_id=args.stage_id, label_provenance=args.label_provenance,
        optimizer=args.optimizer, weight_decay=args.weight_decay,
        regularization=args.regularization,
        regularization_strength=args.regularization_strength,
        normalization_blend=args.normalization_blend,
        sequence_length=args.sequence_length, degradation_features=args.degradation_features,
        bearing_weighting=args.bearing_weighting, history_mode=args.history_mode,
        cnn_mode=args.cnn_mode, cnn_initialization=args.cnn_initialization,
        cnn_ablation=args.cnn_ablation, single_architecture=args.single_architecture)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
