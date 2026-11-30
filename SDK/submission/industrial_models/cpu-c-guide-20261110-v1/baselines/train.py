"""Train or continue a CPU baseline from public train/validation JSONL only."""
import argparse
from datetime import datetime, timezone
import json
import os
import platform
from pathlib import Path
import re
import tempfile
import time

try:
    from .model import Model, checkpoint_digest, _THREADS
    from .data import (PREPROCESSING_MODES, build_preprocessing, continuity_threshold,
                       detected_engine_windows, model_input_stream, prepare_model_input,
                       read_dataset, sha256, transform_raw_window)
except ImportError:
    from model import Model, checkpoint_digest, _THREADS
    from data import (PREPROCESSING_MODES, build_preprocessing, continuity_threshold,
                      detected_engine_windows, model_input_stream, prepare_model_input,
                      read_dataset, sha256, transform_raw_window)
import numpy as np

from zhixun_sdk.cnn_adaptation import DEFAULT_SINGLE_ARCHITECTURE, SINGLE_ARCHITECTURES

ROOT = Path(__file__).resolve().parent
_ENGINE_CYCLE_ID = re.compile(r"^(fd\d+)_train_u(\d+)_c(\d+)$")
ADAPTATION_MODES = ("standard", "head-parent", "full-device-parent",
                    "full-device-parent-trend", "full-device-parent-highlife")


def c_adaptation_inputs(sample_ids, mode):
    """从合法训练池的公开 ID 构造设备等权和同机五循环配对。"""
    if mode in ("standard", "head-parent"):
        return None, None
    groups = {}  # 每台发动机对应训练池内的行位置和循环号。
    for position, identity in enumerate(sample_ids):
        match = _ENGINE_CYCLE_ID.fullmatch(identity)
        if match is None:
            raise ValueError("C 设备等权实验需要可解析的公开训练行编号")
        device = ":".join(match.groups()[:2])
        groups.setdefault(device, {})[int(match.group(3))] = position
    counts = {device: len(cycles) for device, cycles in groups.items()}
    weights = np.asarray([len(sample_ids) / (len(groups) * counts[
        ":".join(_ENGINE_CYCLE_ID.fullmatch(identity).groups()[:2])])
        for identity in sample_ids], dtype=np.float64)
    if mode != "full-device-parent-trend":
        return weights, None
    pairs = [(position, cycles[cycle + 5]) for cycles in groups.values()
             for cycle, position in cycles.items() if cycle + 5 in cycles]
    if not pairs:
        raise ValueError("C 轨迹实验的训练池没有同机相隔五循环的样本")
    return weights, np.asarray(pairs, dtype=np.int64)


def metrics(model, data):
    """在验证行实际到达顺序上预测，时间候选只使用此前已见特征。"""
    if model.meta.get("cnn_mode"):
        stream = model_input_stream(model)
        prepared = [prepare_model_input(model, stream.push(row)) for row in data["x"]]
        current = np.stack([item[0] for item in prepared])  # 预处理后的当前行须与窗口末行一致。
        windows = np.stack([item[1] for item in prepared])
        predicted = model.predict(current, windows)
    elif model.meta.get("temporal_window_length"):
        stream = model_input_stream(model)
        predicted = np.asarray([model.predict(row[None, :], stream.push(row)[None, :, :])[0]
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
              sequence_length=None, degradation_features=False, cnn_mode=None,
              cnn_initialization="parent", single_architecture=DEFAULT_SINGLE_ARCHITECTURE,
              input_preprocessing="none", fpt_label_mode="none",
              adaptation_mode="standard"):
    """从父检查点续训；仅用本次训练池更新候选归一化并记录实际训练配置。"""
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise ValueError("output must be a new directory; previous rounds are never overwritten")
    config_path = Path(profile) if str(profile).endswith(".json") else ROOT / "configs" / (str(profile) + ".json")
    config_raw = config_path.read_bytes()
    config = json.loads(config_raw)
    if adaptation_mode not in ADAPTATION_MODES or (adaptation_mode != "standard" and
            config.get("profile") != "C"):
        raise ValueError("训练方法只支持 C 的指定对照组")
    if config.get("profile") not in ("A", "B", "C") or config.get("task") not in ("classification", "regression"):
        raise ValueError("unsupported baseline profile")
    if not isinstance(stage_id, str) or not stage_id.strip() or len(stage_id) > 128:
        raise ValueError("stage ID must be nonempty and bounded")
    provenance = None
    if config["profile"] == "B":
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
    inherited_mode = model.meta.get("adaptation_mode", "standard")
    if inherited_mode != "standard" and inherited_mode != adaptation_mode:
        raise ValueError("已上线的 C 实验模型必须继续使用同一种训练方法")
    if (model.meta["task"] != config["task"] or model.meta["paths"] != train["paths"] or model.meta["classes"] != classes
            or (resume and model.meta.get("profile") != config["profile"])):
        raise ValueError("checkpoint task, profile, feature schema or classes do not match")
    if resume and seed is not None and seed != model.meta["seed"]:
        raise ValueError("resume must preserve the checkpoint's random seed")
    if resume and config["hidden"] != model.meta["hidden"]:
        raise ValueError("resume hidden width must match checkpoint; changing the profile does not migrate weights")
    if resume and config["seed"] != model.meta["seed"]:
        raise ValueError("resume profile must preserve the checkpoint's random seed")
    model.meta["profile"] = config["profile"]
    migrated = False  # 首次迁移时记录真实的结构变化。
    migration_delta = None  # 新 CNN 初次迁移前后，同一输入的最大预测差值。
    if (cnn_initialization not in ("parent", "fresh") or
            (cnn_mode == "single") != (cnn_initialization == "fresh") or
            single_architecture not in SINGLE_ARCHITECTURES or
            (cnn_mode != "single" and single_architecture != DEFAULT_SINGLE_ARCHITECTURE)):
        raise ValueError("C 单层 CNN 需要 fresh 初始化和有效结构，其余模式保持父初始化")
    if model.meta.get("cnn_mode") and model.meta.get("cnn_initialization", "parent") != cnn_initialization:
        raise ValueError("C CNN 续训必须沿用父检查点的初始化方式")
    defer_single_init = cnn_mode == "single" and model.meta["format"] == "contest.cpu-mlp.v1"
    inherited_preprocessing = model.meta.get("input_preprocessing")  # 已上线 CNN 的预处理选择须跨轮保留。
    if (input_preprocessing not in PREPROCESSING_MODES or
            (input_preprocessing != "none" and (cnn_mode != "single" or sequence_length != 10)) or
            (model.meta.get("cnn_mode") and
             (inherited_preprocessing or {}).get("mode", "none") != input_preprocessing)):
        raise ValueError("C 预处理只用于十点单层 CNN，续训必须保持父检查点模式")
    inherited_fpt = model.meta.get("fpt_label_mode", "none")  # 已采纳 CNN 的标签目标须跨轮保持一致。
    if (fpt_label_mode not in ("none", "plateau") or
            (fpt_label_mode == "plateau" and (cnn_mode != "single" or sequence_length != 10)) or
            (model.meta.get("cnn_mode") and inherited_fpt != fpt_label_mode)):
        raise ValueError("C FPT 标签只用于十点单层 CNN，续训须保持同一模式")
    if fpt_label_mode == "plateau":
        model.meta["fpt_label_mode"] = "plateau"
    if cnn_mode is not None:
        if config["profile"] != "C" or not resume or sequence_length is None or degradation_features:
            raise ValueError("C CNN 需要 C 父检查点和窗口长度，不能叠加旧时间分支")
        parent_preview = model.predict(train["x"][:min(len(train["x"]), 32)])
        if not defer_single_init:
            migrated = model.enable_cnn(cnn_mode, sequence_length, single_architecture)
        if migrated and cnn_initialization == "parent":
            migrated_preview = model.predict(train["x"][:len(parent_preview)])
            migration_delta = float(np.max(np.abs(parent_preview - migrated_preview)))
            if migration_delta > 1e-8:
                raise ValueError("CNN 迁移改变了父模型预测")
    elif model.meta.get("cnn_mode"):
        raise ValueError("续训 CNN 父检查点须声明相同 CNN 模式")
    if sequence_length is not None and cnn_mode is None:
        if config["profile"] != "C" or not resume:
            raise ValueError("C sequence mode requires a C parent checkpoint")
        migrated = model.enable_temporal_window(sequence_length)
    elif model.meta.get("temporal_window_length"):
        sequence_length = model.meta["temporal_window_length"]
    if degradation_features and sequence_length is None:
        raise ValueError("C degradation features require a temporal parent")
    degradation_migrated = model.enable_degradation_features() if degradation_features else False
    if learning_rate is not None:
        model.meta["learning_rate"] = learning_rate
    if batch_size is not None:
        model.meta["batch_size"] = batch_size
    if weight_decay is None:
        weight_decay = .01 if optimizer == "AdamW" else 0.0
    model.meta["optimizer"] = optimizer  # AdamW 为新续训默认值；旧 checkpoint 的矩状态继续继承。
    model.meta["weight_decay"] = weight_decay  # 只在 AdamW 下作用于两个权重矩阵。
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
    started = time.monotonic()
    fpt_report = None  # 仅记录训练池完整发动机的 FPT 与标签修改，验证标签保持原值。
    if fpt_label_mode == "plateau":
        if __package__:
            from .fpt_labels import reconstruct_fpt_labels
        else:
            from fpt_labels import reconstruct_fpt_labels
        train["y"], fpt_report = reconstruct_fpt_labels(
            train["ids"], train["x"], train["y"], train["paths"], train["sha256"])
        if fpt_report["changed_rows"] == 0:
            raise ValueError("当前训练池没有可用的完整退化轨迹，FPT 标签未发生变化")
    train_windows = None  # 当前训练行的十点窗口；预处理模式从原始训练行生成。
    sequence_diagnostics = None  # 匿名设备接续门槛只从合法训练池标定。
    if input_preprocessing != "none":
        raw_features = train["x"]  # 尚未平滑或筛选的合法训练池特征。
        raw_scale = raw_features.std(axis=0)
        raw_scale[raw_scale < 1e-12] = 1.0
        threshold, sequence_diagnostics = continuity_threshold(train["ids"], raw_features, raw_scale)
        smoothing_length = 18 if "smooth" in input_preprocessing else 1
        raw_windows = detected_engine_windows(
            train["ids"], raw_features, sequence_length + smoothing_length - 1,
            raw_scale, threshold)
        preprocessing = (build_preprocessing(input_preprocessing, train["ids"], raw_windows,
                                             train["paths"], raw_scale, train["sha256"])
                         if inherited_preprocessing is None else
                         {**inherited_preprocessing, "raw_scale": raw_scale.tolist()})
        model.meta["input_preprocessing"] = preprocessing
        train_windows = transform_raw_window(raw_windows, preprocessing)
        train["x"] = train_windows[:, -1, :]  # 掩码后的维度保持 24，与检查点输入格式一致。
    # 无证据时沿用父统计量；Harness 可指定混合比例生成自适应候选。
    blend = 0.0 if normalization_blend is None else normalization_blend
    if cnn_initialization == "fresh" and blend != 1:
        raise ValueError("C 单层 CNN 首次初始化必须只用合法训练池归一化")
    normalization_update = model.adapt_normalization(train["x"], train["y"], blend)
    if adaptation_mode != "standard" and model.meta["format"] != "contest.cpu-mlp.v1":
        raise ValueError("C 训练方法实验仅适用于原始父 MLP")
    model.meta["adaptation_mode"] = adaptation_mode  # 作为检查点血缘记录，不改变逐行预测接口。
    reference_params = ({name: value.copy() for name, value in model.params.items()}
                        if adaptation_mode != "standard" else None)
    sample_weights, trajectory_pairs = c_adaptation_inputs(train["ids"], adaptation_mode)
    fresh_initialized = defer_single_init  # 父检查点转换时随机建网；CNN 父模型随后直接继承权重。
    if defer_single_init:
        model.enable_cnn("single", sequence_length, single_architecture)
    if input_preprocessing != "none":
        # 首次建网会把门槛初始化为零；此时恢复训练池标定值，供逐行预测复用。
        model.meta["continuity_threshold"] = threshold
    if sequence_length is not None and train_windows is None:
        threshold, sequence_diagnostics = continuity_threshold(train["ids"], train["x"], model.scale)
        model.meta["continuity_threshold"] = threshold
        train_windows = detected_engine_windows(
            train["ids"], train["x"], sequence_length, model.scale, threshold)
    records = []
    for _ in range(count):
        loss = model.fit(train["x"], train["y"], 1, parent_model=parent_model,
                         windows=train_windows, adaptation_mode=adaptation_mode,
                         sample_weights=sample_weights, trajectory_pairs=trajectory_pairs,
                         reference_params=reference_params)[0]
        records.append({"epoch": model.meta["epochs"], "step": model.meta["steps"], "loss": loss,
                        "validation": metrics(model, validation)})
    duration = time.monotonic() - started
    if not records:
        raise ValueError("at least one training epoch is required")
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
                  "temporal_window": {"length": sequence_length, "migrated_from_parent": migrated,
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
                      "single_architecture": (single_architecture if cnn_mode == "single" else None),
                      "cnn_initialization": cnn_initialization,
                      "input_preprocessing": input_preprocessing,
                      "fpt_label_mode": fpt_label_mode,
                      "adaptation_mode": adaptation_mode,
                      "adaptation_device_count": (None if sample_weights is None else
                                                  len(set(":".join(_ENGINE_CYCLE_ID.fullmatch(identity).groups()[:2])
                                                          for identity in train["ids"]))),
                      "adaptation_trajectory_pairs": (0 if trajectory_pairs is None else len(trajectory_pairs)),
                      "parent_weights_reused": not fresh_initialized,
                      "degradation_features": model.meta.get("degradation_features"),
                      "learning_rate": model.meta["learning_rate"], "batch_size": model.meta["batch_size"],
                      "requested_epochs": count, "classes": model.meta["classes"]},
                  "source_sha256": {**{name: sha256((ROOT / name).read_bytes()) for name in
                                    ("model.py", "data.py", "train.py", "predict.py")},
                                    **({"fpt_labels.py": sha256((ROOT / "fpt_labels.py").read_bytes())}
                                       if fpt_label_mode == "plateau" else {}),
                                    "cnn_adaptation.py": sha256((ROOT.parents[2] / "zhixun_sdk" /
                                                                  "cnn_adaptation.py").read_bytes())},
                  "preprocessing": (None if input_preprocessing == "none" else {
                      "mode": input_preprocessing,
                      "smoothing_length": preprocessing["smoothing_length"],
                      "selected_feature_indices": preprocessing["selected_feature_indices"],
                      "selection_train_sha256": preprocessing["selection_train_sha256"],
                      "selection_diagnostics": preprocessing["selection_diagnostics"]}),
                  "fpt_labels": fpt_report,
                  "label_provenance": provenance, "created_at": datetime.now(timezone.utc).isoformat()}
        (staging / "training.json").write_text(
            json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")
        with (staging / "history.jsonl").open("w", encoding="utf-8") as stream:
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
                        help="仅 C：从父检查点迁移并续训 2..10 步因果时间分支")
    parser.add_argument("--cnn-mode", choices=("residual", "converted", "paper", "single"),
                        help="仅 C：残差分支、首层迁移、三层 CNN 或单层 CNN")
    parser.add_argument("--cnn-initialization", choices=("parent", "fresh"), default="parent",
                        help="C 单层 CNN 首次随机初始化；后续轮次继承已上线 CNN 权重")
    parser.add_argument("--single-architecture", choices=tuple(SINGLE_ARCHITECTURES),
                        default=DEFAULT_SINGLE_ARCHITECTURE,
                        help="C 单层 CNN 的卷积核、通道、汇聚和回归头结构")
    parser.add_argument("--input-preprocessing", choices=PREPROCESSING_MODES, default="none",
                        help="C 单层 CNN 对照：原始输入、18 点因果平滑、训练池传感器筛选或组合")
    parser.add_argument("--fpt-label-mode", choices=("none", "plateau"), default="none",
                        help="仅 C 单层 CNN：用训练池完整轨迹的退化起点重构健康期 RUL 标签")
    parser.add_argument("--adaptation-mode", choices=ADAPTATION_MODES, default="standard",
                        help="仅 C 原始 MLP：末层、设备等权、轨迹差或高寿命低估纠偏")
    parser.add_argument("--degradation-features", action="store_true",
                        help="仅 C：在时间分支上迁移短窗口变化统计")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--stage-id", default="baseline")
    parser.add_argument("--label-provenance", help="Required for B: JSON with status and method; declared approval is not verified here")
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
        cnn_mode=args.cnn_mode, cnn_initialization=args.cnn_initialization,
        single_architecture=args.single_architecture,
        input_preprocessing=args.input_preprocessing, fpt_label_mode=args.fpt_label_mode,
        adaptation_mode=args.adaptation_mode)
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
