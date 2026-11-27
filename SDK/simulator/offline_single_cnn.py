"""仅供本地探索：用单层 CNN 从头学习 B 任务，不生成 SDK 续训产物。"""

from __future__ import annotations

import argparse
from collections import defaultdict
import copy
import json
import math
from pathlib import Path
import re
import sys
import time

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.experiments import arrival_batches, load_public  # noqa: E402
from zhixun_sdk.industrial import original_modules  # noqa: E402
from zhixun_sdk.system_state import digest  # noqa: E402


WINDOW = 10
SMOOTH = 18
EPOCHS = 30
BATCH_SIZE = 32
LEARNING_RATE = 0.001
BEARING_ID = re.compile(r"^xjtu_(Bearing\d+_\d+)_s(\d+)$")


def bearing_trajectories(rows: list[dict]) -> list[tuple[str, list[dict], np.ndarray]]:
    """按公开样本 ID 还原各轴承顺序，只用当前及过去行计算对数平滑特征。"""
    _, data_module = original_modules("B")
    grouped = defaultdict(list)  # 轴承名称对应其已获准用于当前用途的行。
    for row in rows:
        match = BEARING_ID.fullmatch(row["id"])
        if match is None:
            raise ValueError(f"轴承样本缺少可识别的编号：{row['id']}")
        grouped[match.group(1)].append((int(match.group(2)), row))
    trajectories = []
    for bearing, items in sorted(grouped.items()):
        ordered = [row for _, row in sorted(items)]
        raw = np.asarray([data_module.flatten(row["inputs"])[1] for row in ordered])
        logarithmic = np.sign(raw) * np.log1p(np.abs(raw))
        cumulative = np.vstack((np.zeros((1, raw.shape[1])), np.cumsum(logarithmic, axis=0)))
        smoothed = np.empty_like(logarithmic)
        for index in range(len(ordered)):
            start = max(0, index - SMOOTH + 1)
            smoothed[index] = (cumulative[index + 1] - cumulative[start]) / (index - start + 1)
        trajectories.append((bearing, ordered, smoothed))
    return trajectories


def fit_scaler(trajectories: list[tuple[str, list[dict], np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    """只在首次训练池拟合输入统计量，后续验证与封存数据沿用它。"""
    features = np.concatenate([values for _, _, values in trajectories])
    mean, scale = features.mean(axis=0), features.std(axis=0)
    scale[scale < 1e-8] = 1.0
    return mean, scale


def arrays(trajectories: list[tuple[str, list[dict], np.ndarray]],
           mean: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """给每条当前行配过去最多九行；不足十行时重复已见的首行。"""
    windows, labels = [], []
    for _, rows, values in trajectories:
        normalized = np.clip((values - mean) / scale, -8, 8)
        for index, row in enumerate(rows):
            history = normalized[max(0, index - WINDOW + 1):index + 1]
            windows.append(np.concatenate((np.repeat(history[:1], WINDOW - len(history), axis=0),
                                           history), axis=0))
            labels.append(float(row["answer"]))
    return np.asarray(windows), np.asarray(labels)


def metrics(predicted: np.ndarray, expected: np.ndarray) -> dict[str, float]:
    """在同一批当前行上计算真实剩余寿命的 RMSE 和 MAE。"""
    error = predicted - expected
    return {"rmse": float(np.sqrt(np.mean(error ** 2))),
            "mae": float(np.mean(np.abs(error)))}


class SmallCausalCNN:
    """队友探索脚本的单层三点卷积轮廓：8 通道、均值汇聚、12 单元回归头。"""

    def __init__(self, feature_count: int, seed: int, target: np.ndarray):
        """随机初始化并固定首轮训练池的标签均值、尺度。"""
        rng = np.random.default_rng(seed)
        self.params = {
            "conv_w": rng.normal(0, 0.12, (3, feature_count, 8)),
            "conv_b": np.zeros(8),
            "dense_w": rng.normal(0, 0.12, (8, 12)),
            "dense_b": np.zeros(12),
            "output_w": rng.normal(0, 0.12, (12, 1)),
            "output_b": np.zeros(1),
        }
        self.first = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.second = {name: np.zeros_like(value) for name, value in self.params.items()}
        self.steps = 0
        self.target_mean = float(target.mean())
        self.target_scale = max(float(target.std()), 1.0)

    def forward(self, windows: np.ndarray) -> tuple[np.ndarray, tuple]:
        """计算当前行归一化寿命预测，并保留卷积梯度所需的中间值。"""
        patches = np.stack([windows[:, index:index + 3, :] for index in range(8)], axis=1)
        conv = np.einsum("btkf,kfc->btc", patches, self.params["conv_w"]) + self.params["conv_b"]
        activated = np.maximum(conv, 0)
        pooled = activated.mean(axis=1)
        dense = pooled @ self.params["dense_w"] + self.params["dense_b"]
        hidden = np.maximum(dense, 0)
        output = (hidden @ self.params["output_w"] + self.params["output_b"])[:, 0]
        return output, (patches, conv, activated, pooled, dense, hidden)

    def loss_gradients(self, windows: np.ndarray,
                       target: np.ndarray) -> tuple[float, dict[str, np.ndarray]]:
        """对真实 RUL 的标准化 MSE 反向传播，不添加健康状态辅助标签。"""
        output, cache = self.forward(windows)
        patches, conv, activated, pooled, dense, hidden = cache
        error = output - target
        delta = (2 * error / len(windows))[:, None]
        gradients = {"output_w": hidden.T @ delta, "output_b": delta.sum(axis=0)}
        dense_delta = (delta @ self.params["output_w"].T) * (dense > 0)
        gradients["dense_w"] = pooled.T @ dense_delta
        gradients["dense_b"] = dense_delta.sum(axis=0)
        conv_delta = ((dense_delta @ self.params["dense_w"].T)[:, None, :] /
                      activated.shape[1]) * (conv > 0)
        gradients["conv_w"] = np.einsum("btkf,btc->kfc", patches, conv_delta)
        gradients["conv_b"] = conv_delta.sum(axis=(0, 1))
        return float(np.mean(error ** 2)), gradients

    def train(self, windows: np.ndarray, labels: np.ndarray,
              epochs: int, seed: int) -> list[float]:
        """每轮累计样本训练指定 epoch；Adam 状态和网络权重跨批保留。"""
        target = (labels - self.target_mean) / self.target_scale
        rng = np.random.default_rng(seed)
        losses = []
        for _ in range(epochs):
            order = rng.permutation(len(windows))
            batch_losses = []
            for start in range(0, len(order), BATCH_SIZE):
                selected = order[start:start + BATCH_SIZE]
                loss, gradients = self.loss_gradients(windows[selected], target[selected])
                batch_losses.append(loss)
                gradient_norm = math.sqrt(sum(float(np.sum(value ** 2))
                                              for value in gradients.values()))
                self.steps += 1
                for name, gradient in gradients.items():
                    gradient *= min(1.0, 5.0 / max(gradient_norm, 1e-12))
                    self.first[name] = 0.9 * self.first[name] + 0.1 * gradient
                    self.second[name] = 0.999 * self.second[name] + 0.001 * gradient ** 2
                    first = self.first[name] / (1 - 0.9 ** self.steps)
                    second = self.second[name] / (1 - 0.999 ** self.steps)
                    self.params[name] -= LEARNING_RATE * first / (np.sqrt(second) + 1e-8)
            losses.append(float(np.mean(batch_losses)))
        return losses

    def predict(self, windows: np.ndarray) -> np.ndarray:
        """把标准化输出还原成非负分钟数。"""
        output, _ = self.forward(windows)
        return np.maximum(0, output * self.target_scale + self.target_mean)

    def snapshot(self) -> dict[str, np.ndarray]:
        """保存某一轮的权重，供 validation 选中的模型事后封存评分。"""
        return {name: value.copy() for name, value in self.params.items()}


def check_gradients() -> None:
    """用有限差分检查手写卷积和回归头梯度，避免实验被反向传播错误污染。"""
    rng = np.random.default_rng(17)
    model = SmallCausalCNN(34, 9, np.asarray([10.0, 20.0, 30.0]))
    windows = rng.normal(size=(4, WINDOW, 34))
    target = rng.normal(size=4)
    _, gradients = model.loss_gradients(windows, target)
    for name in ("conv_w", "dense_w", "output_w"):
        index = tuple(0 for _ in model.params[name].shape)
        original = model.params[name][index]
        model.params[name][index] = original + 1e-5
        plus = model.loss_gradients(windows, target)[0]
        model.params[name][index] = original - 1e-5
        minus = model.loss_gradients(windows, target)[0]
        model.params[name][index] = original
        if not np.isclose(gradients[name][index], (plus - minus) / 2e-5, atol=1e-5):
            raise AssertionError(f"{name} 的数值梯度检查失败")


def run_arm(name: str, baseline_rows: list[dict], arrivals: list[list[dict]],
            validation_rows: list[dict], hidden_rows: list[dict], seed: int,
            output_root: Path) -> dict:
    """从随机权重开始，逐轮累计训练；仅用 validation 选择最终检查点。"""
    started = time.perf_counter()
    training_rows = list(baseline_rows if name == "public-plus-new" else [])
    validation_trajectories = bearing_trajectories(validation_rows)
    hidden_trajectories = bearing_trajectories(hidden_rows)
    model = None
    best = None  # 保存 validation 最优轮及其权重，隐藏标签不参与选择。
    records = []
    for round_number, batch in enumerate(arrivals, 1):
        training_rows.extend(batch)
        trajectories = bearing_trajectories(training_rows)
        if model is None:
            input_mean, input_scale = fit_scaler(trajectories)
        train_x, train_y = arrays(trajectories, input_mean, input_scale)
        validation_x, validation_y = arrays(validation_trajectories, input_mean, input_scale)
        if model is None:
            model = SmallCausalCNN(train_x.shape[2], seed, train_y)
        losses = model.train(train_x, train_y, EPOCHS, seed + round_number * 1009)
        score = metrics(model.predict(validation_x), validation_y)
        record = {"round": round_number, "new_rows": len(batch), "pool_rows": len(train_y),
                  "train_bearings": len(trajectories), "validation": score,
                  "last_batch_mean_mse_scaled": losses[-1]}
        records.append(record)
        if best is None or score["rmse"] < best["validation_rmse"]:
            best = {"round": round_number, "validation_rmse": score["rmse"],
                    "params": model.snapshot()}
        print(f"{name}: {round_number}/10，validation RMSE {score['rmse']:.2f}", flush=True)

    final_params = model.snapshot()
    hidden_x, hidden_y = arrays(hidden_trajectories, input_mean, input_scale)
    model.params = copy.deepcopy(best["params"])
    selected_score = metrics(model.predict(hidden_x), hidden_y)
    model.params = final_params
    final_score = metrics(model.predict(hidden_x), hidden_y)

    arm_root = output_root / name
    arm_root.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(arm_root / "selected.npz", **best["params"], input_mean=input_mean,
                        input_scale=input_scale, target_mean=model.target_mean,
                        target_scale=model.target_scale)
    np.savez_compressed(arm_root / "final.npz", **final_params, input_mean=input_mean,
                        input_scale=input_scale, target_mean=model.target_mean,
                        target_scale=model.target_scale)
    result = {"arm": name, "training_source": "new_stream_only" if name == "new-only" else
              "public_baseline_train_plus_new_stream", "rounds": records,
              "selected_round": best["round"], "selected_validation_rmse": best["validation_rmse"],
              "hidden_selected": selected_score, "hidden_final_round": final_score,
              "wall_seconds": round(time.perf_counter() - started, 3)}
    (arm_root / "results.json").write_text(json.dumps(result, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    return result


def main() -> None:
    """复用模拟平台的 B 整轴承封存与十批顺序，运行两个离线数据量对照。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path,
                        default=SDK_ROOT / "simulator/runs/offline-single-cnn-20261126")
    parser.add_argument("--seed", type=int, default=20261125)
    args = parser.parse_args()
    if args.output_root.exists():
        parser.error(f"输出目录已存在：{args.output_root}")
    check_gradients()
    baseline, validation, available, hidden = load_public("B", 1, score_split="task-grouped")
    sources = (baseline, validation, available, hidden)  # 四种用途的整根轴承集合。
    bearings = [{name for name, _, _ in bearing_trajectories(rows)} for rows in sources]
    if any(bearings[left] & bearings[right] for left in range(4)
           for right in range(left + 1, 4)):
        raise ValueError("训练、validation、新流与封存轴承发生设备级重叠")
    arrivals = arrival_batches("B", available, "uniform")
    protocol = {"purpose": "offline_exploration_only", "task": "B", "hidden_bearing": "Bearing2_5",
                "baseline_rows": len(baseline), "validation_rows": len(validation),
                "new_stream_rows": len(available), "hidden_rows": len(hidden),
                "bearings_by_role": {role: sorted(group) for role, group in zip(
                    ("baseline", "validation", "new_stream", "hidden"), bearings)},
                "baseline_digest": digest(baseline), "validation_digest": digest(validation),
                "arrival_digests": [digest(batch) for batch in arrivals],
                "hidden_digest": digest(hidden), "window": WINDOW, "smoothing": SMOOTH,
                "feature_transform": "sign(x)*log1p(abs(x))",
                "cnn": "conv3x34x8-relu-meanpool-dense12-relu-regression",
                "epochs_per_round": EPOCHS, "batch_size": BATCH_SIZE,
                "learning_rate": LEARNING_RATE, "seed": args.seed,
                "selection": "lowest_public_validation_rmse_over_ten_rounds",
                "source": "teammate adaptive_fcm_mva_cnn_pilot.py canonical_cnn variant"}
    args.output_root.mkdir(parents=True)
    (args.output_root / "protocol.json").write_text(json.dumps(protocol, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")
    results = [run_arm(name, baseline, arrivals, validation, hidden, args.seed,
                       args.output_root) for name in ("new-only", "public-plus-new")]
    print(json.dumps({"output_root": str(args.output_root), "results": [
        {key: value for key, value in result.items() if key != "rounds"} for result in results]},
        ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
