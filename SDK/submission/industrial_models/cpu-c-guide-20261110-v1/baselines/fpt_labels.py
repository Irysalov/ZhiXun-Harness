"""只用 C 训练池内完整发动机轨迹估计 FPT，并重构健康期训练标签。"""

import json

import numpy as np

try:
    from .data import ENGINE_CYCLE_ID
except ImportError:
    from data import ENGINE_CYCLE_ID


def _causal_mean(values, length):
    """对一台发动机的传感器序列取只含当前及过去行的滑动均值。"""
    return np.asarray([values[max(0, index - length + 1):index + 1].mean(axis=0)
                       for index in range(len(values))])


def reconstruct_fpt_labels(ids, features, targets, paths, train_sha256):
    """从训练发动机估计退化起点，把此前 RUL 固定为起点的剩余循环数。

    输入是本轮实际训练池的样本 ID、原始特征、真实标签和字段路径；
    返回与原行序对齐的训练目标及逐台发动机的计算回执。gate 和封存标签不参与。
    """
    sensor_columns = [index for index, path in enumerate(paths)
                      if json.loads(path)[0] == ["key", "sensors"]]  # 仅传感器用于判断退化。
    if len(sensor_columns) != 21:
        raise ValueError("C FPT 实验需要 21 个传感器的原始输入结构")
    by_engine = {}  # 已获准训练行的 (数据子集、发动机编号) 到 (循环、原行号)。
    for row_index, identity in enumerate(ids):
        match = ENGINE_CYCLE_ID.fullmatch(identity)
        if match:
            by_engine.setdefault((match.group(1), match.group(2)), []).append(
                (int(match.group(3)), row_index))
    reconstructed = targets.copy()  # 不改输入标签数组；未找到可靠 FPT 的行保留原标签。
    decisions = []  # 每台完整训练发动机的起点、标签上限和实际改动量。
    for (subset, unit), samples in sorted(by_engine.items()):
        samples.sort()
        cycles = np.asarray([cycle for cycle, _ in samples])
        positions = np.asarray([row_index for _, row_index in samples])
        true_rul = targets[positions]
        if (len(samples) < 40 or np.any(np.diff(cycles) != 1) or
                not np.allclose(true_rul, cycles[-1] - cycles, atol=1e-6)):
            continue  # 不完整轨迹没有已知失效终点，不能按论文公式重构标签。
        sensor_values = _causal_mean(features[positions][:, sensor_columns], 5)
        edge = max(8, len(samples) // 5)  # 同机前后各五分之一仅用于构造退化方向。
        early = np.median(sensor_values[:edge], axis=0)
        late = np.median(sensor_values[-edge:], axis=0)
        spread = sensor_values.std(axis=0)
        standardized_shift = np.divide(late - early, spread,
                                       out=np.zeros_like(spread), where=spread > 1e-8)
        chosen = np.argsort(-np.abs(standardized_shift), kind="stable")[:6]
        if np.max(np.abs(standardized_shift[chosen])) < 0.5:
            continue  # 首尾没有可辨识变化时，不强行指定 FPT。
        signed_change = ((sensor_values[:, chosen] - early[chosen]) /
                         np.maximum(spread[chosen], 1e-8) *
                         np.sign(standardized_shift[chosen]))
        health_signal = _causal_mean(np.median(signed_change, axis=1)[:, None], 7)[:, 0]
        healthy_level = float(np.median(health_signal[:edge]))
        degraded_level = float(np.median(health_signal[-edge:]))
        if degraded_level - healthy_level < 0.5:
            continue
        boundary = healthy_level + 0.3 * (degraded_level - healthy_level)
        onset = next((index for index in range(edge, min(len(samples) * 3 // 4, len(samples) - 5))
                      if np.all(health_signal[index:index + 5] >= boundary)), None)
        if onset is None:
            continue
        cap = float(true_rul[onset])  # 论文健康期的固定 RUL 等于退化起点至失效终点的时间。
        reconstructed[positions] = np.minimum(true_rul, cap)
        decisions.append({"engine": f"{subset}_train_u{unit}",
                          "fpt_cycle": int(cycles[onset]), "rul_cap": cap,
                          "changed_rows": int(np.sum(true_rul > cap)),
                          "sensor_numbers": [int(sensor_columns[index] + 1) for index in chosen],
                          "health_shift": round(degraded_level - healthy_level, 4)})
    report = {"mode": "plateau", "source_train_sha256": train_sha256,
              "engines_with_fpt": len(decisions),
              "changed_rows": int(np.sum(reconstructed != targets)),
              "engines": decisions,
              "rule": "训练池完整轨迹的首尾传感器方向、持续越界 FPT；此前 RUL 固定为 FPT 的真实剩余循环数"}
    return reconstructed, report
