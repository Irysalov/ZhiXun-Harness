"""将 XJTU-SY 完整寿命振动 CSV 转成任务 B 的 34 特征分钟 RUL。"""

from pathlib import Path

import numpy as np


SAMPLE_RATE = 25600.0
CHANNELS = ("horizontal", "vertical")


def _features(signal):
    """按官方基线字段计算单通道十项时域、七项频域特征。"""
    signal = np.asarray(signal, dtype=np.float64)
    count = len(signal)
    if count != 32768 or not np.isfinite(signal).all():
        raise ValueError("bearing channel must contain 32768 finite samples")
    absolute = np.abs(signal)
    peak = float(np.max(absolute))
    mean_abs = float(np.mean(absolute))
    rms = float(np.sqrt(np.mean(signal * signal)))
    mean = float(np.mean(signal))
    centered = signal - mean
    deviation = float(np.sqrt(np.mean(centered * centered)))
    margin_base = float(np.mean(np.sqrt(absolute))) ** 2
    if min(mean_abs, rms, deviation, margin_base) <= 0:
        raise ValueError("bearing channel has insufficient variation")

    frequency = np.fft.rfftfreq(count, 1.0 / SAMPLE_RATE)
    power = (np.abs(np.fft.rfft(signal)) / count) ** 2
    # 官方字段的频谱计算排除直流；分母仍按完整 rfft 长度计算。
    power[0] = 0.0
    total_power = float(np.sum(power))
    if total_power <= 0:
        raise ValueError("bearing spectrum has no non-DC energy")
    power_centered = power - np.mean(power)
    power_variance = float(np.mean(power_centered * power_centered))
    if power_variance <= 0:
        raise ValueError("bearing spectrum has no variation")

    return {
        "rms": rms,
        "peak": peak,
        "peak_to_peak": float(np.ptp(signal)),
        "mean_abs": mean_abs,
        "kurtosis": float(np.mean(centered ** 4) / deviation ** 4),
        "skewness": float(np.mean(centered ** 3) / deviation ** 3),
        "crest_factor": peak / rms,
        "shape_factor": rms / mean_abs,
        "impulse_factor": peak / mean_abs,
        "margin_factor": peak / margin_base,
        "spectral_centroid": float(np.sum(frequency * power) / total_power),
        "spectral_rms": float(np.sqrt(np.mean(power))),
        "spectral_kurtosis": float(np.mean(power_centered ** 4) / power_variance ** 2),
        "dominant_freq": float(frequency[np.argmax(power)]),
        "band1_energy_0_2k": float(np.sum(power[frequency < 2000])),
        "band2_energy_2k_6k": float(np.sum(power[(frequency >= 2000) & (frequency < 6000)])),
        "band3_energy_6k_12k": float(np.sum(power[(frequency >= 6000) & (frequency <= min(12800, SAMPLE_RATE / 2))])),
    }


def bearing_rows(extracted_root):
    """按工况、轴承、连续快照排序，逐文件生成有来源的分钟 RUL 行。"""
    root = Path(extracted_root).resolve()
    if root.name != "XJTU-SY_Bearing_Datasets":
        root /= "XJTU-SY_Bearing_Datasets"
    if not root.is_dir():
        raise ValueError(f"extracted bearing directory is missing: {root}")
    groups = sorted((path for condition in root.iterdir() if condition.is_dir()
                     for path in condition.iterdir() if path.is_dir() and path.name.startswith("Bearing")),
                    key=lambda path: (path.parent.name, path.name))
    if not groups:
        raise ValueError("extracted bearing directory has no bearing groups")
    for group in groups:
        snapshots = sorted(group.glob("*.csv"), key=lambda path: int(path.stem))
        if not snapshots or [int(path.stem) for path in snapshots] != list(range(1, len(snapshots) + 1)):
            raise ValueError(f"bearing snapshots are not contiguous: {group}")
        total = len(snapshots)
        for index, path in enumerate(snapshots, 1):
            if path.is_symlink() or path.parent != group:
                raise ValueError("bearing CSV path is linked or outside its group")
            samples = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64)
            if samples.shape != (32768, 2):
                raise ValueError(f"bearing CSV has wrong shape: {path}")
            features = {name: _features(samples[:, channel]) for channel, name in enumerate(CHANNELS)}
            relative = path.relative_to(root.parent).as_posix()
            yield {"id": f"xjtu_{group.name}_s{index:06d}",
                   "inputs": {"features": features}, "answer": total - index,
                   "meta": {"bearing": group.name, "snapshot": index, "source": relative}}
