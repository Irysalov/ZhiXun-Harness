"""轻量逐特征 K-S 输入漂移检测；不依赖 Alibi 运行包。"""

import hashlib
import heapq
import math

from scipy.stats import ks_2samp

from zhixun_harness.data.audit import _feature_paths


def _sample_rows(rows, limit):
    """按样本 ID 的稳定哈希限量取样，避免累计流让检测成本无限增长。"""
    if len(rows) <= limit:
        return rows
    selected = heapq.nsmallest(
        limit, ((hashlib.sha256(row["id"].encode("utf-8")).digest(), index)
                for index, row in enumerate(rows)))
    return [rows[index] for _, index in sorted(selected, key=lambda item: item[1])]


def _matrix(rows, expected_paths):
    """按训练数据确定的特征路径提取数值，检查两组输入的列顺序一致。"""
    matrix = []
    for row in rows:
        inputs = row["inputs"]
        if tuple(_feature_paths(inputs)) != expected_paths:
            raise ValueError("K-S feature schema differs between reference and monitor")
        values = []
        for path in expected_paths:
            value = inputs
            for part in path:
                value = value[part]
            values.append(float(value))
        matrix.append(values)
    return matrix


def detect_ks_drift(reference_rows, monitor_rows, spec, *, p_val=0.05,
                    min_rows=20, max_rows=2048, min_distance=0.0):
    """比较两组已审计样本的输入分布，返回可直接写入 JSON 的检测结果。

    输入只读取 ``id`` 和 ``inputs``，不读取标签或 gate；每个特征独立做
    双侧双样本 K-S 检验，再以 Bonferroni 阈值控制多特征误报。可选的
    ``min_distance`` 要求经验分布差异达到实际幅度；样本不足时
    ``is_drift`` 为 ``None``。B/C 连续设备行相关，p 值仅作诊断线索。
    """
    if (not 0 < p_val < 1 or type(min_rows) is not int or min_rows < 2 or
            type(max_rows) is not int or max_rows < min_rows or
            isinstance(min_distance, bool) or not isinstance(min_distance, (int, float)) or
            not math.isfinite(min_distance) or not 0 <= min_distance < 1):
        raise ValueError("invalid K-S detector settings")
    if not reference_rows:
        raise ValueError("K-S reference is empty")
    if (len({row["id"] for row in reference_rows}) != len(reference_rows) or
            len({row["id"] for row in monitor_rows}) != len(monitor_rows) or
            {row["id"] for row in reference_rows} & {row["id"] for row in monitor_rows}):
        raise ValueError("K-S reference and monitor IDs must be distinct")

    result = {"method": "featurewise_ks_2samp", "correction": "bonferroni",
              "alternative": "two-sided", "p_val": p_val,
              "min_distance": min_distance,
              "reference_rows": len(reference_rows), "monitor_rows": len(monitor_rows),
              "sample_limit_per_side": max_rows, "min_rows_per_side": min_rows,
              "interpretation": "diagnostic_only_temporal_dependence" if spec["task_id"] in ("B", "C")
              else "diagnostic_only", "is_drift": None, "status": "insufficient_rows",
              "threshold": None, "feature_p_values": None,
              "feature_distances": None, "statistically_significant_indices": [],
              "drifted_feature_indices": []}
    if len(reference_rows) < min_rows or len(monitor_rows) < min_rows:
        result.update(reference_sampled_rows=0, monitor_sampled_rows=0)
        return result

    reference = _sample_rows(reference_rows, max_rows)
    monitor = _sample_rows(monitor_rows, max_rows)
    paths = tuple(_feature_paths(reference[0]["inputs"]))
    if len(paths) != spec["feature_count"]:
        raise ValueError("K-S reference feature count differs from task")
    old = _matrix(reference, paths)
    new = _matrix(monitor, paths)
    threshold = p_val / len(paths)
    p_values, distances = [], []
    for index in range(len(paths)):
        test = ks_2samp([row[index] for row in old], [row[index] for row in new],
                        alternative="two-sided", method="asymp")
        if not math.isfinite(test.pvalue) or not math.isfinite(test.statistic):
            raise ValueError("K-S returned a nonfinite result")
        p_values.append(float(test.pvalue))
        distances.append(float(test.statistic))
    significant = [index for index, value in enumerate(p_values) if value < threshold]
    drifted = [index for index in significant if distances[index] >= min_distance]
    result.update(status="tested", is_drift=bool(drifted), threshold=threshold,
                  reference_sampled_rows=len(reference), monitor_sampled_rows=len(monitor),
                  feature_p_values=p_values, feature_distances=distances,
                  statistically_significant_indices=significant,
                  drifted_feature_indices=drifted)
    return result
