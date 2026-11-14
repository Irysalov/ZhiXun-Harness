"""将公开 UCI 气体原档案转换为与任务 A 基线一致的逐行 JSONL。"""

import io
import math
from zipfile import ZipFile


LABELS = ("Ethanol", "Ethylene", "Ammonia", "Acetaldehyde", "Acetone", "Toluene")


def gas_rows(archive_path):
    """按原始批次和行号输出气体样本，拒绝缺失、重复或非有限特征。"""
    with ZipFile(archive_path) as archive:
        for batch in range(1, 11):
            member = f"Dataset/batch{batch}.dat"
            with archive.open(member) as source:
                for index, line in enumerate(io.TextIOWrapper(source, encoding="utf-8"), 1):
                    tokens = line.split()
                    if len(tokens) != 129:
                        raise ValueError(f"{member}:{index}: expected a class and 128 features")
                    label_id = int(tokens[0])
                    if label_id not in range(1, 7):
                        raise ValueError(f"{member}:{index}: gas class is invalid")
                    features = [None] * 128
                    for token in tokens[1:]:
                        key, separator, raw = token.partition(":")
                        if not separator or not key.isdigit() or not 1 <= int(key) <= 128:
                            raise ValueError(f"{member}:{index}: feature index is invalid")
                        position = int(key) - 1
                        if features[position] is not None:
                            raise ValueError(f"{member}:{index}: duplicate feature index")
                        value = float(raw)
                        if not math.isfinite(value):
                            raise ValueError(f"{member}:{index}: nonfinite feature")
                        features[position] = value
                    if any(value is None for value in features):
                        raise ValueError(f"{member}:{index}: missing feature")
                    yield {"id": f"gas_b{batch:02d}_{index:06d}",
                           "inputs": {"features": features}, "answer": LABELS[label_id - 1],
                           "meta": {"source_batch": batch, "source_index": index}}
