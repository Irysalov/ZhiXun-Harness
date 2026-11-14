"""从 C-MAPSS 完整训练序列生成任务 C 的逐循环剩余寿命样本。"""

import io
import math
from zipfile import ZipFile


def _records(archive, member):
    """逐行解析官方空白分隔文本，检查 2 个身份列和 24 个输入值。"""
    with archive.open(member) as source:
        for number, line in enumerate(io.TextIOWrapper(source, encoding="utf-8"), 1):
            parts = line.split()
            if len(parts) != 26:
                raise ValueError(f"{member}:{number}: expected 26 columns")
            unit, cycle = int(parts[0]), int(parts[1])
            values = [float(part) for part in parts[2:]]
            if unit < 1 or cycle < 1 or any(not math.isfinite(value) for value in values):
                raise ValueError(f"{member}:{number}: invalid unit, cycle or feature")
            yield unit, cycle, values


def cmapss_rows(archive_path):
    """先查每台发动机完整终点，再按 FD、整机、循环顺序生成 RUL。"""
    with ZipFile(archive_path) as archive:
        for number in range(1, 5):
            member = f"train_FD{number:03d}.txt"
            last_cycle = {}
            for unit, cycle, _ in _records(archive, member):
                expected = last_cycle.get(unit, 0) + 1
                if cycle != expected:
                    raise ValueError(f"{member}: unit {unit} has missing or reordered cycle")
                last_cycle[unit] = cycle
            subset = f"FD{number:03d}"
            for unit, cycle, values in _records(archive, member):
                yield {"id": f"fd{number:03d}_train_u{unit:04d}_c{cycle:05d}",
                       "inputs": {"settings": values[:3], "sensors": values[3:]},
                       "answer": last_cycle[unit] - cycle,
                       "meta": {"source_subset": subset, "source_split": "train",
                                "unit": unit, "cycle": cycle, "window_size": 1}}
