"""用公开 A 本地累计流驱动官方 SDK 帧交互，不消耗平台试运行次数。"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tempfile


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.2"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import SimulatedPlatform  # noqa: E402
from zhixun_sdk.industrial import package_root  # noqa: E402


def _rows(path: Path) -> list[dict]:
    """读取原公开行，仅保留平台协议允许的三个字段。"""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        return [{key: row[key] for key in ("id", "inputs", "answer")}
                for line in stream if line.strip() for row in [json.loads(line)]]


def prepare_snapshots(task_id: str, stream_dir: Path, rounds: int):
    """合并官方包原公开 train 与本轮已到达新行；未来轮文件只由宿主读取。"""
    root = package_root(task_id)
    initial = _rows(root / "public" / "train.jsonl")
    validation = _rows(root / "public" / "validation.jsonl")
    snapshots = []
    for index in range(1, rounds + 1):
        arrived = _rows(stream_dir / task_id / f"round-{index:02d}.jsonl")
        by_id = {row["id"]: row for row in initial}
        for row in arrived:
            if row["id"] in by_id:
                raise ValueError("模拟新增行与原 train ID 重叠")
            by_id[row["id"]] = row
        snapshots.append(list(by_id.values()))
    return snapshots, validation


def main() -> None:
    """按顺序运行指定轮数，打印每轮平台确认的产物身份。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--model-action", choices=("Train", "NoTrain", "InvalidPlan"), default="NoTrain")
    parser.add_argument("--stream-dir", type=Path,
                        default=SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1")
    parser.add_argument("--output-root", type=Path, default=SDK_ROOT / "simulator/runs")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds 必须在 1..10")
    snapshots, validation = prepare_snapshots(args.task, args.stream_dir, args.rounds)
    args.output_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{args.task}-{args.model_action.lower()}-", dir=args.output_root))
    # SimulatedPlatform 要求新目录，实际运行组放在空根目录下的 session 子目录。
    platform = SimulatedPlatform(args.task, snapshots, validation, root / "session",
                                 model_action=args.model_action)
    for index in range(1, args.rounds + 1):
        result = platform.run_round(index)
        print(json.dumps({"round": index, "selected_artifact_id": result["selected_artifact_id"],
                          "model_call_ids": result["model_call_ids"]}, ensure_ascii=False))
    print(f"运行产物：{root.resolve()}")


if __name__ == "__main__":
    main()
