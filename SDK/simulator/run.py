"""用公开 A 本地累计流驱动官方 SDK 帧交互，不消耗平台试运行次数。"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import tempfile


SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "contest-harness-sdk-1.0.2"))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.host import (PYTRIO_MODEL_IDS, SimulatedPlatform, baseline_fixture_root,
                            verify_local_sources)  # noqa: E402


def _rows(path: Path) -> list[dict]:
    """读取原公开行，仅保留平台协议允许的三个字段。"""
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(encoding="utf-8") as stream:
        return [{key: row[key] for key in ("id", "inputs", "answer")}
                for line in stream if line.strip() for row in [json.loads(line)]]


def prepare_snapshots(task_id: str, stream_dir: Path, rounds: int):
    """只用累计新批构造平台 train；基线旧行仅用于核对来源不重叠。"""
    root = baseline_fixture_root(task_id)
    baseline_ids = {row["id"] for row in _rows(root / "public" / "train.jsonl")}
    validation = []  # 默认模拟不下发基线旧 validation。
    snapshots = []
    for index in range(1, rounds + 1):
        arrived = _rows(stream_dir / task_id / f"round-{index:02d}.jsonl")
        if baseline_ids & {row["id"] for row in arrived}:
            raise ValueError("模拟新批与基线已训样本 ID 重叠")
        snapshots.append(arrived)
    return snapshots, validation


def main() -> None:
    """按顺序运行指定轮数，打印每轮平台确认的产物身份。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("A", "B", "C"), required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--model-action", choices=("Train", "NoTrain", "InvalidPlan", "PyTRiO"),
                        default="NoTrain")
    parser.add_argument("--model-id", choices=PYTRIO_MODEL_IDS,
                        help="PyTRiO 模式使用的模型；默认 Qwen/Qwen3.8-27B")
    parser.add_argument("--performance-history-mode", choices=("recent", "all"),
                        help="监督性能的历史参照：最近批次或父模型上线后的全部历史")
    parser.add_argument("--performance-history-max-batches", type=int,
                        help="recent 模式最多回看几批；默认 3")
    parser.add_argument("--stream-dir", type=Path,
                        default=SDK_ROOT.parents[1] / "_datasets/processed/monitor-stream-v1")
    parser.add_argument("--output-root", type=Path, default=SDK_ROOT / "simulator/runs")
    parser.add_argument("--expected-sdk-root", type=Path,
                        help="当前工作区的 SDK 目录；启动了另一份项目时立即报错")
    args = parser.parse_args()
    module_paths = verify_local_sources(args.expected_sdk_root)
    print(f"当前 SDK：{SDK_ROOT.resolve()}；选手入口：{module_paths['contest_submission']}", flush=True)
    if not 1 <= args.rounds <= 10:
        parser.error("--rounds 必须在 1..10")
    if args.model_id and args.model_action != "PyTRiO":
        parser.error("--model-id 仅适用于 --model-action PyTRiO")
    if args.performance_history_max_batches is not None and args.performance_history_max_batches < 1:
        parser.error("--performance-history-max-batches 必须是正整数")
    if args.performance_history_mode:
        os.environ["ZHIXUN_PERFORMANCE_HISTORY_MODE"] = args.performance_history_mode
    if args.performance_history_max_batches is not None:
        os.environ["ZHIXUN_PERFORMANCE_HISTORY_MAX_BATCHES"] = str(args.performance_history_max_batches)
    snapshots, validation = prepare_snapshots(args.task, args.stream_dir, args.rounds)
    args.output_root.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{args.task}-{args.model_action.lower()}-", dir=args.output_root))
    # SimulatedPlatform 要求新目录，实际运行组放在空根目录下的 session 子目录。
    platform = SimulatedPlatform(args.task, snapshots, validation, root / "session",
                                 model_action=args.model_action, model_id=args.model_id)
    print(f"本轮绑定模型：{platform.model_name}", flush=True)
    for index in range(1, args.rounds + 1):
        result = platform.run_round(index)
        print(json.dumps({"round": index, "selected_artifact_id": result["selected_artifact_id"],
                          "model_call_ids": result["model_call_ids"]}, ensure_ascii=False))
    print(f"运行产物：{root.resolve()}")


if __name__ == "__main__":
    main()
