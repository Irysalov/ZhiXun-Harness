"""本地单轮与公开 train 多轮回放的命令行入口；正式平台尚未接入。"""

import argparse
import json
from pathlib import Path
import sys

from zhixun_harness.common import read_json
from zhixun_harness.core.replay import run_replay
from zhixun_harness.core.runner import run_once
from zhixun_harness.tasks.specs import load_spec, preflight


def main():
    """解析 CLI 参数并执行预检、单轮续训、多轮回放或只读状态查询。

    正常结果以 JSON 输出到 stdout；可预期的运行错误写入 stderr，
    并以非零退出码告知调用方。
    """
    parser = argparse.ArgumentParser(prog="python -m zhixun_harness")
    parser.add_argument("--baseline-root", type=Path, default=Path.cwd().parent)
    parser.add_argument("--config-root", type=Path, default=Path.cwd() / "configs")
    parser.add_argument("--runs-root", type=Path, default=Path.cwd() / "runs")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("preflight", help="inspect the unmodified public baseline package")
    check.add_argument("--task", choices=("A", "B", "C"), required=True)
    check.add_argument("--strict-linux", action="store_true")
    run = sub.add_parser("run-once", help="run one fixed local continuation and independent gate")
    run.add_argument("--task", choices=("A", "B", "C"), required=True)
    run.add_argument("--round-id", default="local-1")
    run.add_argument("--epochs", type=int, default=1)
    run.add_argument("--learning-rate", type=float)
    run.add_argument("--batch-size", type=int)
    run.add_argument("--stop-after-train", action="store_true", help="test recovery before gate/promotion")
    run.add_argument("--strict-linux", action="store_true")
    replay = sub.add_parser("replay", help="rehearse labeled batches from already-seen public train")
    replay.add_argument("--task", choices=("A", "B", "C"), required=True)
    replay.add_argument("--rounds", type=int, default=3)
    replay.add_argument("--stop-after-round", type=int, help="exercise restart between completed rounds")
    replay.add_argument("--strict-linux", action="store_true")
    status = sub.add_parser("status", help="read the active local champion and completed rounds")
    status.add_argument("--task", choices=("A", "B", "C"), required=True)
    args = parser.parse_args()
    try:
        if args.command == "preflight":
            result = preflight(load_spec(args.task, args.baseline_root, args.config_root), args.strict_linux)
        elif args.command == "run-once":
            result = run_once(args.task, args.round_id, args.baseline_root, args.config_root, args.runs_root,
                              epochs=args.epochs, learning_rate=args.learning_rate, batch_size=args.batch_size,
                              stop_after_train=args.stop_after_train, strict_linux=args.strict_linux)
        elif args.command == "replay":
            result = run_replay(args.task, args.rounds, args.baseline_root, args.config_root, args.runs_root,
                                strict_linux=args.strict_linux, stop_after_round=args.stop_after_round)
        else:
            path = args.runs_root / "state" / f"{args.task}.json"
            result = read_json(path) if path.is_file() else {"status": "not_started", "task_id": args.task}
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False))
    except (OSError, ValueError, RuntimeError) as error:
        print(f"zhixun-harness: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
