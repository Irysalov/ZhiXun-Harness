"""本地单轮、旧数据回放和累计快照自动轮次的命令行入口。"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from zhixun_harness.common import read_json, write_once
from zhixun_harness.core.replay import run_replay
from zhixun_harness.core.runner import run_once
from zhixun_harness.core.stream import run_local_stream
from zhixun_harness.data.prepare_public import prepare_public
from zhixun_harness.data.public_stream import prepare_research_stream
from zhixun_harness.data.public_sources import inspect_public_sources
from zhixun_harness.integrations.local_platform import LocalPlatform
from zhixun_harness.integrations.bundle import stage_baselines
from zhixun_harness.tasks.specs import load_spec, preflight


def main():
    """解析 CLI 参数并执行预检、单轮续训、多轮回放或只读状态查询。

    正常结果以 JSON 输出到 stdout；可预期的运行错误写入 stderr，
    并以非零退出码告知调用方。
    """
    parser = argparse.ArgumentParser(prog="python -m zhixun_harness")
    parser.add_argument("--baseline-root", type=Path,
                        default=Path(os.environ.get("ZHIXUN_BASELINE_ROOT", "/app/bundle"
                                             if Path("/app/bundle").is_dir() else str(Path.cwd().parent))))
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
    prepare = sub.add_parser("platform-prepare", help="register local cumulative snapshots")
    prepare.add_argument("--task", choices=("A", "B", "C"), required=True)
    prepare.add_argument("--platform-root", type=Path, required=True)
    prepare.add_argument("--snapshots", type=Path, nargs="+", required=True)
    sources = sub.add_parser("sources-audit", help="verify public A archives without using them for training")
    sources.add_argument("--raw-root", type=Path, required=True)
    sources.add_argument("--output", type=Path, required=True)
    convert = sub.add_parser("prepare-public", help="convert and verify one public A source for research")
    convert.add_argument("--task", choices=("A", "B", "C"), required=True)
    convert.add_argument("--raw-root", type=Path, required=True)
    convert.add_argument("--output-root", type=Path, required=True)
    convert.add_argument("--bearing-root", type=Path)
    bundle = sub.add_parser("stage-baselines", help="copy verified official baseline files into image context")
    bundle.add_argument("--output-root", type=Path, default=Path.cwd() / "bundle")
    research = sub.add_parser("prepare-stream", help="lock public A data roles and create local cumulative rounds")
    research.add_argument("--task", choices=("A", "B", "C"), required=True)
    research.add_argument("--conversion-root", type=Path, required=True)
    research.add_argument("--output-root", type=Path, required=True)
    research.add_argument("--rounds", type=int, default=10)
    stream = sub.add_parser("stream", help="run provisional autonomous decisions on local cumulative batches")
    stream.add_argument("--task", choices=("A", "B", "C"), required=True)
    stream.add_argument("--platform-root", type=Path, required=True)
    stream.add_argument("--max-rounds", type=int)
    stream.add_argument("--strict-linux", action="store_true")
    stream.add_argument("--roles", type=Path, help="locked public A research roles; local simulation only")
    status = sub.add_parser("status", help="read the active local champion and completed rounds")
    status.add_argument("--task", choices=("A", "B", "C"), required=True)
    predict = sub.add_parser("predict", help="independent stdin/stdout baseline prediction entrance")
    predict.add_argument("--task", choices=("A", "B", "C"), required=True)
    predict.add_argument("--checkpoint", type=Path, required=True)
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
        elif args.command == "platform-prepare":
            platform = LocalPlatform.create(args.platform_root, args.task, args.snapshots)
            result = {"status": "prepared", "task_id": args.task,
                      "rounds": len(platform.manifest["rounds"]), "platform_root": str(platform.root)}
        elif args.command == "sources-audit":
            result = inspect_public_sources(args.raw_root)
            write_once(args.output, (json.dumps(result, ensure_ascii=False, sort_keys=True,
                                               indent=2, allow_nan=False) + "\n").encode("utf-8"))
        elif args.command == "prepare-public":
            result = prepare_public(args.task, args.raw_root, args.baseline_root, args.config_root,
                                    args.output_root, bearing_root=args.bearing_root)
        elif args.command == "stage-baselines":
            result = stage_baselines(args.baseline_root, args.config_root, args.output_root)
        elif args.command == "prepare-stream":
            result = prepare_research_stream(args.task, args.baseline_root, args.config_root,
                                             args.conversion_root, args.output_root, args.rounds)
        elif args.command == "stream":
            if args.max_rounds is not None and args.max_rounds < 1:
                raise ValueError("max-rounds must be positive")
            result = run_local_stream(args.task, args.platform_root, args.baseline_root,
                                      args.config_root, args.runs_root, strict_linux=args.strict_linux,
                                      max_rounds=args.max_rounds, roles_path=args.roles)
        elif args.command == "predict":
            spec = load_spec(args.task, args.baseline_root, args.config_root)
            preflight(spec)
            if not args.checkpoint.is_file() or args.checkpoint.is_symlink():
                raise ValueError("prediction checkpoint is unavailable or linked")
            environment = os.environ.copy()
            environment.update(PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1",
                               OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            command = [sys.executable, "-B", "-m", "baselines.predict", "--checkpoint",
                       str(args.checkpoint.resolve())]
            return subprocess.call(command, cwd=spec["package_root"], env=environment,
                                   stdin=sys.stdin, stdout=sys.stdout, stderr=sys.stderr)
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
