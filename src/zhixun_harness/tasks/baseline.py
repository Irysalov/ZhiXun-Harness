"""通过子进程调用原始包的预测与续训 CLI，不改动原始工业模型。"""

import json
import os
from pathlib import Path
import subprocess
import sys

from zhixun_harness.common import digest_file, read_json, write_once


def _environment():
    """返回子进程环境：限制 CPU 数学库线程并禁止生成字节码缓存。"""
    environment = os.environ.copy()
    environment.update(PYTHONDONTWRITEBYTECODE="1", BASELINE_CPU_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return environment


def predict_rows(spec, checkpoint, rows, output_path, timeout=180):
    """调用原包 ``baselines.predict``，并按输入顺序保存预测结果。

    预测请求仅传 ``task`` 和 ``inputs``，不传标签或 ``meta``。
    校验输出条数后，返回与 ``rows`` 对齐的预测列表；写入的 JSONL
    额外带样本 ID，便于后续按 ID 对齐和追溯。
    """
    request = "".join(json.dumps({"task": spec["task"], "inputs": row["inputs"]},
                                 ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n" for row in rows)
    result = subprocess.run([sys.executable, "-B", "-m", "baselines.predict", "--checkpoint", str(checkpoint)],
                            cwd=spec["package_root"], env=_environment(), input=request, text=True,
                            encoding="utf-8", capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"baseline prediction failed ({result.returncode}): {result.stderr[-2000:]}")
    lines = result.stdout.splitlines()
    if len(lines) != len(rows):
        raise ValueError(f"prediction returned {len(lines)} rows, expected {len(rows)}")
    outputs = [json.loads(line) for line in lines]
    data = "".join(json.dumps({"id": row["id"], **output}, ensure_ascii=False, separators=(",", ":"),
                              allow_nan=False) + "\n" for row, output in zip(rows, outputs)).encode("utf-8")
    write_once(output_path, data)
    return outputs


def validate_candidate(spec, output_dir, parent_sha, train_sha, selection_sha, profile_sha, preflight, plan):
    """核验候选产物完整性及训练报告中的父模型、数据和代码血缘。

    输入包括预期的各项 SHA、预检结果和训练计划；返回通过核验的训练报告。
    新训练结束和中断后续跑都调用本函数。候选目录不完整时保留现场并报错，
    避免用新产物覆盖需要排查的失败记录。
    """
    report_path = output_dir / "training.json"
    checkpoint = output_dir / "checkpoint.npz"
    history = output_dir / "history.jsonl"
    if any(not path.is_file() or path.is_symlink() for path in (report_path, checkpoint, history)):
        raise ValueError("candidate output is incomplete; preserve it for inspection")
    if checkpoint.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("candidate checkpoint exceeds 64 MiB artifact limit")
    report = read_json(report_path)
    # 报告必须同时对应本轮父模型、实际数据、任务配置和已批准计划。
    if (report.get("profile") != spec["task_id"] or report.get("task") != spec["task"] or
            report.get("parent_checkpoint_sha256") != parent_sha or report.get("train_sha256") != train_sha or
            report.get("validation_sha256") != selection_sha or report.get("profile_sha256") != profile_sha or
            report.get("checkpoint_sha256") != digest_file(checkpoint) or
            report.get("stage_id") != plan["stage_id"] or report.get("learning_rate") != plan["learning_rate"] or
            report.get("batch_size") != plan["batch_size"] or
            report.get("configuration", {}).get("requested_epochs") != plan["epochs"] or
            report.get("final_steps", 0) <= report.get("initial_steps", 0) or
            report.get("final_epochs", 0) <= report.get("initial_epochs", 0)):
        raise ValueError("candidate training report failed lineage checks")
    expected_code = {name: preflight["source_sha256"][f"baselines/{name}"]
                     for name in ("model.py", "data.py", "train.py", "predict.py")}
    if report.get("source_sha256") != expected_code:
        raise ValueError("candidate used unexpected baseline source")
    if spec["task_id"] == "B" and report.get("target_unit") != "minutes":
        raise ValueError("B candidate has wrong target unit")
    return report


def train_candidate(spec, parent, train_path, selection_path, output_dir, plan, preflight, timeout=600):
    """调用原包训练器续训候选，或核验后复用已有完整候选。

    返回 ``(training_report, trained_now)``；后者说明本次是否实际启动训练。
    原始包保持只读，训练器的验证输入只使用 selection 集，不接触 gate。
    """
    parent_sha = digest_file(parent)
    train_sha, selection_sha = digest_file(train_path), digest_file(selection_path)
    profile_sha = preflight["source_sha256"][f"baselines/configs/{spec['task_id']}.json"]
    if output_dir.exists():
        return validate_candidate(spec, output_dir, parent_sha, train_sha, selection_sha, profile_sha, preflight, plan), False
    # 首轮从赛事初始检查点续训；后续轮次从已接受的 Champion 检查点续训。
    command = [sys.executable, "-B", "-m", "baselines.train", "--profile", spec["task_id"],
               "--train", str(train_path), "--validation", str(selection_path),
               "--from-baseline" if parent == spec["package_root"] / "checkpoint.npz" else "--resume", str(parent),
               "--output", str(output_dir), "--stage-id", plan["stage_id"], "--epochs", str(plan["epochs"]),
               "--learning-rate", str(plan["learning_rate"]), "--batch-size", str(plan["batch_size"])]
    result = subprocess.run(command, cwd=spec["package_root"], env=_environment(), text=True,
                            encoding="utf-8", capture_output=True, timeout=timeout, check=False)
    if result.returncode:
        raise RuntimeError(f"baseline training failed ({result.returncode}): {result.stderr[-2000:]}")
    return validate_candidate(spec, output_dir, parent_sha, train_sha, selection_sha, profile_sha, preflight, plan), True
