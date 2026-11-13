"""按公开 train 的确定性批次执行本地多轮接口回放。"""

import json
from pathlib import Path

from zhixun_harness.common import digest_file, read_json, write_once
from zhixun_harness.core.runner import run_once
from zhixun_harness.data.replay import materialize_round, prepare_replay
from zhixun_harness.experience.retrieve import retrieve_prior
from zhixun_harness.experience.summary import summarize_non_gate
from zhixun_harness.strategy.replay import choose_replay_parameters
from zhixun_harness.tasks.specs import load_spec, preflight


def run_replay(task_id, rounds, baseline_root, config_root, runs_root, *, strict_linux=False,
               stop_after_round=None):
    """顺序执行有标签模拟批次，并在重试时核对已完成轮次。

    ``stop_after_round`` 仅用于演示进程间恢复。该回放没有真实新数据：
    初始检查点已经见过原公开 train，所有 gate 也只构成本地开发门。
    """
    if stop_after_round is not None and (type(stop_after_round) is not int or
                                         not 1 <= stop_after_round <= rounds):
        raise ValueError("stop-after-round must be within replay rounds")
    spec = load_spec(task_id, baseline_root, config_root)
    checked = preflight(spec, strict_linux=strict_linux)
    runs_root = Path(runs_root).resolve()
    manifest, source_rows, replay_dir = prepare_replay(spec, runs_root, rounds)
    manifest_sha = digest_file(replay_dir / "manifest.json")
    expected_ids = [f"replay-{number:02d}" for number in range(1, rounds + 1)]
    state_path = runs_root / "state" / f"{task_id}.json"
    results = []
    for number, round_id in enumerate(expected_ids, 1):
        pool_path, _, batch = materialize_round(spec, manifest, source_rows, replay_dir, number)
        state = read_json(state_path) if state_path.is_file() else {"rounds": {}}
        if set(state["rounds"]) - set(expected_ids):
            raise ValueError("replay runs-root contains unrelated completed rounds")
        context = retrieve_prior(state, expected_ids[:number - 1], spec)
        summary = summarize_non_gate(context, spec)
        summary_path = replay_dir / f"summary-{number:02d}.json"
        write_once(summary_path, (json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2,
                                             allow_nan=False) + "\n").encode("utf-8"))
        context["summary"] = summary
        context["summary_sha256"] = digest_file(summary_path)
        context_path = replay_dir / f"experience-{number:02d}.json"
        write_once(context_path, (json.dumps(context, ensure_ascii=False, sort_keys=True, indent=2,
                                             allow_nan=False) + "\n").encode("utf-8"))
        parameters = choose_replay_parameters(checked["profile"], context, spec)
        result = run_once(task_id, round_id, baseline_root, config_root, runs_root,
                          epochs=parameters["epochs"], learning_rate=parameters["learning_rate"],
                          batch_size=parameters["batch_size"], strict_linux=strict_linux,
                          replay={"train_path": pool_path, "batch_inputs_path": batch["inputs_path"],
                                  "batch_labels_path": batch["labels_path"],
                                  "manifest_sha256": manifest_sha,
                                  "pool_manifest_sha256": digest_file(replay_dir / f"pool-{number:02d}.json"),
                                  "experience_context_sha256": digest_file(context_path),
                                  "plan_metadata": parameters["metadata"]})
        # 每轮提交后立即生成派生摘要，末轮也留下完整经验；下一轮会重新核验原事件。
        committed = read_json(state_path)
        after_context = retrieve_prior(committed, expected_ids[:number], spec)
        after_summary = summarize_non_gate(after_context, spec)
        after_summary_path = replay_dir / f"summary-after-{number:02d}.json"
        write_once(after_summary_path, (json.dumps(after_summary, ensure_ascii=False, sort_keys=True, indent=2,
                                                   allow_nan=False) + "\n").encode("utf-8"))
        results.append({"round_id": round_id, "status": result["status"],
                        "run_dir": result["run_dir"], "accepted": result["decision"]["accepted"],
                        "learning_rate": parameters["learning_rate"],
                        "experience_events": len(context["history"]),
                        "summary_sha256": digest_file(after_summary_path),
                        "batch_rows": len(batch["ids"])})
        if number == stop_after_round:
            break
    final_state = read_json(state_path)
    return {"status": "paused_after_round" if stop_after_round is not None else "completed",
            "task_id": task_id, "mode": manifest["mode"], "manifest_sha256": manifest_sha,
            "completed_rounds": results, "champion_sha256": final_state["champion"]["checkpoint_sha256"],
            "checkpoint_already_saw_all_train": True, "gate_reuse_is_development_only": True}
