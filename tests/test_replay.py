"""验证公开 train 回放的数据边界、非 gate 检索和策略反馈。"""

import json
from pathlib import Path
import tempfile
import unittest

from zhixun_harness.common import digest_file
from zhixun_harness.data.replay import (
    materialize_round, prepare_replay, read_replay_inputs, release_replay_labels,
)
from zhixun_harness.experience.retrieve import retrieve_prior
from zhixun_harness.experience.summary import summarize_non_gate
from zhixun_harness.strategy.replay import choose_replay_parameters


def _write_jsonl(path, rows):
    """在测试临时目录写严格 JSONL，不触碰赛事原始包。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class ReplayTests(unittest.TestCase):
    """只用临时夹具核对回放的来源、释放顺序和历史过滤。"""

    def test_b_groups_stay_whole_and_pool_only_contains_arrived_rows(self):
        """B 的整根轴承只在一个批次出现，未来标签不会提前进入训练池。"""
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            package = root / "baseline"
            train = [{"id": f"{bearing}-{index}", "inputs": {"features": [float(index)] * 34},
                      "answer": float(20 - index), "meta": {"bearing": bearing}}
                     for bearing in ("b1", "b2", "b3", "b4", "b5") for index in range(2)]
            validation = [{"id": "v-1", "inputs": {"features": [0.0] * 34},
                           "answer": 5.0, "meta": {"bearing": "v1"}}]
            _write_jsonl(package / "public/train.jsonl", train)
            _write_jsonl(package / "public/validation.jsonl", validation)
            (package / "checkpoint.npz").write_bytes(b"test-checkpoint")
            spec = {"task_id": "B", "task": "regression", "feature_count": 34,
                    "unit": "minutes", "metric": "rmse", "package_root": package}
            manifest, rows, replay_dir = prepare_replay(spec, root / "runs", 3)
            groups = [{row_id.split("-")[0] for row_id in batch["ids"]} for batch in manifest["batches"]]
            self.assertEqual(sum(len(group) for group in groups), 4)
            self.assertFalse(groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
            pool_path, _, batch = materialize_round(spec, manifest, rows, replay_dir, 1)
            pool_ids = {json.loads(line)["id"] for line in pool_path.read_text(encoding="utf-8").splitlines()}
            self.assertEqual(pool_ids, set(manifest["anchor_ids"]) | set(batch["ids"]))
            self.assertFalse(pool_ids & set(manifest["batches"][1]["ids"]))
            inputs = read_replay_inputs(batch["inputs_path"], spec)
            self.assertTrue(all(set(row) == {"id", "inputs"} for row in inputs))
            released = release_replay_labels(spec, inputs, batch["labels_path"], pool_path)
            self.assertEqual({row["id"] for row in released}, set(batch["ids"]))
            changed = [{**row, "answer": row["answer"] + 1} for row in released]
            changed_path = replay_dir / "changed-labels.jsonl"
            _write_jsonl(changed_path, changed)
            with self.assertRaisesRegex(ValueError, "differ from authorized public train"):
                release_replay_labels(spec, inputs, changed_path, pool_path)
            with self.assertRaisesRegex(ValueError, "existing artifact differs"):
                prepare_replay(spec, root / "runs", 2)

    def test_replay_inputs_reject_answer_field(self):
        """模拟平台输入一旦混入答案，预测前即拒绝。"""
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "inputs.jsonl"
            _write_jsonl(path, [{"id": "x", "inputs": {"features": [0.0] * 34}, "answer": 1}])
            with self.assertRaisesRegex(ValueError, "invalid replay input"):
                read_replay_inputs(path, {"feature_count": 34})

    def test_history_whitelist_excludes_gate_and_changes_next_plan(self):
        """后续计划只看到 selection 结果，并按失败证据降低学习率。"""
        with tempfile.TemporaryDirectory() as temporary:
            run_dir = Path(temporary)
            plan_path = run_dir / "plan.json"
            plan_path.write_text(json.dumps({"learning_rate": 0.002, "epochs": 1, "batch_size": 128}),
                                 encoding="utf-8")
            event = {"task_id": "B", "round_id": "replay-01", "decision_sha256": "sha256:decision",
                     "plan_sha256": digest_file(plan_path),
                     "training_report": {"validation_before": {"rmse": 10.0},
                                         "validation_after": {"rmse": 11.0}},
                     "batch_evidence": {"mode": "public_train_interface_rehearsal",
                                        "metrics": {"rmse": 8.0}, "rows": 2},
                     "gate": {"secret": "GATE-CANARY", "candidate": {"rmse": 1.0}},
                     "accepted": True, "reason": "GATE-CANARY"}
            (run_dir / "event.json").write_text(json.dumps(event), encoding="utf-8")
            state = {"rounds": {"replay-01": {"run_dir": str(run_dir),
                                               "decision_sha256": "sha256:decision",
                                               "event_sha256": digest_file(run_dir / "event.json")}}}
            spec = {"task_id": "B", "task": "regression", "metric": "rmse"}
            context = retrieve_prior(state, ["replay-01"], spec)
            self.assertNotIn("GATE-CANARY", json.dumps(context))
            self.assertNotIn("accepted", context["history"][0])
            summary = summarize_non_gate(context, {**spec, "unit": "minutes"})
            self.assertEqual(summary["items"][0]["kind"], "selection_not_improved")
            self.assertNotIn("GATE-CANARY", json.dumps(summary))
            context["summary"] = summary
            context["summary_sha256"] = "sha256:summary"
            proposal = choose_replay_parameters({"learning_rate": 0.003, "batch_size": 128}, context, spec)
            self.assertEqual(proposal["learning_rate"], 0.001)
            self.assertEqual(proposal["metadata"]["experience_event_ids"], context["source_event_ids"])
            (run_dir / "event.json").write_text(json.dumps({**event, "tampered": True}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "historical event changed"):
                retrieve_prior(state, ["replay-01"], spec)


if __name__ == "__main__":
    unittest.main()
