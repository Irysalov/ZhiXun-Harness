"""离线比较 C 父模型与单层 CNN 的预测混合；gate 选比例后才看封存折。"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

SDK_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SDK_ROOT))
sys.path.insert(0, str(SDK_ROOT / "submission"))

from simulator.analyze_c_single_channels import engine_id, verify_isolation
from simulator.experiments import load_public
from zhixun_sdk.industrial import predict_rows
from zhixun_sdk.verifier import group_guard, local_gate


SUFFIX = Path("benchmark/task-grouped/C/holdout-engine-fold-06/uniform/structure-aware")
RUNS = {
    "original_roles": (SDK_ROOT / "simulator/runs/c-single-cnn-channels-20261126/"
                       "3x16-mean-12") / SUFFIX,
    "balanced_roles": (SDK_ROOT / "simulator/runs/c-balanced-gate-20261127") / SUFFIX,
}
ALPHAS = (.1, .25, .5, .75, 1.0)


def _blend(parent: list[dict], candidate: list[dict], alpha: float) -> list[dict]:
    """按固定比例合成两份逐行回归预测；两模型都只读取当前及过去输入。"""
    return [{"outputs": {"value": ((1 - alpha) * old["outputs"]["value"] +
                                   alpha * new["outputs"]["value"])}}
            for old, new in zip(parent, candidate)]


def _rmse(rows: list[dict], outputs: list[dict]) -> float:
    """计算封存行上的循环 RMSE，只用于方案选择结束后的独立检查。"""
    return math.sqrt(sum((output["outputs"]["value"] - row["answer"]) ** 2
                         for row, output in zip(rows, outputs)) / len(rows))


def analyze() -> list[dict]:
    """分别在两种既有数据角色下，用第四轮 gate 选择父/CNN 混合比例。"""
    _, _, _, hidden = load_public("C", 6, 20261123, "task-grouped")
    hidden_devices = {engine_id(row["id"]) for row in hidden}
    results = []  # 每套数据角色的 gate 选择和封存评分。
    for name, root in RUNS.items():
        verify_isolation(root, hidden_devices)
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        trial_result = next(item for item in summary["events"][3]["trial_results"]
                            if item.get("candidate_artifact_id") and item["accepted"])
        fourth = root / "platform/round-04"
        workspace = next((fourth / "workspace").glob("zhixun-C-*"))
        gate_file = next(workspace.glob("trial-*/gate.jsonl"))
        gate_rows = [json.loads(line) for line in gate_file.read_text(encoding="utf-8").splitlines()]
        parent_checkpoint = fourth / "previous/checkpoint.npz"
        candidate_checkpoint = fourth / trial_result["candidate_artifact_id"] / "checkpoint.npz"
        report = json.loads((candidate_checkpoint.parent / "training.json").read_text(encoding="utf-8"))
        parent_gate = predict_rows("C", parent_checkpoint, gate_rows)
        candidate_gate = predict_rows("C", candidate_checkpoint, gate_rows)
        scores = []  # 所有比例预先固定，只用公开 gate 排序。
        for alpha in ALPHAS:
            mixed = _blend(parent_gate, candidate_gate, alpha)
            gate = local_gate("C", gate_rows, parent_gate, mixed, [], report, None)
            groups = group_guard("C", gate_rows, parent_gate, mixed)
            scores.append({"alpha": alpha, "gate_rmse": round(gate["candidate"], 3),
                           "group_gain": round(groups.get("group_macro_gain", 0), 4),
                           "worst_group_gain": round(groups.get("worst_group_gain", 0), 4),
                           "accepted": gate["accepted"] and groups["accepted"]})
        eligible = [item for item in scores if item["accepted"]]
        chosen = min(eligible, key=lambda item: item["gate_rmse"]) if eligible else None
        parent_hidden = predict_rows("C", parent_checkpoint, hidden)
        candidate_hidden = predict_rows("C", candidate_checkpoint, hidden)
        chosen_hidden = (_blend(parent_hidden, candidate_hidden, chosen["alpha"])
                         if chosen else parent_hidden)
        results.append({"role_mode": name, "gate_rows": len(gate_rows),
                        "gate_fd": sorted({row["id"].split("_", 1)[0] for row in gate_rows}),
                        "alphas": scores, "selected": chosen,
                        "hidden_parent_rmse": round(_rmse(hidden, parent_hidden), 3),
                        "hidden_candidate_rmse": round(_rmse(hidden, candidate_hidden), 3),
                        "hidden_selected_rmse": round(_rmse(hidden, chosen_hidden), 3)})
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return results


if __name__ == "__main__":
    analyze()
