"""从原包公开 train 构造可追溯的本地多轮接口回放。"""

from collections import defaultdict
import hashlib
import json
from pathlib import Path

from zhixun_harness.common import digest_file, digest_json, read_json, write_once
from zhixun_harness.data.audit import (
    _feature_paths, _reject_constant, _unique_object, group_key, read_public,
)


def _jsonl(rows):
    """按原顺序编码样本，供不可变的批次和训练池文件使用。"""
    return ("".join(json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
                    for row in rows)).encode("utf-8")


def _partition_key(row, task_id):
    """A 以样本为单位；B/C 分别以整根轴承或整台发动机为单位。"""
    return row["id"] if task_id == "A" else group_key(row, task_id)


def prepare_replay(spec, runs_root, rounds):
    """固定公开 train 的锚点与批次，返回清单、源行和回放目录。

    此回放只用于接口测试：初始检查点已见过整份 train。分区不读取
    ``answer``，但公开原文件本来有标签，因此不构成真实标签保密机制。
    """
    if type(rounds) is not int or not 1 <= rounds <= 10:
        raise ValueError("replay rounds must be in 1..10")
    source = spec["package_root"] / "public/train.jsonl"
    validation = spec["package_root"] / "public/validation.jsonl"
    rows, train_ids, train_groups, paths = read_public(source, spec)
    _, validation_ids, validation_groups, _ = read_public(validation, spec, paths)
    if train_ids & validation_ids or train_groups & validation_groups:
        raise ValueError("public train/validation overlap")

    by_group = defaultdict(list)
    for row in rows:
        by_group[_partition_key(row, spec["task_id"])].append(row["id"])
    keys = sorted(by_group, key=lambda key: (hashlib.sha256(key.encode("utf-8")).hexdigest(), key))
    anchor_count = max(1, len(keys) // 4)
    if len(keys) - anchor_count < rounds:
        raise ValueError("too few distinct public-train groups for requested replay rounds")
    anchor_ids = set(sample for key in keys[:anchor_count] for sample in by_group[key])
    batch_ids = [set() for _ in range(rounds)]
    for index, key in enumerate(keys[anchor_count:]):
        batch_ids[index % rounds].update(by_group[key])

    replay_dir = Path(runs_root).resolve() / "replay" / spec["task_id"]
    batches = []
    for index, ids in enumerate(batch_ids, 1):
        current = [row for row in rows if row["id"] in ids]
        inputs = [{"id": row["id"], "inputs": row["inputs"]} for row in current]
        labels_path = replay_dir / f"batch-{index:02d}.jsonl"
        inputs_path = replay_dir / f"batch-{index:02d}-inputs.jsonl"
        write_once(labels_path, _jsonl(current))
        write_once(inputs_path, _jsonl(inputs))
        batches.append({"round": index, "ids": [row["id"] for row in current],
                        "groups": len({_partition_key(row, spec["task_id"]) for row in current}),
                        "labels_path": str(labels_path), "labels_sha256": digest_file(labels_path),
                        "inputs_path": str(inputs_path), "inputs_sha256": digest_file(inputs_path)})
    manifest = {"format": "zhixun.public-train-replay.v1", "task_id": spec["task_id"],
                "mode": "interface_rehearsal_not_new_data", "rounds": rounds,
                "source_path": str(source), "source_sha256": digest_file(source),
                "validation_sha256": digest_file(validation),
                "initial_checkpoint_sha256": digest_file(spec["package_root"] / "checkpoint.npz"),
                "partition_unit": "sample_id" if spec["task_id"] == "A" else "whole_device",
                "anchor_ids": [row["id"] for row in rows if row["id"] in anchor_ids],
                "batches": batches, "checkpoint_already_saw_all_train": True,
                "gate_reuse_is_development_only": True}
    manifest_path = replay_dir / "manifest.json"
    write_once(manifest_path, (json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2,
                                         allow_nan=False) + "\n").encode("utf-8"))
    if read_json(manifest_path) != manifest:
        raise ValueError("replay manifest changed")
    return manifest, rows, replay_dir


def materialize_round(spec, manifest, rows, replay_dir, round_number):
    """生成第 N 轮累计训练池，只包含锚点和已到达的公开 train 批次。"""
    if type(round_number) is not int or not 1 <= round_number <= manifest["rounds"]:
        raise ValueError("invalid replay round")
    source = spec["package_root"] / "public/train.jsonl"
    if digest_file(source) != manifest["source_sha256"]:
        raise ValueError("public train changed after replay preparation")
    allowed = set(manifest["anchor_ids"])
    for batch in manifest["batches"][:round_number]:
        allowed.update(batch["ids"])
    pool = [row for row in rows if row["id"] in allowed]
    pool_path = replay_dir / f"train-pool-{round_number:02d}.jsonl"
    write_once(pool_path, _jsonl(pool))
    pool_manifest = {"format": "zhixun.replay-pool.v1", "task_id": spec["task_id"],
                     "round": round_number, "source_sha256": manifest["source_sha256"],
                     "rows": len(pool), "ids_sha256": digest_json([row["id"] for row in pool]),
                     "train_sha256": digest_file(pool_path),
                     "current_batch_sha256": manifest["batches"][round_number - 1]["labels_sha256"]}
    write_once(replay_dir / f"pool-{round_number:02d}.json",
               (json.dumps(pool_manifest, ensure_ascii=False, sort_keys=True, indent=2,
                           allow_nan=False) + "\n").encode("utf-8"))
    return pool_path, pool_manifest, manifest["batches"][round_number - 1]


def read_replay_inputs(path, spec):
    """只读取无标签批次；预测完成前不打开对应的标签文件。"""
    path = Path(path)
    if not path.is_file() or path.is_symlink() or path.stat().st_size > 128 * 1024 * 1024:
        raise ValueError("invalid replay input file")
    result, ids = [], set()
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line, object_pairs_hook=_unique_object, parse_constant=_reject_constant)
            if (not isinstance(row, dict) or set(row) != {"id", "inputs"} or
                    not isinstance(row["id"], str) or not row["id"] or row["id"] in ids or
                    not isinstance(row["inputs"], dict) or
                    len(tuple(_feature_paths(row["inputs"]))) != spec["feature_count"]):
                raise ValueError(f"invalid replay input at line {number}")
            ids.add(row["id"])
            result.append(row)
    if not result:
        raise ValueError("empty replay batch")
    return result


def release_replay_labels(spec, input_rows, labels_path, pool_path):
    """预测后核对模拟标签与输入、训练池及原公开 train 完全一致。"""
    source = spec["package_root"] / "public/train.jsonl"
    original, _, _, paths = read_public(source, spec)
    labels, _, _, _ = read_public(labels_path, spec, paths)
    pool, _, _, _ = read_public(pool_path, spec, paths)
    source_by_id = {row["id"]: row for row in original}
    if ([{"id": row["id"], "inputs": row["inputs"]} for row in labels] != input_rows or
            any(source_by_id.get(row["id"]) != row for row in labels + pool) or
            not {row["id"] for row in labels} <= {row["id"] for row in pool}):
        raise ValueError("replay labels or pool differ from authorized public train")
    return labels
