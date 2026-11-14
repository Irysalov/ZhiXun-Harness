"""审计平台累计快照，区分真正新增的样本和重复下发的历史样本。"""

from zhixun_harness.common import digest_file, digest_json
from zhixun_harness.data.audit import group_key, read_public


SNAPSHOT_FORMAT = "zhixun.snapshot.v1"


def inspect_snapshot(path, spec, previous=None, expected_paths=None):
    """读取带标签的本轮累计 JSONL，返回样本和可持久保存的差分清单。

    ``previous`` 是上一轮已确认快照清单。返回的 ``new_ids`` 只包含
    首次出现的 ID；旧 ID 内容变化或旧 ID 消失会单独列出，调用方不得
    将它们静默当作新训练样本。正式平台若允许修订，需另建版本规则。
    """
    rows, _, _, _ = read_public(path, spec, expected_paths)
    if previous is not None and (previous.get("format") != SNAPSHOT_FORMAT or
                                 previous.get("task_id") != spec["task_id"] or
                                 not isinstance(previous.get("row_sha256"), dict)):
        raise ValueError("previous snapshot manifest has wrong task or format")

    row_sha = {row["id"]: digest_json(row) for row in rows}
    before = {} if previous is None else previous["row_sha256"]
    new_ids = [row["id"] for row in rows if row["id"] not in before]
    unchanged_ids = [row["id"] for row in rows if before.get(row["id"]) == row_sha[row["id"]]]
    revised_ids = [row["id"] for row in rows if row["id"] in before and
                   before[row["id"]] != row_sha[row["id"]]]
    missing_ids = sorted(set(before) - set(row_sha))
    manifest = {"format": SNAPSHOT_FORMAT, "task_id": spec["task_id"],
                "snapshot_sha256": digest_file(path), "row_sha256": row_sha,
                "new_ids": new_ids, "unchanged_ids": unchanged_ids,
                "revised_ids": revised_ids, "missing_ids": missing_ids,
                "groups": sorted({group_key(row, spec["task_id"]) for row in rows}),
                "usable_for_training": not revised_ids and not missing_ids}
    return rows, manifest
