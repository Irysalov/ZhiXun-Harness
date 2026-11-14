"""只读核对公开 A 包的三套原始档案，生成禁止直接训练的来源清单。"""

from pathlib import Path
from zipfile import BadZipFile, ZipFile

from zhixun_harness.common import digest_file


ARCHIVES = {
    "A": [("uci-gas/gas-sensor-array-drift-dataset.zip", 9989262,
           "91e8f466f202e7a093d657673ce47311c3e90416f7df3057966058961c351fe4")],
    "B": [
        (f"xjtu-sy-bearing/XJTU-SY_Bearing_Datasets.part{number:02d}.rar", size, sha)
        for number, size, sha in (
            (1, 744488960, "c500657353f089a4ab50212ff4ddfc7b982729e92e2b127440c8ad881d80b968"),
            (2, 744488960, "4dfa6286a8e9c7cec1e925b347642349f36e27ab3f703c90d1d08977b7b4f61f"),
            (3, 744488960, "6929f531284f79e0209246b4ee23b23dd8d4faac1c0c3ff8fb131cda4a18bd3a"),
            (4, 744488960, "2245825acd29bed3b95e7a77879a3fbadf20f4ad4f99486384c714174621597d"),
            (5, 744488960, "e1b0a41a32b865e48ea7981c56f952a960d94335f3496b72eb4a65932f1671bd"),
            (6, 722155640, "df1854821a9d481104476379f7bc045ea1e101427c6e36145cd7677dc7c4a684"),
        )
    ],
    "C": [("nasa-cmapss/CMAPSSData.zip", 12425978,
           "74bef434a34db25c7bf72e668ea4cd52afe5f2cf8e44367c55a82bfd91a5a34f")],
}

SOURCE_RULES = {
    "A": {"groups": "batch1.dat..batch10.dat", "label_rule": "1..6 map to six gas names",
          "feature_rule": "128 numbered finite values in source order"},
    "B": {"groups": "whole bearing; exact archive CSV inventory not yet reproduced",
          "label_rule": "(total snapshots - snapshot index) minutes",
          "feature_rule": "34 channel statistics and spectra; converter not supplied"},
    "C": {"groups": "FD001..FD004, whole training engine",
          "label_rule": "full train sequence: last cycle - current cycle",
          "feature_rule": "3 settings and 21 sensors; official truncated test is excluded"},
}


def inspect_public_sources(raw_root):
    """核对档案大小、SHA 和 ZIP CRC，返回来源及转换边界清单。

    此程序不解压、不生成训练行；转换和分组隔离尚未核验时，清单将
    ``eligible_for_training`` 固定为 false。B 的 RAR 多卷测试另见来源文档。
    """
    raw_root = Path(raw_root).resolve()
    tasks = {}
    for task_id, entries in ARCHIVES.items():
        archives = []
        for relative, expected_size, expected_sha in entries:
            path = raw_root / relative
            if not path.is_file() or path.is_symlink() or path.stat().st_size != expected_size:
                raise ValueError(f"missing or changed public source: {path}")
            sha = digest_file(path)
            if sha != f"sha256:{expected_sha}":
                raise ValueError(f"public source SHA changed: {path}")
            if path.suffix == ".zip":
                try:
                    with ZipFile(path) as archive:
                        damaged = archive.testzip()
                        names = archive.namelist()
                except BadZipFile as error:
                    raise ValueError(f"invalid public ZIP: {path}") from error
                if damaged:
                    raise ValueError(f"damaged ZIP member: {damaged}")
                required = ([f"batch{number}.dat" for number in range(1, 11)]
                            if task_id == "A" else
                            [f"train_FD{number:03d}.txt" for number in range(1, 5)])
                if any(not any(name.endswith(member) for name in names) for member in required):
                    raise ValueError(f"public ZIP lacks expected source groups: {path}")
            archives.append({"path": str(path), "size_bytes": expected_size, "sha256": sha})
        tasks[task_id] = {"archives": archives, **SOURCE_RULES[task_id],
                          "conversion_status": "not_reproduced",
                          "eligible_for_training": False,
                          "reason": "source-to-JSONL mapping and allowed split not yet verified"}
    return {"format": "zhixun.public-sources.v1", "raw_root": str(raw_root),
            "data_package": "public_A", "tasks": tasks}
