"""打包当前 SDK 1.0.5 提交版及其本地复现所需的源代码。"""

from __future__ import annotations

import os
import zipfile
from pathlib import Path


REPO = Path(__file__).resolve().parents[2]
SDK = REPO / "SDK"
OUTPUT = SDK / "提交材料" / "07_项目源代码.zip"
PREFIX = "ZhiXun-Harness-source"
ALLOWED_SUFFIXES = {".py", ".md", ".txt", ".json", ".toml"}
EXCLUDED_DIRS = {"__pycache__", "runs", ".pytest_cache", ".venv", "build", "dist"}


def source_files() -> list[Path]:
    """选择当前协议源码及文档，不收集数据、权重和运行产物。"""
    selected = [REPO / name for name in ("README.md", "LICENSE", ".dockerignore",
                                              "pyproject.toml")]
    selected += [SDK / name for name in ("contest-harness-sdk-1.0.5.txt", "版本说明.md",
                                         "关键实验说明.md")]
    for folder in (SDK / "contest-harness-sdk-1.0.5", SDK / "submission",
                   SDK / "simulator", SDK / "industrial_baselines", SDK / "tools"):
        for path in folder.rglob("*"):
            if (path.is_file() and path.suffix.lower() in ALLOWED_SUFFIXES and
                    not any(part in EXCLUDED_DIRS for part in path.relative_to(folder).parts)):
                selected.append(path)
    selected.append(SDK / "submission" / "Dockerfile")
    selected.append(SDK / "contest-harness-sdk-1.0.5" / "example" / "Dockerfile")
    missing = [path for path in selected if not path.is_file()]
    if missing:
        raise FileNotFoundError(missing)
    return sorted(set(selected), key=lambda path: str(path.relative_to(REPO)))


def main() -> None:
    """原子替换提交源码包，并校验路径、大小及新版 SDK 文件。"""
    files = source_files()
    staging = OUTPUT.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(staging, "w", compression=zipfile.ZIP_DEFLATED,
                             compresslevel=9, strict_timestamps=False) as archive:
            for path in files:
                name = f"{PREFIX}/{path.relative_to(REPO).as_posix()}"
                archive.write(path, name)
        with zipfile.ZipFile(staging) as archive:
            names = archive.namelist()
            if (archive.testzip() is not None or len(names) != len(set(names)) or
                    not any("/contest-harness-sdk-1.0.5/contest_harness/round.py" in name
                            for name in names) or
                    any("contest-harness-sdk-1.0.2" in name for name in names)):
                raise ValueError("源码包清单或文件校验失败")
        if staging.stat().st_size > 50 * 1024 * 1024:
            raise ValueError("源码包超过 50 MiB 提交上限")
        os.replace(staging, OUTPUT)
    finally:
        if staging.exists():
            staging.unlink()
    print(f"{OUTPUT}: {len(files)} files, {OUTPUT.stat().st_size} bytes")


if __name__ == "__main__":
    main()
