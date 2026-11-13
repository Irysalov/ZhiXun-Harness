"""产物读写与 SHA256 摘要工具，保证重试时能核对文件身份。"""

import hashlib
import json
import os
from pathlib import Path
import tempfile


def digest_bytes(data):
    """计算字节串的 SHA256，返回带 ``sha256:`` 前缀的身份摘要。"""
    return "sha256:" + hashlib.sha256(data).hexdigest()


def digest_file(path):
    """分块计算文件 SHA256，避免一次性将检查点读入内存。"""
    hasher = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hasher.update(block)
    return "sha256:" + hasher.hexdigest()


def digest_json(value):
    """先按固定键顺序编码 JSON，再计算摘要，避免字典插入顺序影响结果。"""
    return digest_bytes(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())


def read_json(path):
    """从指定路径读取 UTF-8 编码的 JSON 产物并返回解析结果。"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def atomic_write(path, data):
    """先将字节写入同目录临时文件并同步到磁盘，再原子替换目标文件。

    这样进程中断时，目标文件不会只写入一半；``data`` 必须是字节串。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, prefix=".staging-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_json(path, value):
    """将对象格式化为 UTF-8 JSON，并通过 ``atomic_write`` 原子写入。"""
    atomic_write(path, (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8"))


def write_once(path, data):
    """仅在产物不存在时写入；重试时要求已有内容与 ``data`` 完全一致。

    内容不一致会报错，防止同一运行目录的证据被悄悄覆盖。
    """
    path = Path(path)
    if path.exists():
        if digest_file(path) != digest_bytes(data):
            raise ValueError(f"existing artifact differs: {path}")
        return
    atomic_write(path, data)
