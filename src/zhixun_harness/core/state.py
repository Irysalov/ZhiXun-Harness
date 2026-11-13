"""维护可恢复的任务状态，并用操作系统文件锁保护活跃 Champion。"""

from contextlib import contextmanager
import os
from pathlib import Path

from zhixun_harness.common import atomic_json, digest_file, read_json


@contextmanager
def task_lock(path):
    """在执行一轮期间独占任务锁，防止两个进程同时修改活跃状态。

    Windows 与 Linux 分别使用系统文件锁；进程退出后锁由系统释放。
    无法立即取得锁时抛错，不等待其他进程完成。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        stream.seek(0)
        if stream.read(1) == b"":
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def load_or_initialize(path, spec, preflight):
    """加载任务状态；首次运行时从赛事提供的检查点建立 Champion。

    输入为状态文件路径、任务契约和预检结果。每次加载都核对活跃检查点
    SHA，避免文件被改后继续作为下一轮父模型；返回持锁期间可更新的状态字典。
    """
    path = Path(path)
    if path.exists():
        state = read_json(path)
    else:
        checkpoint = spec["package_root"] / "checkpoint.npz"
        state = {"format": "zhixun.state.v1", "task_id": spec["task_id"], "rounds": {},
                 "champion": {"checkpoint": str(checkpoint), "checkpoint_sha256": digest_file(checkpoint),
                              "profile": preflight["profile"],
                              "profile_sha256": preflight["source_sha256"][f"baselines/configs/{spec['task_id']}.json"],
                              "source_sha256": {name: preflight["source_sha256"][f"baselines/{name}"]
                                                for name in ("model.py", "data.py", "train.py", "predict.py")},
                              "origin": "supplied_baseline"}}
        atomic_json(path, state)
    if state.get("format") != "zhixun.state.v1" or state.get("task_id") != spec["task_id"]:
        raise ValueError("active state has wrong format or task")
    champion = state["champion"]
    if digest_file(champion["checkpoint"]) != champion["checkpoint_sha256"]:
        raise ValueError("active champion checkpoint changed")
    return state
