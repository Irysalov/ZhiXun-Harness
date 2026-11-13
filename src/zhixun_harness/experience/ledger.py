"""把已完成轮次的事实写成不可变的本地经验事件。"""

import json

from zhixun_harness.common import write_once


def record(path, event):
    """将 ``event`` 写入指定 JSON 文件；相同内容可重试，最后返回原事件。"""
    write_once(path, (json.dumps(event, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode())
    return event
