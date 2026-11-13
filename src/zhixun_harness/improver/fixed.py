"""调用固定 Strategy，为本地单轮续训生成可追溯的训练计划。"""

from zhixun_harness.strategy.fixed import resolve_fixed_parameters


def make_fixed_plan(round_id, profile, parent_sha, train_sha, selection_sha,
                    epochs, learning_rate, batch_size):
    """生成与轮次、父检查点及公开数据摘要绑定的固定训练计划。

    输入包括轮次 ID、原包配置、父检查点 SHA，以及训练集和 selection 集 SHA。
    参数先由 ``resolve_fixed_parameters`` 校验；返回的字典由 runner 保存为
    ``plan.json``，再交给原包训练适配器。本实现不读取 gate 结果，也不调用 Qwen。
    """
    parameters = resolve_fixed_parameters(profile, epochs, learning_rate, batch_size)
    return {"kind": "fixed_local_baseline", "stage_id": round_id,
            "parent_checkpoint_sha256": parent_sha, "train_sha256": train_sha,
            "selection_sha256": selection_sha, **parameters}
