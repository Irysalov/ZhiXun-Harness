"""核验训练提案的任务身份、证据边界及原训练器支持的参数。"""

from zhixun_harness.strategy.fixed import resolve_fixed_parameters


def approve_plan(proposal, evidence, profile, spec):
    """批准合法的规则提案；同一接口以后也用于约束 Qwen 提案。"""
    if not isinstance(proposal, dict) or set(proposal) != {
            "strategy_version", "evidence_scope", "action", "reason", "parameters",
            "warning_round_ids"}:
        raise ValueError("plan schema is invalid")
    if proposal["evidence_scope"] != "new_rows_and_selection_no_gate" or not proposal["reason"]:
        raise ValueError("plan uses an unauthorized evidence scope")
    if proposal["action"] == "NoTrain":
        if proposal["parameters"] is not None or proposal["warning_round_ids"]:
            raise ValueError("NoTrain cannot carry training parameters or selected rounds")
        return proposal
    if proposal["action"] != "Train" or evidence["task_id"] != spec["task_id"]:
        raise ValueError("plan action or task is invalid")
    parameters = proposal["parameters"]
    if not isinstance(parameters, dict) or set(parameters) != {"epochs", "learning_rate", "batch_size"}:
        raise ValueError("training parameters have wrong schema")
    resolve_fixed_parameters(profile, parameters["epochs"], parameters["learning_rate"],
                             parameters["batch_size"])
    if evidence["new_rows"] == 0:
        raise ValueError("training requires new labeled evidence")
    rounds = proposal["warning_round_ids"]
    if (not isinstance(rounds, list) or not rounds or len(rounds) > 3 or
            any(not isinstance(item, str) or not item for item in rounds)):
        raise ValueError("training rounds do not match the warning window")
    if (len(rounds) != len(set(rounds)) or
            (evidence.get("round_id") is not None and rounds[-1] != evidence["round_id"])):
        raise ValueError("training rounds do not match the warning window")
    return proposal
