"""本地固定 Strategy：规定参数默认值与范围，尚不根据历史经验调整。"""


def resolve_fixed_parameters(profile, epochs, learning_rate, batch_size):
    """解析并校验本地单轮训练参数。

    学习率或 batch size 未在 CLI 指定时，从原始任务 ``profile`` 读取默认值；
    返回包含 epochs、learning_rate、batch_size 的字典，供原包训练器使用。
    这些范围只约束本地基础测试，不代表平台正式评分规则。
    """
    parameters = {"epochs": epochs,
                  "learning_rate": profile["learning_rate"] if learning_rate is None else learning_rate,
                  "batch_size": profile["batch_size"] if batch_size is None else batch_size}
    if (type(parameters["epochs"]) is not int or not 1 <= parameters["epochs"] <= 5 or
            isinstance(parameters["learning_rate"], bool) or
            not isinstance(parameters["learning_rate"], (int, float)) or
            not 0 < parameters["learning_rate"] <= 0.01 or
            type(parameters["batch_size"]) is not int or
            not 16 <= parameters["batch_size"] <= 512):
        raise ValueError("fixed local plan exceeds first-step parameter bounds")
    return parameters
