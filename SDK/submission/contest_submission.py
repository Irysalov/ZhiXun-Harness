"""官方 SDK 默认导入的选手模块；训练与预测都委托给智训引擎。"""

from zhixun_sdk.industrial import predict_one
from zhixun_sdk.workflow import run_round


TASKS = ("classification", "regression")


def train(rnd):
    """SDK 已验证 start 帧后进入这里，执行一轮并等待宿主确认。"""
    return run_round(rnd)


def predict(sample, model_dir):
    """SDK 对每条样本调用一次；返回六类分数或非负 RUL 数值。"""
    return predict_one(sample, model_dir)
