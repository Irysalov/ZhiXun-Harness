"""JSONL prediction adapter. Reads inputs, never labels; no model execution hooks."""
import argparse
import json
import sys

try:
    from .model import Model
    from .data import flatten, json_value, model_input_stream, prepare_model_input
except ImportError:
    from model import Model
    from data import flatten, json_value, model_input_stream, prepare_model_input
import numpy as np


def predict(model, inputs, stream=None):
    """把当前行转为模型输入；时间检查点仅接续本进程已见的历史行。"""
    paths, values = flatten(inputs)
    if paths != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from checkpoint")
    current = np.asarray(values, dtype=np.float64)  # 当前行的原始 24 维特征。
    if stream is not None:
        current, window = prepare_model_input(model, stream.push(current))
        window = window[None, :, :]
    else:
        window = None
    output = model.predict(current[None, :], window)[0]
    if model.meta["task"] == "regression":
        return {"outputs": {"value": float(output)}}
    return {"outputs": [{"label": label, "score": float(score)} for label, score in zip(model.meta["classes"], output)]}


def main():
    """逐行读取公开预测输入，维持当前产物的匿名因果窗口。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = Model.load(args.checkpoint)
    stream = (model_input_stream(model)
              if model.meta.get("temporal_window_length") else None)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json_value(line)
        if not isinstance(request, dict) or set(request) - {"task", "inputs"} or "inputs" not in request:
            raise ValueError("prediction request requires only task and inputs")
        if request.get("task", model.meta["task"]) != model.meta["task"]:
            raise ValueError("prediction task mismatch")
        print(json.dumps(predict(model, request["inputs"], stream), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
