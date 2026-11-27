"""JSONL prediction adapter. Reads inputs, never labels; no model execution hooks."""
import argparse
import json
import sys

try:
    from .model import Model
    from .data import OnlineWindows, flatten, json_value
except ImportError:
    from model import Model
    from data import OnlineWindows, flatten, json_value
import numpy as np


def predict(model, inputs, history_predictor=None, window_stream=None):
    """展开一行特征，并用可选的因果预测状态返回本行结果。"""
    paths, values = flatten(inputs)
    if paths != model.meta["paths"]:
        raise ValueError("prediction feature schema differs from checkpoint")
    current = np.asarray(values, dtype=np.float64)
    output = (history_predictor.predict(current) if history_predictor is not None else
              model.predict(current[None, :], window_stream.push(current)[None, :, :])[0]
              if window_stream is not None else model.predict(current[None, :])[0])
    if model.meta["task"] == "regression":
        return {"outputs": {"value": float(output)}}
    return {"outputs": [{"label": label, "score": float(score)} for label, score in zip(model.meta["classes"], output)]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    args = parser.parse_args()
    model = Model.load(args.checkpoint)
    history_predictor = None  # 仅实验性历史修正模型需要独立参考库。
    if model.meta.get("history_support", {}).get("mode") in ("long-history", "trajectory-similarity"):
        if __package__:
            from .history import HistoryPredictor
        else:
            from history import HistoryPredictor
        history_predictor = HistoryPredictor(model, OnlineWindows)
    window_stream = (OnlineWindows(model.meta["temporal_window_length"], model.scale,
                                   model.meta["continuity_threshold"])
                     if model.meta.get("temporal_window_length") and history_predictor is None else None)
    for line in sys.stdin:
        if not line.strip():
            continue
        request = json_value(line)
        if not isinstance(request, dict) or set(request) - {"task", "inputs"} or "inputs" not in request:
            raise ValueError("prediction request requires only task and inputs")
        if request.get("task", model.meta["task"]) != model.meta["task"]:
            raise ValueError("prediction task mismatch")
        print(json.dumps(predict(model, request["inputs"], history_predictor, window_stream), allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
