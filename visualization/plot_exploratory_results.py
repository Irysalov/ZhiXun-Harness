"""从公开 A 的本地实验记录生成答辩用探索性结果图。

运行：python visualization/plot_exploratory_results.py
可选参数：--runs-root、--gas-data、--output-dir、--font。
Matplotlib 仅用于本地绘图，不属于 Harness 运行镜像依赖。
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.patches import Patch
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TASKS = {"A": ("气体识别", "Macro-F1 ↑", "macro_f1"),
         "B": ("轴承寿命", "RMSE / 分钟 ↓", "rmse"),
         "C": ("发动机寿命", "RMSE / 循环 ↓", "rmse")}
GASES = (("Ethanol", "乙醇"), ("Ethylene", "乙烯"), ("Ammonia", "氨"),
         ("Acetaldehyde", "乙醛"), ("Acetone", "丙酮"), ("Toluene", "甲苯"))
MODES = (("performance-only", "仅性能"), ("combined", "性能 + K-S"),
         ("ks-only", "仅 K-S"), ("always-train", "每批训练"))
REPLAY = (("full", "完整旧池"), ("sampled-half", "至少半数"),
          ("sampled", "轻量抽样"))
INK = "#20303A"
MUTED = "#61717A"
GRID = "#DCE4E7"
TEAL = "#087F72"
ORANGE = "#D46734"
BLUE = "#316A90"


def configure_font(font_path: Path) -> None:
    """显式注册中文黑体；缺失时立即报错，避免默默生成乱码图片。"""
    if not font_path.is_file():
        raise FileNotFoundError(f"找不到中文黑体字体：{font_path}；请使用 --font 指定字体文件")
    fontManager.addfont(str(font_path))
    family = FontProperties(fname=str(font_path)).get_name()
    plt.rcParams.update({"font.family": family, "font.sans-serif": [family],
                         "axes.unicode_minus": False, "font.size": 11,
                         "axes.titlesize": 15, "axes.labelcolor": INK,
                         "text.color": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.edgecolor": GRID,
                         "figure.facecolor": "white", "axes.facecolor": "white",
                         "savefig.facecolor": "white"})


def read_json(path: Path) -> dict:
    """读取单个实验回执并确认最外层为对象。"""
    if not path.is_file():
        raise FileNotFoundError(f"缺少实验记录：{path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"实验记录不是 JSON 对象：{path}")
    return value


def read_decisions(runs_root: Path, group: str, task: str) -> list[dict]:
    """按 1–10 轮读取独立运行组，防止把缺轮或重复轮画成完整实验。"""
    directory = runs_root / group / f"work-{task}" / task
    if not directory.is_dir():
        raise FileNotFoundError(f"找不到运行组：{directory}")
    paths = sorted(directory.glob("round-*/decision.json"),
                   key=lambda path: int(path.parent.name.split("-")[1]))
    rounds = [int(path.parent.name.split("-")[1]) for path in paths]
    if rounds != list(range(1, 11)):
        raise ValueError(f"运行组必须恰好有十轮且不重复：{directory}，实际为 {rounds}")
    decisions = [read_json(path) for path in paths]
    for number, decision in enumerate(decisions, 1):
        if decision.get("task_id") != task or decision.get("round_id") != f"round-{number:02d}":
            raise ValueError(f"任务或轮次不匹配：{paths[number - 1]}")
        if decision.get("kind") == "FallbackKeep":
            raise ValueError(f"运行组存在训练失败回退，请单独核查：{paths[number - 1]}")
    return decisions


def active_scores(decisions: list[dict], metric: str) -> tuple[list[float], list[int]]:
    """由门控决定恢复每轮活跃模型在同一开发 gate 上的指标。"""
    first = next((item for item in decisions if item.get("kind") == "GateDecision"), None)
    if first is None:
        raise ValueError("没有候选门控记录，无法恢复初始 gate 指标")
    active = float(first["parent"][metric])
    values = [active]
    accepted_rounds = []
    for number, item in enumerate(decisions, 1):
        if item.get("kind") == "GateDecision":
            if not np.isclose(float(item["parent"][metric]), active, atol=1e-8):
                raise ValueError(f"第 {number} 轮父模型指标与上轮活跃模型不一致")
            if item["accepted"]:
                active = float(item["candidate"][metric])
                accepted_rounds.append(number)
        values.append(active)
    return values, accepted_rounds


def style_axis(ax: plt.Axes, *, grid_axis: str = "y") -> None:
    """统一图表边框和浅色辅助网格，突出数据本身。"""
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.tick_params(length=0, pad=7)


def save(fig: plt.Figure, output_dir: Path, name: str) -> Path:
    """将图片以适合 PPT 的分辨率保存到指定 figures 目录。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / name
    fig.savefig(path, dpi=240, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    return path


def plot_gas_distribution(gas_data: Path, output_dir: Path) -> Path:
    """按 UCI 原 batch 统计六类气体比例，显示类别组成变化。"""
    if not gas_data.is_file():
        raise FileNotFoundError(f"缺少已核验的 A 任务公开数据：{gas_data}")
    counts: dict[int, Counter[str]] = defaultdict(Counter)
    with gas_data.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            counts[int(row["meta"]["source_batch"])][row["answer"]] += 1
    if sorted(counts) != list(range(1, 11)) or sum(map(sum, (c.values() for c in counts.values()))) != 13910:
        raise ValueError("A 任务来源批次或总样本数与已核验公开数据不符")
    shares = np.array([[counts[batch][label] / sum(counts[batch].values())
                        for label, _ in GASES] for batch in range(1, 11)])
    cmap = LinearSegmentedColormap.from_list("gas", ["#F4F7F7", "#B5D9D1", TEAL])
    fig, ax = plt.subplots(figsize=(11.8, 7.1), layout="constrained")
    fig.suptitle("A 任务：气体类别随来源批次明显变化", x=0.04, ha="left",
                 fontsize=22, fontweight="bold")
    ax.set_title("每格为该气体占本批样本的比例；批次 3–5 没有甲苯",
                 loc="left", fontsize=11, color=MUTED, pad=18)
    image = ax.imshow(shares, cmap=cmap, norm=Normalize(0, 0.5), aspect="auto")
    ax.set_xticks(range(6), [name for _, name in GASES])
    ax.set_yticks(range(10), [f"Batch {batch:02d}   n={sum(counts[batch].values()):,}"
                                   for batch in range(1, 11)])
    ax.tick_params(length=0, pad=9)
    for row in range(10):
        for col in range(6):
            value = shares[row, col]
            ax.text(col, row, "—" if value == 0 else f"{value:.0%}",
                    ha="center", va="center", fontsize=10.5,
                    color="white" if value >= 0.30 else INK,
                    fontweight="bold" if value >= 0.35 else "normal")
    colorbar = fig.colorbar(image, ax=ax, fraction=0.024, pad=0.024)
    colorbar.set_label("批内占比", rotation=270, labelpad=20)
    colorbar.set_ticks([0, .1, .2, .3, .4, .5], labels=["0", "10%", "20%", "30%", "40%", "50%"])
    colorbar.outline.set_visible(False)
    fig.text(0.04, -0.08, "来源：公开 A 包 UCI 气体数据；Batch 为原始来源批次，并非 Harness 运行轮次。",
             fontsize=9.5, color=MUTED)
    return save(fig, output_dir, "01_gas_class_distribution.png")


def plot_champion_trajectory(runs_root: Path, output_dir: Path) -> Path:
    """从十轮门控回执恢复活跃模型轨迹，标记真正晋升的轮次。"""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.5), layout="constrained")
    fig.suptitle("十轮自动迭代：只有通过门控才更换模型", x=0.025, ha="left",
                 fontsize=22, fontweight="bold")
    for ax, (task, (title, metric_title, metric)) in zip(axes, TASKS.items()):
        decisions = read_decisions(runs_root, "decision-refinement-v1/all-untrained", task)
        values, accepted = active_scores(decisions, metric)
        x = np.arange(11)
        ax.axhline(values[0], color=MUTED, linewidth=1.2, linestyle=(0, (4, 4)),
                   label="初始模型")
        ax.step(x, values, where="post", color=TEAL, linewidth=3.2, label="活跃模型")
        if accepted:
            ax.scatter(accepted, [values[number] for number in accepted],
                       s=100, color=ORANGE, edgecolor="white", linewidth=1.8,
                       zorder=5, label="采纳候选")
        ax.set_title(f"{task}  {title}", loc="left", pad=16, fontweight="bold")
        ax.set_ylabel(metric_title)
        ax.set_xlabel("运行轮次")
        ax.set_xlim(0, 10.35)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        span = max(values) - min(values)
        padding = max(span * 0.22, .012 if task == "A" else 1.5 if task == "B" else .06)
        ax.set_ylim(min(values) - padding, max(values) + padding)
        precision = 3 if task == "A" else 2
        ax.text(10.18, values[-1], f"{values[-1]:.{precision}f}", color=TEAL,
                fontsize=12, fontweight="bold", va="center")
        style_axis(ax)
    fig.legend(handles=[plt.Line2D([0], [0], color=TEAL, linewidth=3, label="活跃模型"),
                        plt.Line2D([0], [0], color=ORANGE, marker="o", linestyle="None",
                                   label="采纳候选"),
                        plt.Line2D([0], [0], color=MUTED, linestyle="--", label="初始模型")],
               loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(.5, -.09))
    fig.text(0.025, -0.06, "规则：refined + 全部未训新样本 + 完整旧池；纵轴均为原 validation 划分的开发 gate。",
             fontsize=9.5, color=MUTED)
    return save(fig, output_dir, "02_champion_trajectory.png")


def plot_detection_ablation(runs_root: Path, output_dir: Path) -> Path:
    """展示四种训练触发方式的候选数与最终采纳数。"""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 5.6), layout="constrained")
    fig.suptitle("检测信号消融：多尝试训练，不等于多次有效更新", x=0.025,
                 ha="left", fontsize=22, fontweight="bold")
    for ax, (task, (title, _, _)) in zip(axes, TASKS.items()):
        attempts = []
        adopted = []
        for mode, _ in MODES:
            decisions = read_decisions(runs_root, f"ablation-v2/{mode}", task)
            trials = [item for item in decisions if item.get("kind") == "GateDecision"]
            attempts.append(len(trials))
            adopted.append(sum(bool(item["accepted"]) for item in trials))
        y = np.arange(len(MODES))
        ax.barh(y, attempts, color="#D9E3E6", height=.58, zorder=2)
        ax.barh(y, adopted, color=TEAL, height=.58, zorder=3)
        ax.set_yticks(y, [label for _, label in MODES])
        ax.invert_yaxis()
        ax.set_xlim(0, 12)
        ax.set_xticks([0, 2, 4, 6, 8, 10])
        ax.set_xlabel("十轮中产生的候选数")
        ax.set_title(f"{task}  {title}", loc="left", pad=16, fontweight="bold")
        for index, (trial_count, accepted_count) in enumerate(zip(attempts, adopted)):
            ax.text(trial_count + .2, index, f"{trial_count} / {accepted_count}",
                    va="center", fontsize=10, color=INK)
        style_axis(ax, grid_axis="x")
    fig.legend(handles=[Patch(facecolor="#D9E3E6", label="训练候选"),
                        Patch(facecolor=TEAL, label="其中采纳")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(.5, -.09))
    fig.text(0.025, -0.06, "标注为“候选数 / 采纳数”。原 K-S 在 A/B/C 共 30 个新批次中全部报警；四组训练参数相同。",
             fontsize=9.5, color=MUTED)
    return save(fig, output_dir, "03_detection_ablation.png")


def plot_history_replay(runs_root: Path, output_dir: Path) -> Path:
    """比较三种旧样本回放规模的十轮最终开发 gate 指标。"""
    fig, axes = plt.subplots(1, 3, figsize=(15.4, 4.2), layout="constrained")
    fig.suptitle("旧样本回放：本地三任务均以完整旧池最好", x=0.025,
                 ha="left", fontsize=22, fontweight="bold")
    for ax, (task, (title, metric_title, metric)) in zip(axes, TASKS.items()):
        values = []
        for mode, _ in REPLAY:
            decisions = read_decisions(runs_root, f"history-replay-v1/{mode}", task)
            scores, _ = active_scores(decisions, metric)
            values.append(scores[-1])
        y = np.arange(3)
        left, right = min(values), max(values)
        padding = max((right - left) * .25, .002 if task == "A" else 4 if task == "B" else .07)
        ax.hlines(y, left - padding * .25, values, color=GRID, linewidth=3, zorder=2)
        ax.scatter(values, y, s=115, color=[TEAL, BLUE, MUTED], zorder=3)
        ax.set_yticks(y, [name for _, name in REPLAY])
        ax.invert_yaxis()
        ax.set_xlim(left - padding, right + padding * 1.6)
        ax.set_xlabel(metric_title)
        ax.set_title(f"{task}  {title}", loc="left", pad=16, fontweight="bold")
        for index, value in enumerate(values):
            ax.annotate(f"{value:.3f}" if task == "A" else f"{value:.2f}",
                        (value, index), xytext=(10, 0), textcoords="offset points",
                        va="center", fontsize=10.5,
                        fontweight="bold" if index == 0 else "normal",
                        color=TEAL if index == 0 else INK)
        style_axis(ax, grid_axis="x")
    fig.text(0.025, -0.035, "同一 refined 触发规则、全部未训新样本、相同训练参数。各小图采用局部刻度；指标来自开发 gate。",
             fontsize=9.5, color=MUTED)
    return save(fig, output_dir, "04_history_replay.png")


def main() -> None:
    """检查本地输入、注册黑体并生成四张可重绘的 PNG。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=ROOT / "runs")
    parser.add_argument("--gas-data", type=Path,
                        default=ROOT.parent / "_datasets/processed/public-A-v1/A/all.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "visualization/figures")
    parser.add_argument("--font", type=Path, default=Path("C:/Windows/Fonts/simhei.ttf"))
    args = parser.parse_args()
    configure_font(args.font)
    outputs = [plot_gas_distribution(args.gas_data, args.output_dir),
               plot_champion_trajectory(args.runs_root, args.output_dir),
               plot_detection_ablation(args.runs_root, args.output_dir),
               plot_history_replay(args.runs_root, args.output_dir)]
    for path in outputs:
        print(path.resolve())


if __name__ == "__main__":
    main()
