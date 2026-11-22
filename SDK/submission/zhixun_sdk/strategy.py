"""定义训练方案可搜索的范围，并从非 gate 经验组装大模型上下文。"""

from __future__ import annotations

from .experience import model_experience

PLAN_VERSION = "sdk-plan-v1"
STRATEGY_VERSION = "fixed-evidence-v5"
POOL_MODES = ("all-untrained", "warning-window")
HISTORY_MODES = ("full", "sampled-half", "sampled")
PROMPT_FIELD_GUIDE = (
    "输入 JSON 字段说明：\n"
    "task 是 A 气体分类、B 轴承剩余寿命（分钟）或 C 发动机剩余寿命（循环）；round 是当前轮次。"
    "objective 给出主指标、越高/越低越好及单位。\n"
    "evidence.new_rows 与 supervised_rows 都是本轮首次到达、划为监测/可训练角色的行数；"
    "data_roles.mode 指明划分方式，默认 stable-three-way 按新批固定分配用途；"
    "data_roles.train/selection/gate 是截至本轮各用途的行数，selection 用于筛选候选，"
    "gate 用于上线判断；两者都不进入训练池，gate 结果不提供给你。"
    "仅显式 fixed-validation 模式的 selection/gate 来自平台公开 validation。\n"
    "evidence.monitoring_history.available_rounds/available_rows 是当前父模型上线后、本轮前的全部监测历史；"
    "selected_rounds/selected_rows 是本轮实际选用的历史性能池。"
    "其中 mode=recent 表示最多回看 max_batches 个最近批次，mode=all 表示使用全部可用历史。"
    "evidence.reference_rows/reference_metric 是当前父模型在所选历史池上的行数与指标；"
    "current_metric 是同一父模型在本轮新行上的指标，supervised_metric 是它的同值记录。"
    "A 看 macro_f1、accuracy、各类 F1 与标签数；B/C 看原单位的 rmse、mae。\n"
    "evidence.supervised.level 为 safe（未达到退化阈值）、warning（预警）、drift（退化）、"
    "no_reference（没有足够且可比的同父历史）或 insufficient（本批标签不足）。"
    "drop 为正表示本批比历史差、为负表示本批更好；A 的 drop 用两侧样本足够的共同类别 F1，"
    "B/C 用本批 RMSE 减历史 RMSE；severe 表示严重退化，compared_classes 是 A 实际可比的类别。"
    "no_reference 的 drop 不可计算，不能据此断言模型正常或已经退化。"
    "evidence.input_ks 是输入特征变化检测，其 reference_rows 是 K-S 特征参考，"
    "不同于 evidence.reference_rows 的性能参考；is_drift 只表示特征分布报警，不代表预测性能下降。"
    "parent_sha256 只标识当前父检查点；group_metadata_available=false 表示本轮没有可用的分组监测诊断。\n"
    "recent_experience 是最近最多三轮的非 gate 记录；其中 plan 是当时提出的方案，"
    "selection_gain 为正表示该候选在 selection 上改善，不代表已获准上线。"
    "rule_hint 是可参考的固定规则建议，可以结合证据作不同决定。"
    "base_training 是原工业包学习率和批大小。\n"
    "输出方案的 pool_mode 选择未进入已采纳训练历史的新行：all-untrained 使用全部可用行；"
    "warning-window 使用本轮及同一父模型最近两轮报警对应的未训行。"
    "输出方案的 history_mode 与 monitoring_history.mode 不同，它控制已采纳模型用过的旧行回放："
    "full 用全部；sampled 按稳定 ID 顺序以新行两倍为抽样目标；sampled-half 还至少保留一半旧行；"
    "旧行不足目标量时全部取用。Train 的 epochs 为 1 到 3，learning_rate 为原值的 1/4 到 2 倍，"
    "batch_size 为 16 到原值的 2 倍。"
    "这里的旧行只来自本次运行已下发、已进入采纳候选训练池的数据，不含基线旧 train。"
)
SYSTEM_INSTRUCTIONS = (
    "你是工业模型训练师。请依据证据和历史决定是否续训，只返回一个 JSON 对象，"
    "字段为 action(Train/NoTrain)、reason、epochs、learning_rate、batch_size、"
    "pool_mode、history_mode。NoTrain 可省略参数。不得引用未下发数据，"
    "不得要求从头训练。单独的 K-S 报警不能证明需要训练。"
    "有可比历史时，结合本批与同一父模型历史性能判断。"
    "无可比历史时，不得声称性能下降；应依据本批有标签的实际表现、样本量、"
    "已有非门控实验经验和训练成本，决定是否尝试一次续训，不能把缺少历史直接等同于无需训练。"
    "候选仍须通过 selection 和 gate。最终由程序校验和门控。"
    "\n\n" + PROMPT_FIELD_GUIDE
)


def rule_hint(round_evidence: dict, experience_events: list[dict]) -> str:
    """根据本轮监督信号和同父模型上轮报警，生成一条可检查的规则建议。"""
    supervised_signal = round_evidence["supervised"]
    if supervised_signal["level"] == "insufficient":
        return "NoTrain：新标签覆盖不足"
    if supervised_signal["level"] == "no_reference":
        return "待判断：缺少同父模型可比历史；结合本批有标签表现与实验经验决定是否尝试续训"
    previous_event = experience_events[-1] if experience_events else {}
    persistent_alarm = (previous_event.get("supervised_level") in ("warning", "drift") and
                        previous_event.get("parent_sha256") == round_evidence.get("parent_sha256"))
    if supervised_signal.get("severe") or supervised_signal["level"] == "drift" and persistent_alarm:
        return "Train：严重或连续的监督退化"
    return "NoTrain：目前缺少稳定的退化证据"


def build_context(rnd, round_evidence: dict, experience_events: list[dict],
                  task_config: dict) -> dict:
    """组装交给 Improver 的结构化上下文。

    输入本轮监测证据、近轮非 gate 事件和 A/B/C 训练默认值；
    返回可编码为 JSON 的字典，只包含最近三条经验与允许的选样范围。
    """
    return {"task": rnd.dataset_key, "round": rnd.round_index,
            "evidence": round_evidence, "recent_experience": model_experience(experience_events),
            "rule_hint": rule_hint(round_evidence, experience_events),
            "objective": {"metric": "macro_f1" if rnd.dataset_key == "A" else "rmse",
                          "direction": "higher" if rnd.dataset_key == "A" else "lower",
                          "unit": task_config.get("target_unit")},
            "base_training": {key: task_config[key] for key in ("learning_rate", "batch_size")},
            "allowed_pool_modes": POOL_MODES, "allowed_history_modes": HISTORY_MODES}
