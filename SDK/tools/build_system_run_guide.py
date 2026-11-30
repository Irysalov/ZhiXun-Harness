"""生成与当前 SDK 提交镜像一致的系统运行说明 PDF。"""

from __future__ import annotations

from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate,
                                Spacer, Table, TableStyle)


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "提交材料" / "04_系统运行说明.pdf"
FONT = "SimHei"
pdfmetrics.registerFont(TTFont(FONT, "C:/Windows/Fonts/simhei.ttf"))

INK = colors.HexColor("#21313A")
TEAL = colors.HexColor("#087E83")
PALE = colors.HexColor("#EAF4F3")
LINE = colors.HexColor("#D7E1E4")
GRAY = colors.HexColor("#596870")

STYLES = {
    "title": ParagraphStyle("title", fontName=FONT, fontSize=21, leading=30,
                            textColor=INK, spaceAfter=8, wordWrap="CJK"),
    "subtitle": ParagraphStyle("subtitle", fontName=FONT, fontSize=8.5, leading=14,
                               textColor=GRAY, spaceAfter=13, wordWrap="CJK"),
    "section": ParagraphStyle("section", fontName=FONT, fontSize=12, leading=19,
                              textColor=TEAL, spaceBefore=11, spaceAfter=5,
                              wordWrap="CJK"),
    "body": ParagraphStyle("body", fontName=FONT, fontSize=8.8, leading=15.2,
                           textColor=INK, spaceAfter=5, wordWrap="CJK"),
    "small": ParagraphStyle("small", fontName=FONT, fontSize=8, leading=13,
                            textColor=INK, wordWrap="CJK"),
    "head": ParagraphStyle("head", fontName=FONT, fontSize=8, leading=13,
                           textColor=colors.white, wordWrap="CJK"),
    "code": ParagraphStyle("code", fontName=FONT, fontSize=7.7, leading=12,
                           textColor=INK, wordWrap="CJK"),
}


def para(value: str, style: str = "body") -> Paragraph:
    """转义文字并使用支持中文换行的版式。"""
    return Paragraph(escape(value), STYLES[style])


def section(title: str) -> list:
    """构建统一层级的章节标题。"""
    return [para(title, "section")]


def table(headers: tuple[str, ...], rows: list[tuple[str, ...]], widths: list[int]) -> Table:
    """生成可跨页重复表头的说明表格。"""
    contents = [[para(value, "head") for value in headers]]
    contents.extend([[para(value, "small") for value in row] for row in rows])
    result = Table(contents, colWidths=widths, repeatRows=1, hAlign="LEFT")
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, PALE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LINEBELOW", (0, -1), (-1, -1), .5, LINE),
    ]))
    return result


def code_line(command: str) -> Table:
    """把可复制的命令放入浅色横条，避免长路径挤压正文。"""
    result = Table([[para(command, "code")]], colWidths=[511])
    result.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), PALE),
        ("BOX", (0, 0), (-1, -1), .4, LINE),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return result


def decorate(canvas, document) -> None:
    """在每页固定位置绘制页眉、页脚和页码。"""
    canvas.saveState()
    width, height = A4
    canvas.setFillColor(TEAL)
    canvas.rect(0, height - 8, width, 8, fill=1, stroke=0)
    canvas.setFont(FONT, 8)
    canvas.setFillColor(GRAY)
    canvas.drawString(42, height - 31, "智训引擎 / 系统运行说明")
    canvas.drawRightString(width - 42, height - 31, "提交材料 04 / SDK 1.0.5")
    canvas.setStrokeColor(LINE)
    canvas.line(42, 36, width - 42, 36)
    canvas.drawString(42, 22, "版本日期 2026-11-30")
    canvas.drawRightString(width - 42, 22, str(document.page))
    canvas.restoreState()


def main() -> None:
    """按环境、执行和复现三个页面写出当前提交版说明。"""
    doc = SimpleDocTemplate(str(OUTPUT), pagesize=A4, leftMargin=42,
                            rightMargin=42, topMargin=48, bottomMargin=48)
    story = []

    story += [para("智训引擎系统运行说明", "title"),
              para("赛事提交材料 04  |  官方基础模型 Qwen/Qwen3.5-4B（未微调）  |  SDK 1.0.5", "subtitle"),
              para("本说明按实际执行顺序介绍镜像、数据和模型的来源、一轮如何决策、怎样在本地复现，以及失败时如何保留父模型。平台负责绑定大模型、下发数据和父检查点、保存候选与状态，并完成隐藏评分。")]
    story += section("1 运行环境与交付物")
    story.append(table(("项目", "当前提交约定"), [
        ("正式评测", "Linux amd64；4 核 CPU、8 GiB 内存、无 GPU；镜像通过官方 SDK 模型网关调用 Qwen。"),
        ("镜像入口", "Python 3.11；/app/harness.py；contest.harness.workspace.v2；官方 contest_harness SDK 1.0.5。"),
        ("主要依赖", "NumPy 1.26.4、SciPy 1.15.3、SwanLab 0.10.6；固定 wheel 在构建时离线安装。"),
        ("工业模型", "A 为原 MLP；B 为十点因果输入的 32 通道单层 CNN，首次转换显式初始化新权重并在训练报告披露；C 保留父 MLP，并允许由合法训练池拟合 UKF 扩展。"),
        ("交付文件", "Docker save 归档 02_Harness系统镜像_SDK105_C综合审阅_20261130.tar；候选使用 checkpoint.npz，可附带 extension.npz。"),
    ], [102, 409]))
    story += section("2 平台目录与权限")
    story.append(table(("路径", "权限", "具体用途"), [
        ("/app", "只读", "官方入口、选手 Harness、A/B/C 工业模型训练与预测脚本；程序不在此写文件。"),
        ("/data/train.jsonl", "只读", "当前轮累计公开训练行，含授权标签；按 ID 找出本轮首次到达行。"),
        ("/data/validation.jsonl", "只读", "可选公开验证投影；默认策略不用它代替新数据 gate。"),
        ("/previous、/state", "只读", "平台父产物和上一轮原生状态；SDK 核对父文件摘要。"),
        ("/model", "只读", "仅预测时挂载平台选中的产物。"),
        ("/workspace、/tmp", "可写", "训练池、候选、状态副本和审计写 /workspace；/tmp 只放临时文件。"),
    ], [112, 42, 357]))
    story.append(Spacer(1, 7))
    story.append(para("数据为 UTF-8 JSONL，每行含 id、inputs、answer。A 读取 128 个气体特征并输出六类分数；B 读取 34 个轴承特征并预测剩余分钟；C 读取 24 个发动机特征并预测剩余循环。隐藏评分数据不挂载进训练容器。父检查点经 rnd.parent.path() 读取，不修改 /previous 或 /state。镜像不包含父检查点、公开数据或 API Key。"))
    story.append(PageBreak())

    story += section("3 官方入口与一轮执行")
    story.append(table(("入口", "平台调用后的行为"), [
        ("describe", "输出协议、模型访问方式及 classification、regression 能力声明。"),
        ("train", "SDK 读取 start 帧，contest_submission.train 委托 runner.run_round 完成一次决策。"),
        ("predict", "SDK 每读一条样本就调用 contest_submission.predict，并立即输出一条分类分数或非负寿命预测。"),
    ], [89, 422]))
    story.append(Spacer(1, 8))
    story.append(para("每轮先校验任务、父检查点和上轮状态，再对累计公开行做差分。首次到达行按任务结构稳定划分训练/监测与 gate：A 兼顾来源及类别，B 按轴承时间块，C 按整台发动机；角色写进跨轮状态，累计重发也不会重新分配。基线旧 train/validation 不进入默认训练池。"))
    story.append(para("Harness 在父模型更新前预测新监测行，计算任务指标、K-S 与数据分析结果，连同近期实验经验组成 Qwen 的输入。Qwen 经 rnd.model() 返回结构化 Train/NoTrain 方案；A/B/C 均可从同一父检查点逐次尝试至多三个候选。"))
    story.append(para("训练池只从获准的累计新行和当前父模型已用过的合法历史行构造，不含 gate。候选在本轮 gate 与父模型比较；通过后继承候选，否则保留父模型。SDK 确认本轮决定和状态后，平台再下发下一轮。"))
    story += section("4 模型能调整什么，程序如何验收")
    story.append(table(("方案字段", "作用"), [
        ("action、pool_mode", "决定是否训练，以及使用全部未训新行或最近三轮的未训新行。"),
        ("new_data_fraction、old_new_ratio", "决定本次新行抽取比例与合法历史行回放数量；null 表示回放完整旧池。"),
        ("epochs、learning_rate、batch_size", "决定训练轮数、学习率和批量；镜像对 B 的单次候选设 500 epoch 上限，C 正常训练并由本轮预算控制。"),
        ("optimizer、regularization", "选择 AdamW/Adam，以及 none、L2 或任务支持的 KL 正则化。"),
        ("normalization_blend", "决定从合法训练池更新归一化统计量的比例；B 当前配置固定为 1。"),
        ("next_train_fraction", "只影响下一批首次到达行的训练/gate 分配，不改变已分配的历史行。"),
    ], [157, 354]))
    story.append(Spacer(1, 6))
    story.append(para("默认 gate：A 以 Macro-F1 为主，并检查 Accuracy 和足量类别的退化；B 以 RMSE 为主，检查设备等权收益与最差组；C 由 Qwen 综合审阅同集整体 RMSE、设备等权收益和最差设备，单台设备退化不自动否决。平台公开验证指标单独留档，不替代新数据 gate。"))
    story += section("5 SDK 1.0.5 文件上传")
    story.append(para("选手代码仍调用 rnd.submit_candidate(directory, checkpoint_paths=..., code_paths=..., predict_argv=...) 和 rnd.save_state(directory)。SDK 将候选和状态文件按 chunked-v1 分块上传、核对 SHA，并在协议帧中填写 artifact 与父状态摘要。单次上传最多 64 个文件、合计 512 MiB；每轮候选累计上限 1 GiB，实际以 rnd.limits 为准。每轮至少有一次真实 rnd.model() 调用，最终由 rnd.finish() 提交模型选择并等待确认。"))
    story.append(PageBreak())

    story += section("6 镜像构建与本地复现")
    story.append(para("在仓库根目录执行。先备齐 Docker 基础镜像及 bundle/wheels，构建过程不从网络下载 Python 依赖。以下命令与当前交付镜像一致。"))
    story.append(code_line("docker build --network none -f SDK/submission/Dockerfile -t zhixun-harness:sdk105-c-gate-review-20261130 ."))
    story.append(Spacer(1, 4))
    story.append(code_line("docker run --rm --network none --read-only --cpus 4 --memory 8g --tmpfs /tmp:rw,mode=1777 --tmpfs /workspace:rw,uid=65534,gid=65534 zhixun-harness:sdk105-c-gate-review-20261130 describe"))
    story.append(Spacer(1, 4))
    story.append(code_line("docker save -o SDK/提交材料/02_Harness系统镜像_SDK105_C综合审阅_20261130.tar zhixun-harness:sdk105-c-gate-review-20261130"))
    story.append(Spacer(1, 7))
    story.append(para("describe 应返回协议 contest.harness.workspace.v2、host_gateway_rpc 和两类任务声明。本地模拟平台位于 SDK/simulator，不进入镜像；--expected-sdk-root 可阻止误用其他项目副本。"))
    story.append(code_line("& '.\\.venv\\Scripts\\python.exe' -B SDK\\simulator\\run.py --task A --rounds 10 --model-action Train --expected-sdk-root SDK"))
    story.append(Spacer(1, 4))
    story.append(code_line("& '.\\.venv\\Scripts\\python.exe' -B SDK\\simulator\\experiments.py --experiment benchmark --task all --model-action Rule --score-split task-grouped --expected-sdk-root SDK"))
    story.append(Spacer(1, 7))
    story.append(para("当前本地十轮实验与正式模型配置均使用 Qwen/Qwen3.5-4B。本地 --model-action PyTRiO 调用需要 PYTRIO_API_KEY；正式平台在提交页绑定该模型并通过 SDK 网关调用，密钥不写入镜像。"))
    story += section("7 记录、异常与回滚")
    story.append(table(("情形", "实际处理"), [
        ("实验记录", "每轮在 /workspace 保存计划原文、训练报告、逐 epoch 历史、gate 指标和决定；按可用网络及 SWANLAB_API_KEY 写在线或离线 SwanLab 回执。"),
        ("模型回复非法", "记录原文和错误，请求一次修复；仍无法使用则保留父模型。"),
        ("训练失败或超时", "记录候选失败原因；预算允许时尝试新方案，否则保留父模型。"),
        ("gate 拒绝", "不继承候选权重、配置或训练 ID，下一轮继续使用原父产物。"),
        ("输入或父产物异常", "记录实际校验错误；无法取得合法父文件时不伪造检查点或标签。"),
        ("状态持久化", "zhixun_state.json 在 /workspace 生成，经 SDK 上传并由下一轮 /state 只读挂载；平台确认前不读取下一轮。"),
    ], [112, 399]))
    story.append(Spacer(1, 8))
    story.append(para("SwanLab 已上传记录入口：https://swanlab.cn/@Irysalvo/zhixun-harness-released/v1/pefdb2/runs。在线写入要求平台同时提供 SWANLAB_API_KEY 和访问网络；否则保留离线回执。完整协议与决策细节见 SDK/contest-harness-sdk-1.0.5/HARNESS_SDK.md、SDK/版本说明.md 和 SDK/关键实验说明.md。"))

    doc.build(story, onFirstPage=decorate, onLaterPages=decorate)
    print(OUTPUT)


if __name__ == "__main__":
    main()
