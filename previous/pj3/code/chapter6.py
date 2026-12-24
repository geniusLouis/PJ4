"""Rebuild only Chapter 6 of the group report from saved comparison results."""
import argparse
import csv
import json
import os
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_BASE = ROOT / "results" / "reproduction"
REPORT = ROOT / "report" / "Project3-2-2.docx"
DATASETS = ("food101", "imagenette")
METHODS = ("hsv", "sift", "scratch", "transfer")
METHOD_NAMES = {"hsv": "HSV", "sift": "SIFT BoVW", "scratch": "ResNet-18 端到端",
                "transfer": "ResNet-18 迁移"}
DISPLAY = {"food101": "Food-101", "imagenette": "Imagenette"}
METHOD_LABEL = {
    "hsv": "HSV（1,024 维）",
    "sift": "SIFT 词袋（256 维）",
    "scratch": "ResNet-18 端到端",
    "transfer": "ResNet-18 迁移",
}


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def pct(value):
    return f"{value:.2%}"


def f1(value):
    return f"{value:.4f}"


def integer(value):
    return f"{int(value):,}"


def signed(value, digits, scale=1.0):
    value *= scale
    if abs(value) < 0.5 * 10 ** (-digits):
        return f"{0:.{digits}f}"
    return f"{value:+.{digits}f}"


class Chapter:
    def __init__(self, doc):
        self.doc = doc
        self.body = doc.element.body

    def para(self, text="", kind="body"):
        style = "Heading 2" if kind == "h" else (
            "报告正文" if kind == "body" and "报告正文" in self.doc.styles else "Normal")
        paragraph = self.doc.add_paragraph(style=style)
        fmt = paragraph.paragraph_format
        if kind == "body" and style == "Normal":
            fmt.line_spacing = 1.5
            fmt.space_before = fmt.space_after = Pt(0)
            fmt.first_line_indent = Pt(22)
            paragraph._p.get_or_add_pPr().ind.set(qn("w:firstLineChars"), "200")
        if kind == "h":
            fmt.space_after = Pt(4)
            fmt.line_spacing = Pt(19)
            fmt.keep_with_next = True
        if kind in ("cap", "img", "legend"):
            fmt.keep_with_next = kind != "legend"
            fmt.keep_together = True
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if kind == "code":
            fmt.space_before = fmt.space_after = Pt(3)
            fmt.line_spacing = 1.05
            fmt.keep_together = True
        run = paragraph.add_run(text)
        if kind == "code":
            run.font.name = "Consolas"
            run.font.size = Pt(9)
        elif kind in ("cap", "legend", "eq"):
            run.font.size = Pt(10)
            run.bold = kind == "cap"
        if kind == "body":
            run.font.name = "Times New Roman"
            run._r.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
        return paragraph

    def heading(self, text):
        return self.para(text, "h")

    def caption(self, text):
        return self.para(text, "cap")

    def image(self, path, width_cm=14.5):
        paragraph = self.para(kind="img")
        paragraph.paragraph_format.line_spacing = 1.0
        paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
        return paragraph

    def table(self, title, header, rows, widths):
        self.caption(title)
        table = self.doc.add_table(rows=1 + len(rows), cols=len(widths))
        table.style = "Table Grid"
        table.autofit = False
        for column, width in zip(table.columns, widths):
            column.width = Cm(width)
        for row_index, values in enumerate([header] + rows):
            tr_pr = table.rows[row_index]._tr.get_or_add_trPr()
            tr_pr.append(OxmlElement("w:cantSplit"))
            if row_index == 0:
                tr_pr.append(OxmlElement("w:tblHeader"))
            for column_index, (value, width) in enumerate(zip(values, widths)):
                cell = table.cell(row_index, column_index)
                cell.width = Cm(width)
                paragraph = cell.paragraphs[0]
                paragraph.paragraph_format.space_before = Pt(1)
                paragraph.paragraph_format.space_after = Pt(1)
                paragraph.paragraph_format.line_spacing = Pt(13)
                if column_index:
                    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                run = paragraph.add_run(str(value))
                run.bold = row_index == 0
                run.font.name = "Times New Roman"
                run._r.rPr.rFonts.set(qn("w:eastAsia"), "宋体")
                run.font.size = Pt(9.0)
                if row_index == 0:
                    shading = OxmlElement("w:shd")
                    shading.set(qn("w:fill"), "E7EEF4")
                    cell._tc.get_or_add_tcPr().append(shading)
        return table


def load_comparison(base):
    output = base / "comparison"
    paths = {name: output / name for name in
             ("summary.csv", "per_class.csv", "pairwise.csv", "confusions.csv",
              "examples.csv", "summary.json", "overall_metrics.png")}
    for name, path in paths.items():
        check(path.is_file(), f"Missing comparison output: {path}")
    summary_rows = read(paths["summary.csv"])
    per_class = read(paths["per_class.csv"])
    pairwise = read(paths["pairwise.csv"])
    confusions = read(paths["confusions.csv"])
    examples = read(paths["examples.csv"])
    summary = load_json(paths["summary.json"])
    for dataset in DATASETS:
        check(summary[dataset]["published_verified"], f"{dataset}: publication check failed")
        check({row["method"] for row in summary_rows if row["dataset"] == dataset}
              == set(METHODS), f"{dataset}: comparison methods are incomplete")
    return summary_rows, per_class, pairwise, confusions, examples, summary, paths


def deep_training(base, dataset, method):
    folder = "end_to_end" if method == "scratch" else "transfer"
    info = load_json(base / folder / dataset / "summary.json")
    history = read(base / folder / dataset / "history.csv")
    return {
        "total_seconds": sum(float(row["seconds"]) for row in history),
        "train": info["samples"]["train"],
        "validation": info["samples"]["val"],
        "epochs": info["epochs"],
        "params": info["parameters"],
        "device": info["device"],
        "precision": info["precision"],
        "pretrained": info["pretrained"],
        "freeze_backbone": info["freeze_backbone"],
    }


def clear_chapter_six(doc):
    headings = [paragraph for paragraph in doc.paragraphs if paragraph.style.name == "Heading 1"]
    check(headings and headings[-1].text.startswith("第 6 章"),
          "Chapter 6 must be the last Heading 1 before it can be rebuilt")
    check(len([paragraph for paragraph in headings if paragraph.text.startswith("第 6 章")]) == 1,
          "Expected exactly one Chapter 6 heading")
    chapter_heading = headings[-1]
    body = doc.element.body
    for child in list(chapter_heading._p.itersiblings()):
        if child.tag == qn("w:sectPr"):
            continue
        body.remove(child)
    return chapter_heading


def build(args):
    base = args.base.resolve()
    doc = Document(args.source)
    clear_chapter_six(doc)
    chapter = Chapter(doc)

    summary_rows, per_class, pairwise, confusions, examples, summary, paths = load_comparison(base)
    metric = {(row["dataset"], row["method"]): row for row in summary_rows}
    by_class = {(row["dataset"], row["method"], row["label"]):
                float(row["f1"]) for row in per_class}
    recall = {(row["dataset"], row["method"], row["label"]):
              float(row["recall"]) for row in per_class}
    support = {(row["dataset"], row["method"], row["label"]):
               int(row["support"]) for row in per_class}
    confusion = {(row["dataset"], row["method"], row["truth"], row["predicted"]):
                 int(row["count"]) for row in confusions}
    pair = {(row["dataset"], row["method_a"], row["method_b"]): row for row in pairwise}

    def scores(dataset, method):
        row = metric[dataset, method]
        return {
            "n": int(row["n"]),
            "correct": int(row["correct"]),
            "accuracy": float(row["accuracy"]),
            "macro_f1": float(row["macro_f1"]),
            "delta_accuracy": float(row["delta_accuracy"]),
            "delta_macro_f1": float(row["delta_macro_f1"]),
        }

    for dataset in DATASETS:
        order = sorted(METHODS, key=lambda method: -scores(dataset, method)["accuracy"])
        check(order == ["transfer", "scratch", "sift", "hsv"],
              f"{dataset}: expected transfer > scratch > sift > hsv")
        labels = summary[dataset]["labels"]
        check(all(by_class[dataset, "transfer", label]
                  >= max(by_class[dataset, method, label] for method in METHODS)
                  for label in labels), "Transfer is not best for every class")

    for dataset in DATASETS:
        check(summary[dataset]["n"] == scores(dataset, "sift")["n"], "Sample counts differ")
    food = {method: scores("food101", method) for method in METHODS}
    image = {method: scores("imagenette", method) for method in METHODS}
    food_cases = summary["food101"]["cases"]
    image_cases = summary["imagenette"]["cases"]
    food_pair = pair["food101", "sift", "transfer"]
    image_pair = pair["imagenette", "sift", "transfer"]
    check(int(food_pair["only_b"]) - int(food_pair["only_a"])
          == food["transfer"]["correct"] - food["sift"]["correct"], "Food pairing does not reconcile")
    check(int(image_pair["only_b"]) - int(image_pair["only_a"])
          == image["transfer"]["correct"] - image["sift"]["correct"],
          "Imagenette pairing does not reconcile")

    def errors(dataset):
        return {method: scores(dataset, method)["n"] - scores(dataset, method)["correct"]
                for method in METHODS}

    def relative_reduction(dataset, source, target):
        return (errors(dataset)[source] - errors(dataset)[target]) / errors(dataset)[source]

    train_food = {method: deep_training(base, "food101", method)
                  for method in ("scratch", "transfer")}
    train_image = {method: deep_training(base, "imagenette", method)
                   for method in ("scratch", "transfer")}
    pj2_hsv = next(row for row in read(ROOT / "results" / "pj2" / "global_summary.csv")
                   if row["dataset"] == "food101")
    pj2_sift = next(row for row in read(ROOT / "results" / "pj2" / "local_summary.csv")
                    if row["dataset"] == "food101")
    pj2_hsv_image = next(row for row in read(ROOT / "results" / "pj2" / "global_summary.csv")
                         if row["dataset"] == "imagenette")
    pj2_sift_image = next(row for row in read(ROOT / "results" / "pj2" / "local_summary.csv")
                          if row["dataset"] == "imagenette")

    def top(dataset, method):
        for row in confusions:
            if row["dataset"] == dataset and row["method"] == method:
                return row["truth"], row["predicted"], int(row["count"])
        return None

    def confused(dataset, method, truth, predicted):
        return confusion.get((dataset, method, truth, predicted), 0)

    def sift_best_traditional(dataset):
        return sum(
            by_class[dataset, "sift", label] > by_class[dataset, "hsv", label]
            for label in summary[dataset]["labels"]
        )

    def class_range(dataset, method):
        values = [by_class[dataset, method, label] for label in summary[dataset]["labels"]]
        return min(values), max(values)

    def top_text(dataset, method):
        truth, predicted, count = top(dataset, method)
        return f"{truth} 被判为 {predicted}，共 {count} 张"

    author = chapter.para("负责人  郑周锐    实验日期  2026 年 12 月 21 日")
    author.paragraph_format.space_after = Pt(6)

    chapter.heading("6.1  比较对象与实验设置")
    chapter.para(
        "本章在相同测试清单上比较四条路线：PJ2 的 HSV 全局颜色直方图、SIFT 视觉词袋，"
        "以及第 3、4 章的端到端和冻结骨干 ResNet-18。Food-101 有 1,500 张测试图，"
        "Imagenette 有 3,925 张。四种预测按 sample_id 一对一连接，逐行核对编号、"
        "真实类别、预测类别和顺序；本章不重新训练模型。"
    )
    chapter.para(
        "传统路线不使用深度表示。HSV 将三分量联合直方图分为 16×8×8 个箱，得到 1,024 维特征，"
        "再使用 LinearSVC（C=10）。SIFT 每图至多保留 128 个 128 维局部描述子；"
        "从至多 100,000 个训练描述子拟合 K=256 的视觉词典，再把每图的 256 维词频编码"
        "（Food-101 用 L1，Imagenette 用 L2）送入 LinearSVC（C 分别为 1 和 0.1）。"
        "两套数据的 PJ2 训练池分别为 4,500 和 9,469 张，配置在训练池内用三折验证选择。"
    )
    chapter.para(
        "深度路线统一使用 224×224 输入，训练时随机面积裁剪与水平翻转，测试时短边缩至 256 后中心裁剪。"
        "两条路线都让 ResNet-18 骨干输出经全局平均池化得到 512 维特征，再由线性分类头给出类别分数；"
        "区别在初始化、是否更新骨干和是否进行端到端训练。"
        f"端到端模型随机初始化，Food-101 和 Imagenette 分别有 {train_food['scratch']['params']['total']:,} "
        f"和 {train_image['scratch']['params']['total']:,} 个参数，全部参与训练。迁移模型加载 ImageNet-1K 的 "
        "ResNet18_Weights.IMAGENET1K_V1，冻结 11,176,512 个骨干参数，只训练 3,078 个或 5,130 个线性头参数。"
        "两方案均训练 10 轮、批量 64、使用 AdamW，并分别按 672 张和 1,420 张验证图的 Macro-F1 选模。"
    )
    chapter.para(
        "这些设置意味着，四条路线并不是同预算比较：传统方法使用手工特征和完整训练池，深度方法使用更大的模型和 "
        "10 轮迭代，迁移路线还使用了额外的 ImageNet-1K 预训练。下面报告的是各方案在本实验条件下的表现，"
        "不能把全部差值只归因于预训练、模型深度或某一项训练设置。"
    )

    chapter.heading("6.2  配对方法与函数原理")
    chapter.para(
        "compare_results.py 读取 <base>/evaluation/*_paired.csv 和已发布汇总。csv.DictReader 把每行变成以表头"
        "为键的字典；脚本先检查 sample_id、y_true 与官方 test 清单逐行一致，预测类别都在标签表内且没有重复，"
        "再计算总体指标、逐类指标和逐图配对表。"
    )
    chapter.para(
        "对每种方法，Counter((row[\"y_true\"], row[method])) 把真实—预测二元组累计成混淆矩阵。"
        "类别 k 的 TP 为 M[k,k]，support 为第 k 行之和，predicted 为第 k 列之和。"
        "Precision=TP/predicted，Recall=TP/support，F1=2TP/(support+predicted)，"
        "Macro-F1 是各类 F1 的等权平均。核心计算如下，省略了方法循环。"
    )
    chapter.para(
        "matrix = Counter((row[\"y_true\"], row[method]) for row in rows)\n"
        "for label in labels:\n"
        "    support = sum(matrix[label, other] for other in labels)\n"
        "    predicted = sum(matrix[other, label] for other in labels)\n"
        "    tp = matrix[label, label]\n"
        "    f1 = 2 * tp / (support + predicted) if support + predicted else 0.0",
        "code"
    )
    chapter.para(
        "Counter 是带默认零值的计数映射，matrix[truth, predicted] 返回该二元组的出现次数。"
        "行和是该真实类别被找回了多少，列和是模型一共报了多少次该类；两者不等时，"
        "精确率与召回率分别反映误报和漏判。分母为零时按 0 处理。脚本不调用现成指标库，"
        "而是从原始计数独立算出指标，再与 PJ2 第 3、5 章及本报告第 5 章已发布的汇总核对，"
        "一致后才写出比较表。"
    )
    chapter.para(
        "逐图比较把每种方法对每张图的正确性记为布尔值，并划分为“两者都对、仅 A 对、仅 B 对、都错”四类。"
        "程序还检查“仅 B 对”减去“仅 A 对”等于两方法正确数之差，以约束配对表和总体表的一致性。"
        "这个恒等式不依赖具体模型，只来自同一测试清单上的逐图计数。"
    )

    chapter.heading("6.3  总体结果")
    chapter.para(
        "表 6-1 汇总四条路线在两套测试集上的结果，并列出相对 SIFT（两种传统方法中较好者）的变化。"
        "图 6-1 用同一份 summary.csv 绘制 Accuracy 和 Macro-F1，未另设统计口径。"
    )
    rows = []
    for dataset in DATASETS:
        for method in METHODS:
            score = scores(dataset, method)
            rows.append([
                DISPLAY[dataset],
                METHOD_LABEL[method],
                f'{score["correct"]:,} / {score["n"]:,}',
                pct(score["accuracy"]),
                f1(score["macro_f1"]),
                signed(score["delta_accuracy"], 2, 100),
                signed(score["delta_macro_f1"], 4),
            ])
    chapter.table("表 6-1  四条路线的测试结果（Δ 相对 SIFT）",
                  ["数据集", "方法", "正确/总数", "Accuracy", "Macro-F1",
                   "Δ准确率（pp）", "ΔMacro-F1"],
                  rows, [2.1, 3.0, 2.1, 1.7, 1.9, 1.9, 2.1])
    chapter.image(paths["overall_metrics.png"])
    chapter.para("图 6-1  四条路线在两套测试集上的 Accuracy 和 Macro-F1。", "legend")
    chapter.para(
        f"Food-101 上，SIFT 判对 {food['sift']['correct']:,} 张，端到端和迁移分别提高到 "
        f"{food['scratch']['correct']:,} 张和 {food['transfer']['correct']:,} 张。迁移相对 SIFT 的 "
        f"Accuracy 提高 {food['transfer']['delta_accuracy']*100:.2f} 个百分点，Macro-F1 提高 "
        f"{food['transfer']['delta_macro_f1']:.4f}；端到端的对应变化为 "
        f"{food['scratch']['delta_accuracy']*100:.2f} 个百分点和 {food['scratch']['delta_macro_f1']:.4f}。"
        f"SIFT 的 {integer(errors('food101')['sift'])} 个错误降至迁移的 {errors('food101')['transfer']} 个，"
        f"错误数减少 {relative_reduction('food101', 'sift', 'transfer'):.1%}。"
    )
    chapter.para(
        f"Imagenette 上的差距更大：SIFT 的 Accuracy 为 {pct(image['sift']['accuracy'])}，端到端为 "
        f"{pct(image['scratch']['accuracy'])}，迁移为 {pct(image['transfer']['accuracy'])}。"
        f"相对 SIFT，迁移的 Accuracy 和 Macro-F1 分别提高 {image['transfer']['delta_accuracy']*100:.2f} "
        f"个百分点和 {image['transfer']['delta_macro_f1']:.4f}，端到端分别提高 "
        f"{image['scratch']['delta_accuracy']*100:.2f} 个百分点和 "
        f"{image['scratch']['delta_macro_f1']:.4f}。迁移把 Imagenette 的 {integer(errors('imagenette')['sift'])} "
        f"个错误降到 {errors('imagenette')['transfer']} 个，减少 "
        f"{relative_reduction('imagenette', 'sift', 'transfer'):.1%}。"
    )
    chapter.para(
        "两套数据上，Accuracy 和 Macro-F1 的排序都是迁移 > 端到端 > SIFT > HSV。"
        "Macro-F1 与 Accuracy 接近，说明当前结果不是由某一个多数类单独拉高；"
        "但准确率差距的大小仍要结合后面的类别构成和预训练条件解释。"
    )
    pair_rows = []
    for dataset in DATASETS:
        row = pair[dataset, "sift", "transfer"]
        pair_rows.append([
            DISPLAY[dataset],
            integer(row["both_correct"]), integer(row["only_a"]), integer(row["only_b"]),
            integer(row["both_wrong"]),
            f'{int(row["only_b"]) - int(row["only_a"]):+d}',
        ])
    chapter.para(
        "只看总体正确数会掩盖两种相反的变化。表 6-2 将 SIFT 与迁移逐图配对；Food-101 和 Imagenette 分别有 "
        f"{integer(food_pair['only_b'])} 张和 {integer(image_pair['only_b'])} 张图只被迁移判对，"
        f"同时仍有 {food_pair['only_a']} 张和 {image_pair['only_a']} 张只被 SIFT 判对。"
        f"两者的净差 {int(food_pair['only_b'])-int(food_pair['only_a']):+d} 和 "
        f"{int(image_pair['only_b'])-int(image_pair['only_a']):+d}，"
        "正好等于两种方法的正确数之差。"
    )
    chapter.table("表 6-2  SIFT 与迁移模型的逐图配对结果（张）",
                  ["数据集", "两者都对", "仅 SIFT 对", "仅迁移对", "都错", "净增正确数"],
                  pair_rows, [1.9, 2.6, 2.4, 2.4, 2.3, 3.2])
    chapter.para(
        "把判断收紧到四种方法也只得到更清楚的结构：在 Food-101 和 Imagenette 中，"
        f"两种深度都判对而两种传统都判错的图分别有 {integer(food_cases['deep_both_correct_traditional_both_wrong'])} 张和 "
        f"{integer(image_cases['deep_both_correct_traditional_both_wrong'])} 张；"
        f"四种方法中只有 SIFT 判对的图分别只有 {food_cases['sift_only_correct']} 张和 "
        f"{image_cases['sift_only_correct']} 张；只有迁移判对的图分别有 {food_cases['transfer_only_correct']} 张"
        f"和 {image_cases['transfer_only_correct']} 张。"
        f"四种方法都判错的图则有 {food_cases['all_wrong']} 张和 {image_cases['all_wrong']} 张，"
        f"分别占测试集的 {food_cases['all_wrong']/1500:.2%} 和 {image_cases['all_wrong']/3925:.2%}。"
        "这说明深度路线的优势覆盖了大量传统方法都失败的样本，而 SIFT 仍保留了少量独有的正确判断；"
        "错误互补是事实，但不等于把两者简单相加就必然提高准确率。"
    )

    chapter.heading("6.4  逐类结果与典型错例")
    chapter.para(
        "表 6-3 和表 6-4 给出全部类别的 F1；末列为迁移相对 SIFT 的差值。"
        "逐类结果可以定位总体分数背后的类别差异，图 6-1 的总分则应与这些行一起阅读。"
    )
    for dataset, table_title in (
            ("food101", "表 6-3  Food-101 四方法的逐类 F1"),
            ("imagenette", "表 6-4  Imagenette 四方法的逐类 F1")):
        class_rows = []
        for label in summary[dataset]["labels"]:
            class_rows.append([
                label,
                f1(by_class[dataset, "hsv", label]),
                f1(by_class[dataset, "sift", label]),
                f1(by_class[dataset, "scratch", label]),
                f1(by_class[dataset, "transfer", label]),
                signed(by_class[dataset, "transfer", label] - by_class[dataset, "sift", label], 4),
            ])
        chapter.table(table_title, ["类别", "HSV", "SIFT", "端到端", "迁移", "迁移−SIFT"],
                      class_rows, [3.0, 2.25, 2.25, 2.3, 2.3, 2.7])

    low, high = class_range("food101", "transfer")
    chapter.para(
        f"Food-101 上，迁移在六个类别上都取得四者中的最高 F1，范围从 {f1(low)} 到 {f1(high)}；"
        f"端到端的范围为 {f1(class_range('food101', 'scratch')[0])} 到 "
        f"{f1(class_range('food101', 'scratch')[1])}，SIFT 为 "
        f"{f1(class_range('food101', 'sift')[0])} 到 {f1(class_range('food101', 'sift')[1])}。"
        f"SIFT 在 {sift_best_traditional('food101')}/{len(summary['food101']['labels'])} 个类别上高于 HSV；"
        "两者的最低类别分别是 takoyaki 的 0.3361 和 0.2697。"
        f"SIFT 的最大单向错误是 {top_text('food101', 'sift')}，占该类 {support['food101', 'sift', 'takoyaki']} 张样本的 "
        f"{confused('food101', 'sift', 'takoyaki', 'tacos')/support['food101', 'sift', 'takoyaki']:.2%}。"
        f"对应的错误在端到端和迁移中分别为 {confused('food101', 'scratch', 'takoyaki', 'tacos')} 张和 "
        f"{confused('food101', 'transfer', 'takoyaki', 'tacos')} 张；takoyaki 的召回率由 SIFT 的 "
        f"{pct(recall['food101', 'sift', 'takoyaki'])} 升到迁移的 "
        f"{pct(recall['food101', 'transfer', 'takoyaki'])}。"
    )
    chapter.para(
        f"迁移在 Food-101 上剩余的最大单向错误是 {top_text('food101', 'transfer')}。"
        "这说明深度特征并没有消除近义食物或相似摆盘之间的混淆；与 SIFT 相比，错误数量和错误方向都发生了变化，"
        "而不能简单理解为所有难例都被解决。"
    )
    chapter.para(
        f"Imagenette 上，迁移在十个类别上也全部最高，F1 范围为 "
        f"{f1(class_range('imagenette', 'transfer')[0])} 到 "
        f"{f1(class_range('imagenette', 'transfer')[1])}。chain saw 是四种方法共同的最低类别，"
        f"其 F1 分别为 {f1(by_class['imagenette', 'hsv', 'chain saw'])}、"
        f"{f1(by_class['imagenette', 'sift', 'chain saw'])}、"
        f"{f1(by_class['imagenette', 'scratch', 'chain saw'])} 和 "
        f"{f1(by_class['imagenette', 'transfer', 'chain saw'])}。"
        f"SIFT 只判对 chain saw 的 {int(recall['imagenette', 'sift', 'chain saw']*support['imagenette', 'sift', 'chain saw'])} "
        f"张（召回率 {pct(recall['imagenette', 'sift', 'chain saw'])}），最大错误为 "
        f"{top_text('imagenette', 'sift')}；迁移的同类召回率为 "
        f"{pct(recall['imagenette', 'transfer', 'chain saw'])}，其最大错误仅 "
        f"{top_text('imagenette', 'transfer')}。迁移在 Imagenette 上只剩 "
        f"{errors('imagenette')['transfer']} 个错误，最大单向错误也只有 4 张。"
    )
    chapter.para(
        f"SIFT 在 {sift_best_traditional('imagenette')}/10 个类别上高于 HSV，但并非处处更好："
        "tench 的 F1 是 HSV 的 0.4984 对 SIFT 的 0.3578，chain saw 是 0.1974 对 0.1505。"
        f"端到端在 Imagenette 上的整体结果介于传统和迁移之间，其中 chain saw 的 F1 为 "
        f"{f1(by_class['imagenette', 'scratch', 'chain saw'])}，仍把部分该类图片判成别的物体；"
        "迁移则在这个最难类别上达到 0.9728。"
    )

    picked = {}
    for dataset, category, key in (
            ("food101", "两种深度都正确，两种传统都错误", "food_deep"),
            ("imagenette", "两种深度都正确，两种传统都错误", "image_deep"),
            ("food101", "仅 SIFT 正确", "food_sift"),
            ("imagenette", "仅 SIFT 正确", "image_sift")):
        match = next((row for row in examples
                      if row["dataset"] == dataset and row["category"] == category), None)
        check(match is not None, f"Missing example: {dataset}/{category}")
        picked[key] = match
    example_rows = []
    for key, caption in (
            ("food_deep", "Food-101 / 深度正确"),
            ("image_deep", "Imagenette / 深度正确"),
            ("food_sift", "Food-101 / 仅 SIFT"),
            ("image_sift", "Imagenette / 仅 SIFT")):
        row = picked[key]
        example_rows.append([caption, row["sample_id"], row["y_true"], row["hsv"],
                             row["sift"], row["scratch"], row["transfer"]])
    chapter.para(
        "表 6-5 给出按固定规则选取的四个逐图例子：前两个是两种深度都判对而两种传统都判错，"
        f"后两个是只有 SIFT 判对。它们分别对应前面 {food_cases['deep_both_correct_traditional_both_wrong']} / "
        f"{image_cases['deep_both_correct_traditional_both_wrong']} 张和 "
        f"{food_cases['sift_only_correct']} / {image_cases['sift_only_correct']} 张样本。"
        "选取规则是按 CSV 中的样本顺序取每类第一个，而不是根据图像外观挑“最典型”的例子，"
        "因此它们只说明这些情况真实存在，不代表它们在各自集合中的频率。"
    )
    chapter.table("表 6-5  典型逐图例子",
                  ["数据集 / 情形", "sample_id", "真实", "HSV", "SIFT", "端到端", "迁移"],
                  example_rows, [2.6, 3.0, 1.4, 1.95, 1.95, 1.95, 1.95])
    chapter.para(
        "Food-101 的 sushi/1032052 在两种传统方法中分别被判为 tacos 和 waffles，"
        "而两种深度都判为 sushi；Imagenette 的 tench 样本则由 HSV 的 English springer 和 SIFT 的 gas pump "
        "变为深度模型的 tench。反向的例子同样存在：Food-101 的 sushi/1230335 被 SIFT 判对，"
        "却被两种深度都判为 tuna_tartare；Imagenette 的 gas pump 样本被 SIFT 判对，"
        "却被两种深度都判为 cassette player。公开仓库不包含原图，本章只报告预测记录层面的差异，"
        "不据此断言背景、光照或裁剪等视觉原因；需要判断具体原因时可按 sample_id 回到原图检查。"
    )

    chapter.heading("6.5  训练预算、预训练与结论")
    chapter.para(
        f"PJ2 的两条传统路线没有预训练。HSV 是 1,024 维全局颜色直方图，SIFT 词袋最终是 256 维，"
        f"分类器分别在 4,500 张和 9,469 张训练图上拟合，配置通过三折验证选择。深度路线则从训练池中留出 "
        f"{integer(train_food['scratch']['validation'])} 张和 {integer(train_image['scratch']['validation'])} 张作为验证集，"
        f"用 {integer(train_food['scratch']['train'])} 张和 {integer(train_image['scratch']['train'])} 张训练图训练 10 轮，"
        f"批量 64，参数量约 {train_food['scratch']['params']['total']/1e6:.2f}M。"
        "因此，深度方法不仅换了特征，也换了模型容量、优化方式和计算预算。"
    )
    chapter.para(
        f"PJ2 汇总记录的最终线性分类器拟合时间只有 {float(pj2_hsv['fit_seconds']):.2f} 秒和 "
        f"{float(pj2_hsv_image['fit_seconds']):.2f} 秒（HSV），"
        f"以及 {float(pj2_sift['fit_seconds']):.2f} 秒和 {float(pj2_sift_image['fit_seconds']):.2f} 秒（SIFT），"
        f"但 SIFT 特征提取本身已需 {float(pj2_sift['sift_extraction_wall_seconds']):.2f} 秒和 "
        f"{float(pj2_sift_image['sift_extraction_wall_seconds']):.2f} 秒，且上述拟合不含词典、量化和三折搜索。"
        f"本机 CPU、FP32 的深度训练累计约 {train_food['scratch']['total_seconds']:,.1f} 秒和 "
        f"{train_image['scratch']['total_seconds']:,.1f} 秒（端到端），以及 "
        f"{train_food['transfer']['total_seconds']:,.1f} 秒和 "
        f"{train_image['transfer']['total_seconds']:,.1f} 秒（迁移），均包含数据加载和首轮启动。"
        "这些计时的范围、机器和软件版本不同，不能据此给出严格的加速比或单位算力比较；"
        "它们只能说明手工特征加线性分类器和深度端到端训练处在不同的计算量级。"
    )
    chapter.para(
        f"迁移路线的 Accuracy {pct(image['transfer']['accuracy'])} 和 Macro-F1 "
        f"{f1(image['transfer']['macro_f1'])} 必须在预训练语境中阅读。Imagenette 的十个类别来自 "
        "ImageNet-1K 的 1,000 类自然图像；虽然第 5 章核查了冻结参数和 BatchNorm，"
        "并未进行样本级重合审计。因此 Imagenette 上的迁移分数可能包含对预训练类别和图像的再利用，"
        "不能直接解释为对全新类别的泛化能力。Food-101 六类与 ImageNet-1K 的类别集合不完全相同，"
        "但同样没有完成逐样本的预训练重合排查。"
    )
    chapter.para(
        "端到端与迁移的差值也不能单独归因于预训练：前者随机初始化并更新约 11.18M 个参数，"
        "后者使用 ImageNet-1K 权重、冻结 11.18M 个骨干参数，只更新 3,078 或 5,130 个线性头参数，"
        "两种方案的初始化方式和可训练范围同时变化。我们只能把它们的差值解释为整套训练方案的差异。"
        "同理，深度方法与 PJ2 方法的差异还混合了手工特征、容量、优化器、轮数和预训练的差别。"
    )
    chapter.para(
        "Food-101 中原报告已指出一对跨划分像素相同的样本，本章沿用原测试清单，"
        "该单张图至多影响约 0.067 个百分点的固定分母准确率；它不改变四条路线的排序。"
        "测试集只使用一次，结果未做重复种子的置信区间或显著性检验，因此表中较小的类别差值不宜过度解读。"
        "在本实验的固定划分和协议下，结论是：ResNet-18 深度表示在总体和全部类别上都优于两种手工特征；"
        "冻结的 ImageNet-1K 预训练方案取得最好结果，但其中包含预训练类别带来的不合比例的便利。"
        "SIFT 仍有 25 张和 2 张图是四种方法中唯一判对的，说明传统局部描述子并未被完全替代；"
        "若继续研究，应在统一训练预算、做完样本级去重后重做预训练对照，并再评估简单的预测集成是否真有收益。"
    )

    chapter.heading("6.6  复现与交接")
    chapter.para(
        "在仓库根目录运行以下命令。compare_results.py 读取已对齐的四条逐图预测，"
        "写出 results/reproduction/comparison/ 下的汇总 CSV、JSON、配对表、混淆计数、典型例子和三张图；"
        "chapter6.py 再只用这些保存的比较结果重建本报告的第 6 章。"
    )
    chapter.para(
        "python code/compare_results.py --base results/reproduction\n"
        "python code/chapter6.py --base results/reproduction",
        "code"
    )
    chapter.para(
        "第 5 章评估后应先运行 verify_reproduction.py 生成两份 *_paired.csv；本章的输入校验和哈希记录在 "
        "comparison/metadata.json。compare_results.py 只依赖已保存的预测，不需要重新读取原图或加载权重。"
        "若改用其他评估根目录，只需让 --base 指向同时含 evaluation/ 和训练摘要的目录，并确保配对文件已生成。"
        "chapter6.py 默认更新 report/Project3-2-2.docx，且只替换最后一个一级标题之后的内容；"
        "运行前会检查第 6 章确实是最后一章，第 1 至 5 章保持原样。"
    )
    chapter.para(
        "本次比较使用第 5 章的 results/reproduction：四个 ResNet-18 检查点由同一份固定划分在本机重训，"
        "传统预测来自 PJ2 的已核对快照。逐类 F1 的独立柱状图保存在 "
        "comparison/food101_per_class_f1.png 和 comparison/imagenette_per_class_f1.png，"
        "便于复核或课堂展示。"
    )

    out = (args.out or args.source).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    temp = out.with_name(out.name + ".chapter6.tmp")
    try:
        chapter.doc.save(temp)
        reopened = Document(temp)
        headings = [paragraph.text for paragraph in reopened.paragraphs
                    if paragraph.style.name == "Heading 2"
                    and paragraph.text.startswith("6.")]
        check(headings == ["6.1  比较对象与实验设置", "6.2  配对方法与函数原理",
                           "6.3  总体结果", "6.4  逐类结果与典型错例",
                           "6.5  训练预算、预训练与结论", "6.6  复现与交接"],
              "Chapter 6 headings were not rebuilt correctly")
        text = "\n".join(paragraph.text for paragraph in reopened.paragraphs)
        for placeholder in ("插入关键代码", "记录深度方法", "插入实测图表", "待填"):
            check(placeholder not in text, f"Unexpected placeholder remains: {placeholder}")
        check(len(reopened.tables) == len(doc.tables), "Unexpected table count after rebuild")
        os.replace(temp, out)
    finally:
        if temp.exists():
            temp.unlink()
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="Evaluation root containing comparison/ and training summaries")
    parser.add_argument("--source", type=Path, default=REPORT,
                        help="Existing report containing Chapters 1-5 and the Chapter 6 heading")
    parser.add_argument("--out", type=Path,
                        help="Destination report; defaults to rewriting --source in place")
    args = parser.parse_args()
    build(args)
