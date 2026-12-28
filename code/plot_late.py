"""Chapter 3 diagrams for the report and the group presentation."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.font_manager import fontManager
import numpy as np

from check_project import ROOT, read

OUT = ROOT / "results/03"
BLUE, ORANGE = "#174f70", "#ac451c"


def diagram():
    fig, ax = plt.subplots(figsize=(10, 2.7))
    ax.set(xlim=(0, 10), ylim=(0, 2.7))
    ax.axis("off")
    fig.subplots_adjust(0, 0, 1, 1)

    def box(x, y, w, headline, detail, color=BLUE):
        ax.add_patch(FancyBboxPatch((x, y-.46), w, .92, boxstyle="round,pad=0.02,rounding_size=0.07",
                                    edgecolor=color, facecolor="#f6f8fa", linewidth=1.25))
        ax.text(x+w/2, y+.15, headline, ha="center", va="center", color=color, size=14)
        ax.text(x+w/2, y-.19, detail, ha="center", va="center", color="#152534", size=12)

    def arrow(x, y, x2, y2):
        ax.annotate("", (x2, y2), (x, y), arrowprops=dict(arrowstyle="->", color="#485968", lw=1.4))

    for y, label, dim, color in [(2., "全图 HSV", "1024 维", BLUE), (.7, "SIFT 词袋", "256 维", ORANGE)]:
        box(.05, y, 1.58, label, dim, color)
        arrow(1.67, y, 2.13, y)
        box(2.15, y, 1.65, "LinearSVC", "各类决策分数", color)
        arrow(3.84, y, 4.29, y)
        box(4.32, y, 1.53, "逐图标准化", "类别维度", color)
        arrow(5.88, y, 6.56, 1.35+(y-1.35)*.38)
    box(6.6, 1.35, 1.55, "加权求和", "验证集选 α")
    arrow(8.18, 1.35, 8.61, 1.35)
    box(8.64, 1.35, 1.3, "取最大值", "预测类别")
    fig.savefig(OUT / "late_method.png", dpi=220)
    plt.close(fig)


def accuracy():
    rows = read(OUT / "test_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.3), layout="constrained")
    for ax, ds, name in zip(axes, ("food101", "imagenette"), ("Food-101", "Imagenette")):
        data = {r["method"]: r for r in rows if r["dataset"] == ds}
        vals = [float(data[m]["accuracy"])*100 for m in ("hsv", "bovw", "early", "late")]
        bars = ax.barh(np.arange(4), vals, color=["#93aab9", "#708da1", BLUE, ORANGE], height=.63)
        ax.bar_label(bars, fmt="%.2f%%", padding=5, fontsize=12)
        ax.set(yticks=range(4), yticklabels=["HSV", "BoVW", "早融", "后融"], xlim=(0, 70),
               title=f"{name}  (n = {data['late']['n']})", xlabel="测试准确率（%）")
        ax.set_xticks([0, 20, 40, 60])
        ax.invert_yaxis()
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(length=0, labelsize=12)
    fig.savefig(OUT / "late_accuracy.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    fonts = {f.name for f in fontManager.ttflist}
    plt.rcParams["font.family"] = ["DejaVu Sans", next((f for f in
        ("SimHei", "Microsoft YaHei", "PingFang SC", "Noto Sans CJK SC", "SimSun") if f in fonts),
        "sans-serif")]
    diagram()
    accuracy()
