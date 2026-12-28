"""Chapter 4. Generate publication-ready figures for multi-level deep feature fusion."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np

from check_project import ROOT, read

METHOD_LABELS = {
    "orig_transfer": "原迁移头\n(PJ3)",
    "l3_linear": "仅 Layer3\n(256维)",
    "l4_linear": "仅 Layer4\n重训(512维)",
    "concat_linear": "拼接线性头\n(768维)",
    "concat_mlp": "拼接MLP\n(768维)",
    "equal_proj": "等权投影\n(g=0.5)",
    "gated_proj": "门控投影\n(可学习g)",
}

METHOD_SHORT = {
    "orig_transfer": "原迁移头 (PJ3)",
    "l3_linear": "仅 Layer3",
    "l4_linear": "仅 Layer4 重训",
    "concat_linear": "拼接线性头 (768)",
    "concat_mlp": "拼接 MLP",
    "equal_proj": "等权投影 (g=0.5)",
    "gated_proj": "门控投影 (可学习 g)",
}

CLASS_ZH = {
    "sushi": "寿司",
    "tacos": "墨西哥卷饼",
    "takoyaki": "章鱼烧",
    "tiramisu": "提拉米苏",
    "tuna_tartare": "金枪鱼塔塔",
    "waffles": "华夫饼",
    "tench": "丁鱥",
    "English springer": "史宾格犬",
    "cassette player": "卡带机",
    "chain saw": "链锯",
    "church": "教堂",
    "French horn": "圆号",
    "garbage truck": "垃圾车",
    "gas pump": "加油机",
    "golf ball": "高尔夫球",
    "parachute": "降落伞",
}


def setup_fonts():
    from matplotlib import font_manager

    for fp in (
        "/usr/share/fonts/truetype/noto-cjk/NotoSansCJKsc-Regular.otf",
        "/usr/share/fonts/truetype/noto-cjk/NotoSansCJKsc-Bold.otf",
    ):
        if Path(fp).is_file():
            font_manager.fontManager.addfont(fp)
    plt.rcParams["font.sans-serif"] = [
        "Noto Sans CJK SC",
        "SimHei",
        "PingFang SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 220


def draw_box(ax, x, y, w, h, text, fc="#eaf2f8", ec="#2c5f8a", fontsize=9, bold=False):
    box = patches.FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.02,rounding_size=0.03",
        facecolor=fc, edgecolor=ec, linewidth=1.3,
    )
    ax.add_patch(box)
    ax.text(
        x + w / 2, y + h / 2, text,
        ha="center", va="center", fontsize=fontsize,
        fontweight="bold" if bold else "normal", color="#1a1a1a",
    )


def draw_arrow(ax, x1, y1, x2, y2, color="#444444"):
    ax.annotate(
        "", xy=(x2, y2), xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, shrinkA=2, shrinkB=2),
    )


def plot_architecture(fig_dir):
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    ax.set_xlim(0, 10.5)
    ax.set_ylim(0, 4.4)
    ax.axis("off")

    # Input & frozen backbone
    draw_box(ax, 0.2, 1.75, 1.45, 0.9, "固定预处理输入\nResize(256)\nCenterCrop(224)\n3×224×224", fc="#f4f6f7", ec="#566573", fontsize=8.5)
    draw_box(ax, 2.0, 1.75, 1.65, 0.9, "冻结 ResNet-18\nconv1 ~ layer2\n(eval, BN固定)", fc="#ebf5fb", ec="#2874a6", fontsize=8.5)
    draw_box(ax, 4.0, 2.65, 1.55, 0.85, "layer3 (冻结)\nGAP → 256 维\ntransfer_l3.npz", fc="#e8f8f5", ec="#148f77", fontsize=8.5, bold=True)
    draw_box(ax, 4.0, 0.95, 1.55, 0.85, "layer4 (冻结)\nGAP → 512 维\ntransfer_l4.npz", fc="#fef9e7", ec="#b7950b", fontsize=8.5, bold=True)

    # Fusion heads
    draw_box(ax, 6.05, 3.25, 2.1, 0.72, "拼接头 (768 维)\nLinear(768→C) / MLP", fc="#f5eef8", ec="#7d3c98", fontsize=8.5)
    draw_box(ax, 6.05, 1.95, 2.1, 0.95, "双路投影 + 门控融合\nu=Proj3(f3), v=Proj4(f4)\ng=σ(W[u;v]+b)\nz=g*u+(1-g)*v", fc="#fdedec", ec="#c0392b", fontsize=8.2, bold=True)
    draw_box(ax, 6.05, 0.55, 2.1, 0.95, "单层对照分支\n原 PJ3 迁移头 (fc)\n仅 layer3 / 仅 layer4 重训", fc="#f4f6f7", ec="#7f8c8d", fontsize=8.2)

    # Outputs
    draw_box(ax, 8.6, 2.55, 1.65, 0.9, "多层融合输出\nmultilevel_scores\n(N×C logits)\n→ 交付 06", fc="#eafaf1", ec="#1e8449", fontsize=8.3, bold=True)
    draw_box(ax, 8.6, 0.75, 1.65, 0.9, "原始迁移输出\ntransfer_logits\n& transfer_l4\n→ 交付 05 / 06", fc="#fef5e7", ec="#ca6f1e", fontsize=8.3)

    # Arrows
    draw_arrow(ax, 1.67, 2.2, 1.98, 2.2)
    draw_arrow(ax, 3.67, 2.4, 3.98, 3.05)
    draw_arrow(ax, 4.78, 2.63, 4.78, 1.83)
    # From layer3/layer4 to heads
    draw_arrow(ax, 5.57, 3.15, 6.03, 3.55)
    draw_arrow(ax, 5.57, 2.95, 6.03, 2.55)
    draw_arrow(ax, 5.57, 1.55, 6.03, 3.45)
    draw_arrow(ax, 5.57, 1.40, 6.03, 2.30)
    draw_arrow(ax, 5.57, 1.15, 6.03, 1.05)
    # To outputs
    draw_arrow(ax, 8.17, 3.55, 8.58, 3.15)
    draw_arrow(ax, 8.17, 2.42, 8.58, 2.90)
    draw_arrow(ax, 8.17, 1.05, 8.58, 1.15)

    fig.tight_layout()
    fig.savefig(fig_dir / "method_arch.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_ablation(out_dir, fig_dir):
    rows = read(out_dir / "test_ablation.csv")
    methods = ["orig_transfer", "l3_linear", "l4_linear", "concat_linear", "concat_mlp", "equal_proj", "gated_proj"]
    colors = ["#7f8c8d", "#5dade2", "#2e86c1", "#27ae60", "#16a085", "#f39c12", "#c0392b"]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    titles = {"food101": "Food-101 测试集 (n=1,500)", "imagenette": "Imagenette 测试集 (n=3,925)"}
    ylims = {"food101": (78, 93.5), "imagenette": (90, 100.5)}

    for ax, ds in zip(axes, ("food101", "imagenette")):
        sub = {r["method"]: r for r in rows if r["dataset"] == ds}
        means = [float(sub[m]["f1_mean"]) * 100 for m in methods]
        stds = [float(sub[m]["f1_std"]) * 100 for m in methods]
        x = np.arange(len(methods))
        bars = ax.bar(x, means, yerr=stds, capsize=3.5, width=0.62, color=colors, edgecolor="#333333", linewidth=0.7)
        ax.axhline(means[0], color="#7f8c8d", linestyle="--", linewidth=1.0, alpha=0.8)
        for bar, m_val, s_val in zip(bars, means, stds):
            label = f"{m_val:.2f}%" if s_val < 1e-4 else f"{m_val:.2f}\n±{s_val:.2f}"
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                m_val + s_val + (0.28 if ds == "food101" else 0.12),
                label, ha="center", va="bottom", fontsize=7.5,
            )
        ax.set_xticks(x)
        ax.set_xticklabels([METHOD_LABELS[m] for m in methods], fontsize=8)
        ax.set_ylabel("测试 Macro-F1 (%)")
        ax.set_title(titles[ds], fontsize=10.5, fontweight="bold")
        ax.set_ylim(*ylims[ds])
        ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(fig_dir / "ablation_comparison.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_val_curves(out_dir, fig_dir):
    sel = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
    show_methods = [
        ("l3_linear", "#5dade2", "--"),
        ("l4_linear", "#2e86c1", "-."),
        ("concat_linear", "#27ae60", "-"),
        ("equal_proj", "#f39c12", "--"),
        ("gated_proj", "#c0392b", "-"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))
    titles = {"food101": "Food-101 验证集 (n=672)", "imagenette": "Imagenette 验证集 (n=1,420)"}

    for ax, ds in zip(axes, ("food101", "imagenette")):
        rows = read(out_dir / ds / "val_curves.csv")
        orig_f1 = sel[ds]["orig_transfer_val"]["val_macro_f1"] * 100
        ax.axhline(orig_f1, color="#555555", linestyle=":", linewidth=1.3, label=f"原迁移头 ({orig_f1:.2f}%)")
        for m, color, ls in show_methods:
            sub = [r for r in rows if r["method"] == m]
            epochs = [int(r["epoch"]) for r in sub]
            vals = [float(r["val_macro_f1"]) * 100 for r in sub]
            ax.plot(epochs, vals, color=color, linestyle=ls, linewidth=1.7, label=METHOD_SHORT[m])
        ax.set_xlabel("训练轮次 (Epoch)")
        ax.set_ylabel("验证 Macro-F1 (%)")
        ax.set_title(titles[ds], fontsize=10.5, fontweight="bold")
        ax.grid(alpha=0.3, linestyle=":")
        ax.legend(fontsize=7.8, loc="lower right", frameon=True, framealpha=0.9)

    fig.tight_layout()
    fig.savefig(fig_dir / "val_curves.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_class_and_gate(out_dir, fig_dir):
    sel = json.loads((out_dir / "selection.json").read_text(encoding="utf-8"))
    pc_rows = read(out_dir / "test_per_class.csv")
    gate_rows = read(out_dir / "test_gate_stats.csv")

    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))

    # Left: Food-101 per-class test F1 comparison
    ax = axes[0]
    ds = "food101"
    primary = sel[ds]["primary_method"]
    compare_ms = [
        ("orig_transfer", "原迁移头", "#7f8c8d"),
        ("l3_linear", "仅 Layer3", "#5dade2"),
        ("l4_linear", "仅 Layer4 重训", "#2e86c1"),
        (primary, f"主多层融合 ({METHOD_SHORT[primary]})", "#c0392b"),
    ]
    classes = [r["label"] for r in pc_rows if r["dataset"] == ds and r["method"] == "orig_transfer"]
    x = np.arange(len(classes))
    w = 0.2
    for idx, (m, lbl, col) in enumerate(compare_ms):
        vals = [float(r["f1"]) * 100 for r in pc_rows if r["dataset"] == ds and r["method"] == m]
        ax.bar(x + (idx - 1.5) * w, vals, width=w, label=lbl, color=col, edgecolor="#333333", linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([CLASS_ZH.get(c, c) for c in classes], fontsize=8.5)
    ax.set_ylabel("测试 F1 (%)")
    ax.set_ylim(70, 96)
    ax.set_title("Food-101 逐类测试 F1 对比", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    ax.legend(fontsize=7.6, loc="lower right")

    # Right: Gate distribution (layer3 vs layer4) across both datasets on test set
    ax2 = axes[1]
    food_g = [r for r in gate_rows if r["dataset"] == "food101"]
    img_g = [r for r in gate_rows if r["dataset"] == "imagenette"]
    all_g = food_g + img_g
    labels_g = [CLASS_ZH.get(r["label"], r["label"]) for r in all_g]
    g3 = np.array([float(r["gate_l3_mean"]) for r in all_g])
    g4 = 1.0 - g3
    y_pos = np.arange(len(all_g))
    ax2.barh(y_pos, g3, color="#16a085", alpha=0.85, label="Layer3 门控权重 g")
    ax2.barh(y_pos, g4, left=g3, color="#e67e22", alpha=0.85, label="Layer4 门控权重 (1-g)")
    ax2.axvline(0.5, color="#222222", linestyle="--", linewidth=0.9)
    ax2.axhline(len(food_g) - 0.5, color="#333333", linestyle="-", linewidth=1.0)
    ax2.set_yticks(y_pos)
    ax2.set_yticklabels(labels_g, fontsize=8)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("测试集逐类平均门控占比")
    ax2.set_title("门控投影头各层权重分布（上：Food-101，下：Imagenette）", fontsize=10, fontweight="bold")
    ax2.legend(fontsize=7.6, loc="lower right")

    fig.tight_layout()
    fig.savefig(fig_dir / "class_f1_and_gate.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_cases(out_dir, fig_dir, raw_root):
    from PIL import Image, ImageOps

    cases_path = out_dir / "cases.csv"
    if not cases_path.is_file() or raw_root is None or not raw_root.is_dir():
        return
    rows = read(cases_path)
    if len(rows) < 6:
        return
    order = [
        ("food101", "recovered", "纠正（原错 → 融合对）"),
        ("food101", "regressed", "退化（原对 → 融合错）"),
        ("food101", "both_wrong", "共同失败（均判错）"),
        ("imagenette", "recovered", "纠正（原错 → 融合对）"),
        ("imagenette", "regressed", "退化（原对 → 融合错）"),
        ("imagenette", "both_wrong", "共同失败（均判错）"),
    ]
    lookup = {(r["dataset"], r["case"]): r for r in rows}
    fig, axes = plt.subplots(2, 3, figsize=(10.8, 6.2))
    for ax, (ds, kind, col_title) in zip(axes.flat, order):
        r = lookup[(ds, kind)]
        img_path = raw_root / r["path"]
        with Image.open(img_path) as im:
            rgb = ImageOps.exif_transpose(im).convert("RGB")
            ax.imshow(rgb)
        ax.set_xticks([])
        ax.set_yticks([])
        t_zh = CLASS_ZH.get(r["y_true"], r["y_true"])
        o_zh = CLASS_ZH.get(r["orig_transfer"], r["orig_transfer"])
        m_zh = CLASS_ZH.get(r["multilevel"], r["multilevel"])
        if ds == "food101":
            ax.set_title(col_title, fontsize=10, fontweight="bold", pad=5)
        ax.set_xlabel(
            f"真实：{t_zh} | 原迁移：{o_zh} → 多层：{m_zh}\n"
            f"真类概率：{float(r['orig_true_prob']):.2f} → {float(r['ml_true_prob']):.2f}",
            fontsize=8.2,
            labelpad=4,
        )
    fig.tight_layout()
    fig.savefig(fig_dir / "test_cases.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results/04")
    parser.add_argument("--raw-root", type=Path, default=None)
    args = parser.parse_args()
    setup_fonts()
    fig_dir = args.out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    plot_architecture(fig_dir)
    plot_ablation(args.out, fig_dir)
    plot_val_curves(args.out, fig_dir)
    plot_class_and_gate(args.out, fig_dir)
    plot_cases(args.out, fig_dir, args.raw_root)
    print(f"Saved figures to {fig_dir}")


if __name__ == "__main__":
    main()
