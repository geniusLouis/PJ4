"""Generate chapter 2 illustrations, validation curves and paired test examples."""

import argparse
from pathlib import Path

import numpy as np
from check_project import DATA, SIZES, manifest, read, require
from early_fusion import baseline
from extract_hsv import WORK
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from prepare_protocol import write_csv
from train_baselines import target

NAMES = ("Food-101", "Imagenette")
INK, ACCENT, GREEN = "#173e51", "#a44922", "#356f5b"


def flow(dest, raw):
    fig = Figure(figsize=(9.4, 3.15))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    row = next(r for r in manifest("food101")[0] if r["split"] == "train")
    photo = fig.add_axes([0.015, 0.25, 0.16, 0.5])
    with Image.open(raw / row["path"]) as im:
        photo.imshow(ImageOps.exif_transpose(im).convert("RGB"))
    photo.axis("off")
    ax.text(0.095, 0.16, "Same image ID", ha="center", fontsize=11, color=INK)
    for x, y, title, detail, color in [
        (0.33, 0.75, "Global HSV", "16 × 8 × 8 bins  /  1,024", INK),
        (0.33, 0.25, "SIFT + BoVW", "256 visual words", ACCENT),
        (0.605, 0.50, "Concatenate", "1,280 features", GREEN),
        (0.858, 0.50, "LinearSVC", "6 or 10 margins", INK),
    ]:
        ax.text(
            x,
            y + 0.055,
            title,
            color=color,
            fontsize=14,
            fontweight="bold",
            ha="center",
        )
        ax.text(x, y - 0.07, detail, fontsize=11, ha="center", color="#1c262a")
    for start, end in [
        ((0.175, 0.54), (0.224, 0.75)),
        ((0.175, 0.46), (0.224, 0.25)),
        ((0.44, 0.75), (0.522, 0.54)),
        ((0.44, 0.25), (0.522, 0.46)),
        ((0.69, 0.50), (0.776, 0.50)),
    ]:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            arrowprops={"arrowstyle": "->", "lw": 1.6, "color": "#61777d"},
        )
    ax.text(0.475, 0.865, "Scale h", ha="center", fontsize=10.5, color=INK)
    ax.text(0.475, 0.115, "Scale b", ha="center", fontsize=10.5, color=ACCENT)
    fig.savefig(dest / "flow.png", dpi=225)


def weight_plot(src, dest):
    rows = read(src / "early_search.csv")
    fig = Figure(figsize=(9, 3.7))
    axes = fig.subplots(1, 2, sharey=True)
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.16, top=0.805, wspace=0.1)
    for ds, name, ax in zip(SIZES, NAMES, axes, strict=True):
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b6ba")
        ax.tick_params(length=0, pad=6)
        ax.grid(axis="y", color="#d5dedf")
        for c, col, mark in [(0.1, INK, "o"), (1, GREEN, "s"), (10, ACCENT, "^")]:
            data = [r for r in rows if r["dataset"] == ds and float(r["C"]) == c]
            y = [
                float(next(r["macro_f1"] for r in data if r["method"] == key))
                for key in ("a25", "a50", "a75")
            ]
            ax.plot(
                [0.25, 0.5, 0.75],
                y,
                color=col,
                marker=mark,
                ms=6,
                lw=1.9,
                label=f"C = {c:g}",
            )
            if c == 0.1:
                for alpha, value in zip([0.25, 0.5, 0.75], y, strict=True):
                    ax.annotate(
                        f"{value:.4f}",
                        (alpha, value),
                        xytext=(0, 9),
                        textcoords="offset points",
                        color=col,
                        fontsize=10,
                        ha="center",
                    )
        ax.set(xlim=(0.16, 0.84), ylim=(0.42, 0.59), title=name, xlabel="HSV weight  α")
        ax.set_xticks([0.25, 0.50, 0.75])
    axes[0].set_ylabel("Validation Macro-F1")
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False
    )
    fig.savefig(dest / "weights.png", dpi=225)


def class_plot(src, dest):
    rows = read(src / "test_class_comparison.csv")
    fig = Figure(figsize=(9.4, 4.35))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.135, right=0.99, bottom=0.13, top=0.805, wspace=0.64)
    for ds, name, ax in zip(SIZES, NAMES, axes, strict=True):
        data = [r for r in rows if r["dataset"] == ds]
        y = np.arange(len(data))
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#a7b6ba")
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", color="#d5dedf")
        ax.set_axisbelow(True)
        for key, mark, col, label in [
            ("hsv", "o", INK, "HSV"),
            ("bovw", "s", ACCENT, "BoVW"),
            ("early", "D", GREEN, "Early fusion"),
        ]:
            ax.scatter(
                [float(r[key]) for r in data],
                y,
                s=42,
                marker=mark,
                color=col,
                label=label,
            )
        ax.set_yticks(y, [r["label"] for r in data], fontsize=10)
        ax.set(
            xlim=(0.1, 0.76), ylim=(len(data) - 0.5, -0.5), title=name, xlabel="Test F1"
        )
    fig.legend(
        *axes[0].get_legend_handles_labels(), ncol=3, loc="upper center", frameon=False
    )
    fig.savefig(dest / "class_f1.png", dpi=225)


def examples(src, dest, raw):
    fig = Figure(figsize=(9.2, 5.3))
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(
        left=0.055, right=0.995, bottom=0.115, top=0.91, hspace=0.49, wspace=0.08
    )
    selected = []
    for i, ds in enumerate(SIZES):
        ids, truth, names, y = target(ds, "test")
        h, b = [baseline(ds, "test", key, ids, truth, names) for key in ["hsv", "bovw"]]
        rows = read(src / ds / "test/early_predictions.csv")
        require(
            [(r["sample_id"], r["y_true"]) for r in rows] == list(zip(ids, truth)),
            "example order",
        )
        e = np.array([names.index(r["y_pred"]) for r in rows])
        paths = [r["path"] for r in manifest(ds)[0] if r["split"] == "test"]
        cases = [
            ("Both wrong, corrected", (h != y) & (b != y) & (e == y)),
            ("BoVW correct, fusion wrong", (h != y) & (b == y) & (e != y)),
            ("All three wrong", (h != y) & (b != y) & (e != y)),
        ]
        for j, (title, mask) in enumerate(cases):
            candidates = np.flatnonzero(mask)
            k = candidates[len(candidates) // 2]
            r = {
                "dataset": ds,
                "case": title,
                "sample_id": ids[k],
                "path": paths[k],
                "truth": truth[k],
                "hsv": names[h[k]],
                "bovw": names[b[k]],
                "early": names[e[k]],
            }
            selected.append(r)
            ax = axes[i, j]
            with Image.open(raw / paths[k]) as im:
                ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=11.5, fontweight="bold", pad=8)
            ax.text(
                0.5,
                -0.06,
                r["truth"],
                ha="center",
                va="top",
                fontsize=11,
                fontweight="bold",
                transform=ax.transAxes,
            )
            ax.text(
                0.5,
                -0.21,
                " / ".join(r[m] for m in ("hsv", "bovw", "early")),
                ha="center",
                va="top",
                fontsize=9.35,
                transform=ax.transAxes,
            )
        fig.text(
            0.02,
            0.745 - 0.48 * i,
            NAMES[i],
            ha="center",
            va="center",
            rotation=90,
            fontsize=11,
        )
    fig.savefig(dest / "test_examples.png", dpi=225)
    write_csv(src / "test_examples.csv", selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=WORK / "results")
    p.add_argument("--raw-root", type=Path, default=DATA / "raw")
    args = p.parse_args()
    dest = args.out / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    flow(dest, args.raw_root)
    weight_plot(args.out, dest)
    class_plot(args.out, dest)
    examples(args.out, dest, args.raw_root)
