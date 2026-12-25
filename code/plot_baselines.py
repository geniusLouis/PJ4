"""Reproduce the chapter figures and paired test accuracy uncertainty."""

import argparse
from pathlib import Path

import numpy as np
from check_project import DATA, SIZES, manifest, read, require
from matplotlib.figure import Figure
from PIL import Image, ImageOps
from prepare_protocol import OUT, write_csv

NAMES = ["Food-101", "Imagenette"]
INK, ACCENT = "#173e51", "#a44922"


def style(ax):
    ax.spines[["right", "top", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#b4bdbe")
    ax.tick_params(length=0, pad=6)
    ax.set_axisbelow(True)


def draw_search(src, dest):
    data = read(src / "baseline_search.csv")
    fig = Figure(figsize=(8.8, 3.35))
    left, right = fig.subplots(1, 2, sharey=True)
    for ds, title, ax in zip(SIZES, NAMES, (left, right)):
        style(ax)
        ax.grid(axis="y", color="#d9dfe1", lw=0.8)
        for key, method, col, marker in [("hsv", "HSV", INK, "o"), ("bovw", "BoVW", ACCENT, "s")]:
            rows = sorted(
                [r for r in data if r["dataset"] == ds and r["method"] == key],
                key=lambda r: float(r["C"]),
            )
            ys = [float(r["macro_f1"]) for r in rows]
            ax.plot(range(3), ys, color=col, marker=marker, lw=2, ms=6, label=method)
            for i, (row, y) in enumerate(zip(rows, ys)):
                if int(row["selected"]):
                    ax.scatter(i, y, s=116, facecolor="none", edgecolor=col, lw=1.1)
                ax.annotate(
                    f"{y:.4f}",
                    (i, y),
                    xytext=(0, 10 if key == "bovw" else -16),
                    textcoords="offset points",
                    ha="center",
                    fontsize=10,
                    color=col,
                )
        ax.set_xticks(range(3), ["0.1", "1", "10"])
        ax.set(xlim=(-0.3, 2.3), ylim=(0.28, 0.47), title=title)
        ax.set_xlabel("C", labelpad=2)
    left.set_ylabel("Validation Macro-F1")
    fig.legend(*left.get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.subplots_adjust(left=0.094, right=0.986, top=0.805, bottom=0.17, wspace=0.09)
    fig.savefig(dest / "c_sensitivity.png", dpi=240)


def draw_classes(src, dest):
    data = read(src / "test_per_class.csv")
    fig = Figure(figsize=(9, 4.25))
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.14, right=0.98, top=0.81, bottom=0.15, wspace=0.76)
    for ds, title, ax in zip(SIZES, NAMES, axes):
        style(ax)
        ax.grid(axis="x", color="#d9dfe1", lw=0.7)
        names = manifest(ds)[1]
        vals = {(r["method"], r["label"]): float(r["f1"]) for r in data if r["dataset"] == ds}
        y = np.arange(len(names))
        a, b = [[vals[m, c] for c in names] for m in ["hsv", "bovw"]]
        ax.hlines(y, a, b, colors="#9eaeb3", lw=1.7)
        ax.scatter(a, y, color=INK, label="HSV", s=46, zorder=3)
        ax.scatter(b, y, color=ACCENT, label="BoVW", s=38, marker="s", zorder=3)
        ax.set_yticks(y, names, fontsize=10.5)
        ax.set(xlim=(0.12, 0.65), ylim=(len(y) - 0.5, -0.5), title=title, xlabel="Test F1")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=2, frameon=False)
    fig.savefig(dest / "class_f1.png", dpi=240)


def paired_rows(src, ds, split):
    a, b = [read(src / ds / split / f"{m}_predictions.csv") for m in ("hsv", "bovw")]
    rows = [r for r in manifest(ds)[0] if r["split"] == split]
    for row, x, y in zip(rows, a, b, strict=True):
        require(
            row["label"] == x["y_true"] == y["y_true"]
            and row["sample_id"] == x["sample_id"] == y["sample_id"],
            "mismatched predictions",
        )
        yield {**row, "hsv": x["y_pred"], "bovw": y["y_pred"]}


def interval(src, ds):
    # Resample image indices, keeping the two decisions paired on each image.
    rows = list(paired_rows(src, ds, "test"))
    d = np.array([int(r["bovw"] == r["label"]) - int(r["hsv"] == r["label"]) for r in rows])
    rng = np.random.default_rng(42)
    draws = np.concatenate(
        [d[rng.integers(len(d), size=(100, len(d)))].mean(1) for _ in range(100)]
    )
    lo, hi = np.quantile(100 * draws, [0.025, 0.975])
    return {
        "dataset": ds,
        "n": len(d),
        "delta_pp": 100 * d.mean(),
        "lower_pp": lo,
        "upper_pp": hi,
        "seed": 42,
        "repetitions": len(draws),
    }


def examples(src, dest, raw):
    fig = Figure(figsize=(8.7, 4.65))
    fig.subplots_adjust(left=0.065, right=0.996, top=0.91, bottom=0.105, wspace=0.045, hspace=0.46)
    axes = fig.subplots(2, 3)
    selected = []
    for i, ds in enumerate(SIZES):
        rows = list(paired_rows(src, ds, "val"))
        for j, (a, b, title) in enumerate(
            [(1, 0, "HSV only"), (0, 1, "BoVW only"), (0, 0, "Both wrong")]
        ):
            matches = [
                r for r in rows if (r["hsv"] == r["label"]) == a and (r["bovw"] == r["label"]) == b
            ]
            r = matches[len(matches) // 2]
            selected.append(dict(dataset=ds, case=title, **r))
            ax = axes[i, j]
            with Image.open(raw / r["path"]) as im:
                ax.imshow(ImageOps.exif_transpose(im).convert("RGB"))
            ax.axis("off")
            if i == 0:
                ax.set_title(title, fontsize=12, fontweight="bold", pad=6)
            ax.text(
                0.5,
                -0.06,
                r["label"],
                ha="center",
                va="top",
                transform=ax.transAxes,
                fontsize=10.5,
                fontweight="bold",
            )
            ax.text(
                0.5,
                -0.218,
                r["hsv"] + "  /  " + r["bovw"],
                ha="center",
                va="top",
                transform=ax.transAxes,
                fontsize=10,
            )
        fig.text(
            0.021, 0.75 - i * 0.477, NAMES[i], ha="center", va="center", rotation=90, fontsize=11
        )
    fig.savefig(dest / "val_examples.png", dpi=220)
    write_csv(src / "val_examples.csv", selected)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--raw-root", type=Path, default=DATA / "raw")
    args = p.parse_args()
    dest = args.out / "figures"
    dest.mkdir(parents=True, exist_ok=True)
    draw_search(args.out, dest)
    draw_classes(args.out, dest)
    write_csv(args.out / "paired_bootstrap.csv", [interval(args.out, ds) for ds in SIZES])
    examples(args.out, dest, args.raw_root)
