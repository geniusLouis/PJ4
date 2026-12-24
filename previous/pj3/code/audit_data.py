"""Reproduce Chapter 1: audit manifests, decode all images, and inspect batches."""
import argparse
import csv
import hashlib
import json
import platform
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torchvision
from PIL import Image, ImageDraw, __version__ as pillow_version

from dataset import (
    CROP_RATIO, CROP_SCALE, DATA_DIR, DATASETS, EVAL_RESIZE, FLIP_PROBABILITY,
    IMAGE_SIZE, RGB_MEAN, RGB_STD, SPLITS, build_dataloaders, build_transform,
    load_manifest, open_rgb,
)

REPO = DATA_DIR.parent


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_pj2(dataset, rows, data_dir):
    with (data_dir / f"{dataset}_split.csv").open(encoding="utf-8", newline="") as stream:
        original = list(csv.DictReader(stream))
    test = [row for row in rows if row["split"] == "test"]
    if test != [row for row in original if row["split"] == "test"]:
        raise ValueError(f"{dataset}: official test set or ordering changed")
    restored_train = [dict(row, split="train") for row in rows if row["split"] != "test"]
    if restored_train != [row for row in original if row["split"] == "train"]:
        raise ValueError(f"{dataset}: train and val no longer reconstruct the PJ2 training set")


def audit_pixels(rows, raw_root):
    """Record decoded short sides and exactly matching RGB images across splits."""
    digests = defaultdict(list)
    short_sides = defaultdict(list)
    for row in rows:
        path = raw_root / row["path"]
        try:
            image = open_rgb(path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Failed to decode {row['sample_id']} at {path}") from exc
        width, height = image.size
        short_sides[row["split"]].append(min(width, height))
        digest = hashlib.sha256(f"{width}x{height}x3:".encode("ascii"))
        digest.update(image.tobytes())
        digests[digest.hexdigest()].append(row)
    overlaps = [
        {"pixel_sha256": digest, **row}
        for digest, matches in sorted(digests.items())
        if len({match["split"] for match in matches}) > 1
        for row in matches
    ]
    return short_sides, overlaps


def audit_batches(dataset, raw_root, data_dir, batch_size, seed):
    torch.manual_seed(seed)
    loaders, classes = build_dataloaders(
        dataset, raw_root=raw_root, data_dir=data_dir, batch_size=batch_size, seed=seed,
    )
    checks = {}
    for split, loader in loaders.items():
        images, targets, sample_ids = next(iter(loader))
        expected_batch = min(batch_size, len(loader.dataset))
        if (images.shape != (expected_batch, 3, IMAGE_SIZE, IMAGE_SIZE)
                or images.dtype != torch.float32 or targets.dtype != torch.int64
                or targets.shape != (expected_batch,)
                or not torch.isfinite(images).all() or len(set(sample_ids)) != expected_batch):
            raise ValueError(f"{dataset}/{split}: invalid first batch")
        rows = loader.dataset.rows
        expected_labels = {row["sample_id"]: loader.dataset.class_to_idx[row["label"]] for row in rows}
        if targets.tolist() != [expected_labels[sample_id] for sample_id in sample_ids]:
            raise ValueError(f"{dataset}/{split}: class IDs do not match sampled IDs")
        if split != "train" and list(sample_ids) != [row["sample_id"] for row in rows[:expected_batch]]:
            raise ValueError(f"{dataset}/{split}: evaluation order changed")
        first, target, sample_id = loader.dataset[0]
        repeat, _, _ = loader.dataset[0]
        if split != "train" and not torch.equal(first, repeat):
            raise ValueError(f"{dataset}/{split}: repeated evaluation transform changed")
        checks[split] = {
            "first_batch_shape": list(images.shape),
            "image_dtype": str(images.dtype), "label_dtype": str(targets.dtype),
            "loader_batches": len(loader),
            "first_batch_labels_match_manifest": True,
            "manifest_order_preserved": split != "train",
            "repeat_first_sample_identical": torch.equal(first, repeat),
            "first_manifest_sample": sample_id, "first_manifest_label_id": target,
        }
    return checks, classes


def display_rgb(tensor):
    mean = tensor.new_tensor(RGB_MEAN).view(3, 1, 1)
    std = tensor.new_tensor(RGB_STD).view(3, 1, 1)
    return (tensor * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()


def plot_transforms(path, seed):
    # A synthetic asymmetric image shows the transforms without mirroring course photos.
    original = Image.new("RGB", (360, 260), "#f4e5cb")
    draw = ImageDraw.Draw(original)
    draw.rectangle((0, 0, 72, 259), fill="#275064")
    draw.rectangle((282, 0, 359, 259), fill="#ba5940")
    draw.polygon([(130, 80), (242, 130), (130, 180)], fill="#244a36")
    draw.ellipse((84, 34, 119, 69), fill="#535c95")
    train = build_transform("train")
    evaluate = build_transform("val")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        first = train(original)
        second = train(original)
    if torch.equal(first, second) or not torch.equal(evaluate(original), build_transform("test")(original)):
        raise ValueError("Synthetic transform check did not show the expected behavior")
    panels = (original, display_rgb(evaluate(original)), display_rgb(first), display_rgb(second))
    fig, axes = plt.subplots(1, 4, figsize=(8.0, 2.25), layout="constrained")
    for ax, panel, title in zip(axes, panels,
                               ("Synthetic input", "Validation / test", "Train draw 1", "Train draw 2"),
                               strict=True):
        ax.imshow(panel)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.savefig(path, dpi=180)
    plt.close(fig)


def plot_samples(directory, dataset, rows, classes, raw_root):
    train = {}
    for row in rows:
        if row["split"] == "train":
            train.setdefault(row["label"], row)
    ncols = min(5, len(classes))
    nrows = (len(classes) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(2.2 * ncols, 2.5 * nrows),
                             squeeze=False, layout="constrained")
    transform = build_transform("val")
    for ax in axes.flat:
        ax.axis("off")
    for ax, label in zip(axes.flat, classes):
        ax.imshow(display_rgb(transform(open_rgb(raw_root / train[label]["path"]))))
        ax.set_title(label.replace("_", " "), fontsize=10)
    fig.savefig(directory / f"{dataset}_samples.png", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA_DIR / "raw")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--output", type=Path, default=REPO / "results" / "data_audit")
    parser.add_argument("--preview-dir", type=Path,
                        help="Optional local directory for course image previews")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    torch.set_num_threads(1)
    count_rows, overlap_rows = [], []
    summary = {
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "pillow": pillow_version,
            "system": platform.system(), "architecture": platform.machine(),
        },
        "batch_size": args.batch_size, "loader_seed": args.seed, "num_workers": 0,
        "transform": {
            "output_size": IMAGE_SIZE, "eval_resize_short_side": EVAL_RESIZE,
            "train_crop_area_fraction": CROP_SCALE, "train_crop_aspect_ratio": CROP_RATIO,
            "train_horizontal_flip_probability": FLIP_PROBABILITY, "mean": RGB_MEAN, "std": RGB_STD,
        },
        "datasets": {},
    }
    if args.preview_dir is not None:
        args.preview_dir.mkdir(parents=True, exist_ok=True)
    for dataset in DATASETS:
        rows, classes = load_manifest(dataset, args.data_dir)
        verify_pj2(dataset, rows, args.data_dir)
        sizes, overlaps = audit_pixels(rows, args.raw_root)
        batches, _ = audit_batches(dataset, args.raw_root, args.data_dir, args.batch_size, args.seed)
        counts = Counter((row["split"], row["label"]) for row in rows)
        count_rows.extend(
            dict(dataset=dataset, label_id=i, label=label, **{s: counts[s, label] for s in SPLITS})
            for i, label in enumerate(classes)
        )
        overlap_rows.extend(dict(dataset=dataset, **row) for row in overlaps)
        summary["datasets"][dataset] = {
            "classes": list(classes), "official_test_rows_match_pj2": True,
            "train_val_union_matches_pj2": True, "decoded_images": len(rows),
            "cross_split_pixel_duplicate_groups": len({row["pixel_sha256"] for row in overlaps}),
            "splits": {
                split: dict(count=len(sizes[split]), short_side_min=min(sizes[split]),
                            short_side_median=median(sizes[split]), short_side_max=max(sizes[split]),
                            **batches[split])
                for split in SPLITS
            },
        }
        if args.preview_dir is not None:
            plot_samples(args.preview_dir, dataset, rows, classes, args.raw_root)
        print(f"{dataset}: verified {len(rows):,} decoded images", flush=True)

    args.output.mkdir(parents=True, exist_ok=True)
    write_csv(args.output / "class_counts.csv", ["dataset", "label_id", "label", *SPLITS], count_rows)
    write_csv(args.output / "pixel_overlaps.csv",
              ["dataset", "pixel_sha256", "sample_id", "split", "path", "label"], overlap_rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_transforms(args.output / "transform_demo.png", args.seed)


if __name__ == "__main__":
    main()
