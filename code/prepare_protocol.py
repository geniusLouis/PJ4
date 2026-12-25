"""Chapter 1. Verify frozen PJ4 rows and audit decoded RGB equality across splits."""

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from check_project import (
    DATA,
    PJ2,
    PJ3,
    ROOT,
    SIZES,
    SPLITS,
    check,
    manifest,
    read,
    require,
)
from PIL import Image, ImageOps

OUT = ROOT / "results/01"
RUN = ROOT / "runs/01"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns or rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def pixel_digest(path):
    with Image.open(path) as image:
        rgb = ImageOps.exif_transpose(image).convert("RGB")
        h = hashlib.sha256(f"{rgb.width}x{rgb.height}x3:".encode("ascii"))
        h.update(rgb.tobytes())
        return h.hexdigest()


def audit(ds, raw, workers):
    check(ds, raw)
    rows, classes = manifest(ds)
    labels = f"{ds}_labels.csv"
    for path in [PJ2 / "data_audit" / labels, PJ3 / "data" / labels]:
        require(read(path) == read(DATA / labels), f"{ds}: inconsistent labels")
    ids = {s: {r["sample_id"] for r in rows if r["split"] == s} for s in SPLITS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        require(ids[a].isdisjoint(ids[b]), f"{ds}: {a}/{b} overlap")
    counts = Counter((r["label"], r["split"]) for r in rows)
    table = [
        dict(dataset=ds, label_id=i, label=c, **{s: counts[c, s] for s in SPLITS})
        for i, c in enumerate(classes)
    ]
    groups = defaultdict(list)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = pool.map(pixel_digest, (raw / r["path"] for r in rows))
        for row, digest in zip(rows, hashes, strict=True):
            groups[digest].append(row)
    shared = [
        dict(dataset=ds, pixel_sha256=h, **r)
        for h, group in sorted(groups.items())
        if len({x["split"] for x in group}) > 1
        for r in group
    ]
    meta = {
        "decoded": len(rows),
        "unique_ids": len(rows),
        "unique_paths": len(rows),
        "cross_split_pixel_groups": len({r["pixel_sha256"] for r in shared}),
        "split_counts": {s: len(ids[s]) for s in SPLITS},
        "test_order_matches_pj2": True,
        "labels_match_pj2_pj3": True,
        "split_sha256": sha(DATA / f"splits/{ds}.csv"),
        "labels_sha256": sha(DATA / labels),
    }
    return table, shared, meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA / "raw")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args()
    counts, shared, meta = [], [], {}
    for ds in SIZES:
        table, overlaps, meta[ds] = audit(ds, args.raw_root, args.workers)
        counts.extend(table)
        shared.extend(overlaps)
        print(ds, meta[ds])
    require(
        shared == read(PJ3 / "results/data_audit/pixel_overlaps.csv"),
        "Pixel audit differs from PJ3",
    )
    write_csv(args.out / "class_counts.csv", counts)
    write_csv(
        args.out / "pixel_overlaps.csv",
        shared,
        ["dataset", "pixel_sha256", "sample_id", "split", "path", "label"],
    )
    write_json(args.out / "protocol.json", meta)


if __name__ == "__main__":
    main()
