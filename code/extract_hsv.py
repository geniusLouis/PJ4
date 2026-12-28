"""Extract the full-frame HSV baseline and a spatial control for PJ4 Chapter 2."""

import argparse
import hashlib
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import cv2
import handoff
import numpy as np
from check_inputs import check_histogram
from check_project import DATA, ROOT, SIZES, check, manifest, require
from prepare_protocol import sha, write_csv

BINS = (16, 8, 8)
COARSE = (8, 8, 8)
RANGES = (0, 180, 0, 256, 0, 256)
WORK = ROOT / "runs/02"
OUT = ROOT / "results/02"
BASELINE = ROOT / "results/01"


def histogram(hsv, bins):
    return cv2.calcHist([hsv], [0, 1, 2], None, bins, RANGES).ravel()


def describe(bgr):
    """Divide by total pixels, including unequal quadrants when a side is odd."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, w = hsv.shape[:2]
    require(min(h, w) >= 2, "image too small for 2x2 grid")
    full = histogram(hsv, BINS)
    coarse = histogram(hsv, COARSE)
    grid = np.stack(
        [
            histogram(hsv[top:bottom, left:right], COARSE)
            for top, bottom in ((0, h // 2), (h // 2, h))
            for left, right in ((0, w // 2), (w // 2, w))
        ]
    )
    # Exact count checks isolate the effect of position from a change of bins.
    require(full.sum() == h * w and np.array_equal(grid.sum(0), coarse), "pixel count")
    require(np.array_equal(full.reshape(8, 2, -1).sum(1).ravel(), coarse), "H pooling")
    return full / full.sum(), grid.ravel() / grid.sum()


def grid_check(x):
    require(x.ndim == 2 and x.shape[1] == 2048 and x.dtype == np.float32, "grid shape")
    require(np.isfinite(x).all() and (x >= 0).all(), "invalid grid")
    require(np.allclose(x.sum(1), 1, atol=1e-6, rtol=0), "grid L1")
    require((x.reshape(-1, 4, 512).sum(2) > 0).all(), "empty quadrant")


def audit_archive(path, saved, splits, out):
    """Compare the first team handoff to the frozen inputs without modifying either."""
    import csv

    comparisons = []
    with ZipFile(path) as z:
        rows = list(
            csv.DictReader(io.StringIO(z.read("hsv_sha256.csv").decode("utf-8-sig")))
        )
        require(
            len(rows) == 4
            and {(r["dataset"], r["split"]) for r in rows}
            == {(ds, split) for ds in SIZES for split in ("train", "val")},
            "handoff rows",
        )
        for r in rows:
            ds, split = r["dataset"], r["split"]
            if split not in splits:
                continue
            b = z.read(f"artifacts/{ds}/{split}/hsv.npz")
            require(
                hashlib.sha256(b).hexdigest() == r["sha256"], "handoff file checksum"
            )
            x = handoff.load(io.BytesIO(b), ds, split, "feature")
            check_histogram(x, ds, "hsv")
            digest = hashlib.sha256(x.astype("<f4").tobytes()).hexdigest()
            require(digest == r["matrix_sha256"], "handoff matrix checksum")
            original = handoff.load(
                saved / ds / split / "hsv.npz", ds, split, "feature"
            )
            delta = np.abs(x - original)
            comparisons.append(
                {
                    "dataset": ds,
                    "split": split,
                    "n": len(x),
                    "changed": int(np.any(delta != 0, axis=1).sum()),
                    "max_abs": float(delta.max()),
                    "mean_l1": float(delta.sum(axis=1).mean()),
                    "handoff_sha256": r["sha256"],
                    "handoff_matrix_sha256": digest,
                    "reference_sha256": sha(saved / ds / split / "hsv.npz"),
                }
            )
    if comparisons:
        write_csv(out / "hsv_comparison.csv", comparisons)


def extract(ds, split, args):
    rows = [r for r in manifest(ds)[0] if r["split"] == split]
    ids, labels, names = handoff.expected(ds, split)

    def process(row):
        image = cv2.imdecode(
            np.fromfile(args.raw_root / row["path"], np.uint8), cv2.IMREAD_COLOR
        )
        require(image is not None, row["sample_id"])
        return describe(image)

    start = perf_counter()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        full, grid = map(np.stack, zip(*pool.map(process, rows)))
    seconds = perf_counter() - start
    check_histogram(full, ds, "hsv")
    grid_check(grid)
    if args.reference:
        reference = handoff.load(
            args.reference / ds / split / "hsv.npz", ds, split, "feature"
        )
        require(
            np.array_equal(reference, full), f"{ds}/{split}: HSV differs from Chapter 1"
        )
    folder = args.root / ds / split
    for name, values in [("hsv", full), ("hsv_grid", grid)]:
        path = folder / (name + ".npz")
        if not path.exists():
            handoff.save(path, ds, split, ids, labels, names, values, "feature")
        require(
            np.array_equal(handoff.load(path, ds, split, "feature"), values),
            f"Conflicting output: {path}",
        )
    print(ds, split, len(rows), f"{seconds:.2f}s", flush=True)
    return {
        "dataset": ds,
        "split": split,
        "n": len(rows),
        "workers": args.workers,
        "seconds": seconds,
        "cv2": cv2.__version__,
        "full_sha256": sha(folder / "hsv.npz"),
        "grid_sha256": sha(folder / "hsv_grid.npz"),
        "max_l1_error": float(np.abs(full.sum(1) - 1).max()),
        "grid_max_l1_error": float(np.abs(grid.sum(1) - 1).max()),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw-root", type=Path, default=DATA / "raw")
    p.add_argument("--root", type=Path, default=ROOT / "artifacts")
    p.add_argument(
        "--reference", type=Path, help="Check equality with Chapter 1 inputs"
    )
    p.add_argument(
        "--handoff", type=Path, help="Optional original 02 HSV train/val zip"
    )
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--stage", choices=["val", "test"], default="val")
    p.add_argument("--out", type=Path, default=WORK / "results")
    args = p.parse_args()
    splits = ("train", "val") if args.stage == "val" else ("test",)
    cv2.setNumThreads(1)
    results = []
    for ds in SIZES:
        check(ds, args.raw_root)
        for split in splits:
            results.append(extract(ds, split, args))
    write_csv(args.out / f"hsv_{args.stage}.csv", results)
    if args.handoff:
        audit_archive(args.handoff, args.root, splits, args.out)


if __name__ == "__main__":
    main()
