"""Validate PJ4 histogram inputs or reconstruct the compact margin handoff."""

import argparse
from pathlib import Path

import handoff
import numpy as np
from check_project import ROOT, SIZES, read, require
from prepare_protocol import OUT, sha

FEATURES = {"hsv": 1024, "bovw": 256}


def check_histogram(x, ds, method):
    require(x.ndim == 2 and x.shape[1] == FEATURES[method], f"{ds}/{method}: width")
    require(
        x.dtype == np.float32 and np.isfinite(x).all() and (x >= 0).all(),
        f"{ds}/{method}: expected finite nonnegative float32",
    )
    norm = 2 if method == "bovw" and ds == "imagenette" else 1
    lengths = np.linalg.norm(x, ord=norm, axis=1)
    zeros = lengths == 0
    require(method == "bovw" or not zeros.any(), "empty HSV")
    require(
        np.allclose(lengths[~zeros], 1, rtol=1e-5, atol=1e-6),
        f"{ds}/{method}: invalid L{norm} normalization",
    )
    return int(zeros.sum())


def feature(root, ds, split, method):
    path = root / ds / split / f"{method}.npz"
    x = handoff.load(path, ds, split, "feature")
    empty = check_histogram(x, ds, method)
    return x, {
        "dataset": ds,
        "split": split,
        "method": method,
        "n": len(x),
        "width": x.shape[1],
        "zero_rows": empty,
        "sha256": sha(path),
    }


def restore(results, dest, ds, split, method):
    """Round trip float32 columns from the small CSV; never overwrite other scores."""
    ids, truth, names = handoff.expected(ds, split)
    rows = read(results / ds / split / f"{method}_margins.csv")
    require(list(rows[0]) == ["sample_id", "y_true", *names], "margin columns")
    require([(r["sample_id"], r["y_true"]) for r in rows] == list(zip(ids, truth)), "margin IDs")
    x = np.array([[r[c] for c in names] for r in rows], dtype=np.float32)
    handoff.validate(x, "margin", len(ids), len(names))
    pred = read(results / ds / split / f"{method}_predictions.csv")
    require(
        [(r["sample_id"], r["y_true"], r["y_pred"]) for r in pred]
        == list(zip(ids, truth, np.array(names)[x.argmax(axis=1)])),
        "restored predictions",
    )
    path = dest / ds / split / f"{method}_scores.npz"
    if not path.exists():
        handoff.save(path, ds, split, ids, truth, names, x, "margin")
    require(np.array_equal(x, handoff.load(path, ds, split, "margin")), f"Conflicting file: {path}")
    print(ds, split, method, "verified scores", x.shape)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT / "artifacts")
    p.add_argument("--results", type=Path, default=OUT)
    p.add_argument(
        "--restore", choices=["val", "test"], help="Restore one split of baseline scores"
    )
    p.add_argument("--include-test", action="store_true")
    args = p.parse_args()
    for ds in SIZES:
        for method in FEATURES:
            if args.restore:
                restore(args.results, args.root, ds, args.restore, method)
            else:
                for split in ("train", "val", "test") if args.include_test else ("train", "val"):
                    print(feature(args.root, ds, split, method)[1])


if __name__ == "__main__":
    main()
