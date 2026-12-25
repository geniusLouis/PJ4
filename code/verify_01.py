"""Audit the local reference build and compare new 02/03 inputs without retraining."""

import argparse
from pathlib import Path

import numpy as np
from check_inputs import FEATURES, feature
from check_project import PJ2, SIZES, SPLITS, manifest, read, require
from prepare_protocol import OUT, RUN, write_csv
from train_baselines import target


def sift_counts(root, ds):
    history = read(PJ2 / f"sift/{ds}_keypoints.csv")
    original = np.array([int(r["keypoints"]) for r in history])
    with np.load(root / ds / "descriptors.npz", allow_pickle=False) as z:
        require(list(z["sample_id"]) == [r["sample_id"] for r in history], "SIFT order")
        counts = z["original_counts"]
        require(np.array_equal(z["counts"], np.minimum(counts, 128)), "descriptor cap")
    with np.load(root / ds / "dictionary.npz", allow_pickle=False) as z:
        train_ids = [r["sample_id"] for r in manifest(ds)[0] if r["split"] == "train"]
        require(
            list(z["train_ids"]) == train_ids and z["centers"].shape == (256, 128),
            "dictionary train-ID or shape mismatch",
        )
    return {
        "dataset": ds,
        "n": len(original),
        "previous": int(original.sum()),
        "current": int(counts.sum()),
        "changed": int((original != counts).sum()),
        "max_difference": int(abs(original - counts).max()),
        "changed_after_cap": int((np.minimum(original, 128) != np.minimum(counts, 128)).sum()),
    }


def verify(ds, method, args):
    inputs = read(args.out / "val_inputs.csv") + read(args.out / "test_inputs.csv")
    with np.load(args.models / ds / (method + ".npz"), allow_pickle=False) as params:
        for split in SPLITS:
            x, info = feature(args.reference, ds, split, method)
            require(
                any(
                    info["sha256"] == r["sha256"]
                    and (r["dataset"], r["split"], r["method"]) == (ds, split, method)
                    for r in inputs
                ),
                "reference input changed",
            )
            if args.compare is not None:
                new, _ = feature(args.compare, ds, split, method)
                require(
                    np.array_equal(x, new), f"{ds}/{split}/{method} differs; refit before using"
                )
            if split == "train":
                continue
            # Independent matrix multiplication, without the estimator's predict routine.
            ids, truth, names, _ = target(ds, split)
            require(list(params["classes"]) == names, "model classes")
            margins = (x @ params["weights"].T + params["bias"]).astype(np.float32)
            rows = read(args.out / ds / split / f"{method}_margins.csv")
            require(
                [(r["sample_id"], r["y_true"]) for r in rows] == list(zip(ids, truth)), "margin IDs"
            )
            saved = np.array([[r[c] for c in names] for r in rows], dtype=np.float32)
            np.testing.assert_allclose(margins, saved, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(margins.argmax(1), saved.argmax(1))
            print(ds, split, method, len(saved), "rows OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, default=RUN / "reference")
    p.add_argument("--models", type=Path, default=RUN / "models")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--compare", type=Path, help="Directory with all 12 matrices from chapters 2/3")
    args = p.parse_args()
    audits = []
    for dataset in SIZES:
        audits.append(sift_counts(args.reference, dataset))
        for key in FEATURES:
            verify(dataset, key, args)
    write_csv(args.out / "sift_comparison.csv", audits)
