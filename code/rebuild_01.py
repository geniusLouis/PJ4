"""Optional independent baseline inputs. Never writes to the 02/03 feature directories."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from check_project import DATA, PJ2, ROOT, SIZES, SPLITS, check, manifest, read, require
from handoff import save
from threadpoolctl import threadpool_limits

# Import the submitted PJ2 functions unchanged. Their cache paths and train/test
# protocol are not reused for fitting the PJ4 vocabulary.
sys.path.insert(0, str(PJ2.parent))
import classify_bovw as bow
from extract_color import extract_color

SEED = 42
BASE = ROOT / "runs/01/reference"


def extract(ds, raw, workers):
    check(ds, raw)
    rows, names = manifest(ds)
    old = read(PJ2 / f"data_audit/{ds}_split.csv")
    require([r["sample_id"] for r in old] == [r["sample_id"] for r in rows], "PJ2 order")
    folder = BASE / ds
    folder.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    # The old extractor expects train/test only. It computes descriptors per
    # image without fitting. All subsequent indexing is by the PJ4 split.
    bow.RAW = raw
    dense, original, _ = bow.extract_capped(old, ds, SEED, workers)
    counts = np.minimum(original, bow.SIFT_CAP)
    sift_s = perf_counter() - start
    require(
        np.array_equal(dense, dense.astype(np.uint8)), "SIFT cannot be stored losslessly as uint8"
    )
    np.savez_compressed(
        folder / "descriptors.npz",
        descriptors=dense.astype(np.uint8),
        sample_id=[r["sample_id"] for r in rows],
        counts=counts,
        original_counts=original,
    )
    t = perf_counter()
    hsv = np.empty((len(rows), 1024), dtype=np.float32)
    for i, row in enumerate(rows):
        image = cv2.imdecode(np.fromfile(raw / row["path"], np.uint8), cv2.IMREAD_COLOR)
        require(image is not None, row["sample_id"])
        hsv[i] = extract_color(image, (16, 8, 8))
    hsv_s = perf_counter() - t
    index = {s: np.flatnonzero([r["split"] == s for r in rows]) for s in SPLITS}
    train = index["train"]
    t = perf_counter()
    sample = bow.sample_training_descriptors(dense, counts, train, SEED)
    dictionary = bow.fit_dictionary(sample, 256, SEED)
    fit_s = perf_counter() - t
    norm = "l1" if ds == "food101" else "l2"
    np.savez_compressed(
        folder / "dictionary.npz",
        centers=dictionary.cluster_centers_,
        train_ids=[rows[i]["sample_id"] for i in train],
        norm=norm,
        seed=SEED,
    )
    t = perf_counter()
    for split, idx in index.items():
        raw_counts = bow.encode_histograms(dictionary, dense, counts, idx)
        hist = bow.transform_histograms(raw_counts, norm, None)
        for key, x in [("bovw", hist), ("hsv", hsv[idx])]:
            save(
                folder / split / (key + ".npz"),
                ds,
                split,
                [rows[i]["sample_id"] for i in idx],
                [rows[i]["label"] for i in idx],
                names,
                x,
                "feature",
            )
    info = {
        "dataset": ds,
        "source": "PJ2 per-image extraction; PJ4 train-only vocabulary",
        "seed": SEED,
        "workers": workers,
        "cv2": cv2.__version__,
        "bins": [16, 8, 8],
        "cap": bow.SIFT_CAP,
        "used": int(counts.sum()),
        "sampled": len(sample),
        "kmeans": bow.KMEANS_SETTINGS,
        "centers": 256,
        "norm": norm,
        "train_images": len(train),
        "dictionary_sha256": hashlib.sha256((folder / "dictionary.npz").read_bytes()).hexdigest(),
        "manifest_sha256": hashlib.sha256((DATA / f"splits/{ds}.csv").read_bytes()).hexdigest(),
        "sift_seconds": sift_s,
        "hsv_seconds": hsv_s,
        "vocabulary_seconds": fit_s,
        "encode_and_save_seconds": perf_counter() - t,
        "empty_ids": [rows[i]["sample_id"] for i in np.flatnonzero(counts == 0)],
    }
    (folder / "features.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    print(info, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA / "raw")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--dataset", choices=SIZES)
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        for name in [args.dataset] if args.dataset else SIZES:
            extract(name, args.raw_root, args.workers)
