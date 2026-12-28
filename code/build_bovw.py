"""Chapter 3: extract capped SIFT once, then compare two train-only vocabularies."""
import argparse
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import sklearn
from threadpoolctl import threadpool_limits

import handoff
from check_project import DATA, PJ2, ROOT, SIZES, SPLITS, check, manifest, read, require
from prepare_protocol import sha, write_csv, write_json
from train_baselines import SETTINGS, export_model, select, target

sys.path.insert(0, str(PJ2.parent))
import classify_bovw as bow

SEED = 42


def extract(ds, raw, folder, workers):
    check(ds, raw)
    rows, _ = manifest(ds)
    # PJ2 only understands train/test. This call fits nothing; the PJ4 split
    # is applied before sampling any descriptors for the dictionary.
    old = read(PJ2 / f"data_audit/{ds}_split.csv")
    bow.RAW = raw
    start = perf_counter()
    dense, original, _ = bow.extract_capped(old, ds, SEED, workers)
    duration = perf_counter() - start
    counts = np.minimum(original, bow.SIFT_CAP)
    packed = dense.astype(np.uint8)
    require(np.array_equal(packed, dense), "lossy SIFT compression")
    ids = [r["sample_id"] for r in rows]
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "descriptors.npz"
    np.savez_compressed(path, descriptors=packed, sample_id=ids, counts=counts,
                        original_counts=original, split=[r["split"] for r in rows])
    info = dict(dataset=ds, seed=SEED, cap=bow.SIFT_CAP, workers=workers,
                opencv=cv2.__version__, sift_seconds=duration, used=int(counts.sum()),
                empty_ids=[ids[i] for i in np.flatnonzero(counts == 0)],
                manifest_sha256=sha(DATA / f"splits/{ds}.csv"), descriptors_sha256=sha(path))
    write_json(folder / "extraction.json", info)
    print(info, flush=True)


def compare(ds, args):
    folder = args.work / ds
    rows, names = manifest(ds)
    ids = [r["sample_id"] for r in rows]
    info = json.loads((folder / "extraction.json").read_text(encoding="utf-8"))
    digest = sha(DATA / f"splits/{ds}.csv")
    require(info["manifest_sha256"] == digest and info["seed"] == SEED, "stale SIFT cache")
    require(sha(folder / "descriptors.npz") == info["descriptors_sha256"], "SIFT checksum")
    with np.load(folder / "descriptors.npz", allow_pickle=False) as z:
        require(z["sample_id"].tolist() == ids, "descriptor order")
        counts, dense = z["counts"], z["descriptors"].astype(np.float32)
        require(np.array_equal(counts, np.minimum(z["original_counts"], bow.SIFT_CAP)), "cap")
        require(dense.shape == (len(ids), bow.SIFT_CAP, 128) and (counts >= 0).all(), "shape")
    idx = {s: np.flatnonzero([r["split"] == s for r in rows]) for s in SPLITS}
    train = idx["train"]
    norm = "l1" if ds == "food101" else "l2"
    train_ids = [ids[i] for i in train]
    sample = bow.sample_training_descriptors(dense, counts, train, SEED)
    ref = ROOT / "runs/01/reference" / ds
    config = json.loads((ref / "features.json").read_text(encoding="utf-8"))
    require(config["dictionary_sha256"] == sha(ref / "dictionary.npz"), "reference checksum")
    require(config["manifest_sha256"] == digest, "reference split")
    with np.load(ref / "dictionary.npz", allow_pickle=False) as z:
        require(z["train_ids"].tolist() == train_ids and z["norm"].item() == norm, "reference")
        centers = z["centers"]
        require(centers.shape == (256, 128) and np.isfinite(centers).all(), "centers")
    info.update(norm=norm, kmeans=bow.KMEANS_SETTINGS, sampled=len(sample),
                reference_sha256=config["dictionary_sha256"], classifier=SETTINGS,
                split_counts={s: int(counts[ix].sum()) for s, ix in idx.items()})
    trials, outputs = [], []
    for k in (128, 256):
        start = perf_counter()
        dictionary = bow.fit_dictionary(sample, k, SEED)
        fit = perf_counter() - start
        dpath = folder / f"dictionary_k{k}.npz"
        np.savez_compressed(dpath, centers=dictionary.cluster_centers_, train_ids=train_ids,
                            seed=SEED, norm=norm)
        if k == 256:
            info["same_centers_as_01"] = np.array_equal(centers, dictionary.cluster_centers_)
        features, timings = {}, {}
        for split in ("train", "val"):
            ix = idx[split]
            start = perf_counter()
            hist = bow.encode_histograms(dictionary, dense, counts, ix)
            x = bow.transform_histograms(hist, norm, None)
            timings[split] = perf_counter() - start
            require(np.array_equal(np.all(x == 0, axis=1), counts[ix] == 0), "empty image")
            path = args.artifacts / ds / split / f"bovw_k{k}.npz"
            handoff.save(path, ds, split, [ids[i] for i in ix], [rows[i]["label"] for i in ix],
                         names, x, "feature")
            features[split] = handoff.load(path, ds, split, "feature")
            require(np.array_equal(x, features[split]), "feature round trip")
            outputs.append(dict(dataset=ds, split=split, file=path.name, n=len(ix), width=k,
                                empty=int((counts[ix] == 0).sum()), sha256=sha(path)))
            if k == 256:
                reference = handoff.load(path.with_name("bovw.npz"), ds, split, "feature")
                info[f"{split}_rows_different_from_01"] = int(np.any(x != reference, axis=1).sum())
        model, grid = select(features["train"], target(ds, "train")[-1],
                             features["val"], target(ds, "val")[-1], len(names))
        mpath = folder / f"model_k{k}.npz"
        export_model(mpath, model, names)
        info[f"k{k}"] = dict(dictionary_sha256=sha(dpath), C=model.C, model_sha256=sha(mpath))
        trials.extend(dict(dataset=ds, split="val", K=k, norm=norm, **row,
                           dictionary_seconds=fit, train_encode_seconds=timings["train"],
                           val_encode_seconds=timings["val"]) for row in grid)
        print(ds, k, next(r for r in grid if r["selected"]), flush=True)
    write_json(args.out / ds / "bovw_config.json", info)
    return trials, outputs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA / "raw")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--work", type=Path, default=ROOT / "runs/03")
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/03")
    parser.add_argument("--extract", action="store_true", help="Recompute and cache SIFT only")
    args = parser.parse_args()
    if args.extract:
        for ds in SIZES:
            extract(ds, args.raw_root, args.work / ds, args.workers)
        return
    trials, outputs = [], []
    with threadpool_limits(limits=1):
        for ds in SIZES:
            grid, files = compare(ds, args)
            trials.extend(grid)
            outputs.extend(files)
    write_csv(args.out / "bovw_search.csv", trials)
    write_csv(args.out / "bovw_files.csv", outputs)
    write_json(args.out / "environment.json", dict(python=platform.python_version(),
               os=platform.system(), cpu=platform.processor(), numpy=np.__version__,
               sklearn=sklearn.__version__, opencv=cv2.__version__, threads_per_fit=1))


if __name__ == "__main__":
    main()
