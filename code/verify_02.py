"""Verify the published comparisons, restore margins and audit a full feature bundle."""

import argparse
import hashlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import handoff
import numpy as np
import train_baselines as tb
from check_inputs import restore
from check_project import ROOT, SIZES, read, require
from early_fusion import CONTROLS, EXTRAS, SCHEMES, baseline, design, fuse, inputs
from extract_hsv import BASELINE, OUT, WORK, describe
from prepare_protocol import write_csv


def verify_design():
    # A permutation of quadrants preserves the global histogram, but changes the grid.
    image = np.zeros((6, 8, 3), dtype=np.uint8)
    image[:3, :4, 2] = 255
    h, g = describe(image)
    v, t = describe(image[::-1])
    np.testing.assert_array_equal(h, v)
    require(not np.array_equal(g, t), "spatial control")
    odd, grid = describe(image[:-1, :-1])
    np.testing.assert_allclose(odd.sum(), 1)
    np.testing.assert_allclose(grid.sum(), 1)
    color = np.stack([h, odd])
    bow = np.zeros((2, 256), dtype=np.float32)
    bow[1, 0] = 1
    for scheme, alpha in SCHEMES.items():
        x = fuse(color, bow, scheme)
        require(
            x.shape == (2, 1280) and np.isfinite(x).all() and not x[0, 1024:].any(),
            "zero row",
        )
        if scheme == "direct":
            np.testing.assert_array_equal(x[:, :1024], color)
        else:
            weight = 1.0 if alpha is None else alpha
            np.testing.assert_allclose((x[:, :1024] ** 2).sum(1), weight, atol=1e-6)
            np.testing.assert_allclose(
                (x[1, 1024:] ** 2).sum(), 1 if alpha is None else 1 - alpha
            )


def verify_selection(out, ds, models):
    rows = [r for r in read(out / "early_search.csv") if r["dataset"] == ds]
    require(len(rows) == 26, "incomplete search")
    main = [r for r in rows if r["method"] in SCHEMES]
    best = max(main, key=lambda r: (float(r["macro_f1"]), -float(r["C"])))
    require(
        [r for r in rows if r["selected_early"] == "1"] == [best], "early selection"
    )
    require(best["scheme"] == models["early"]["scheme"], "frozen scheme")
    for name in (*SCHEMES, *CONTROLS, *EXTRAS):
        group = [r for r in rows if r["method"] == name]
        expected = [float(best["C"])] if name in EXTRAS else list(tb.C_VALUES)
        require([float(r["C"]) for r in group] == expected, "C grid")
        choice = max(group, key=lambda r: float(r["macro_f1"]))
        require([r for r in group if r["best_C"] == "1"] == [choice], "best C")
        if name in models:
            require(models[name]["C"] == float(choice["C"]), "control C")
    require(float(best["C"]) == models["early"]["C"], "frozen C")


def verify_scores(args, ds, split, dest):
    ids, truth, names, y = tb.target(ds, split)
    restore(args.out, dest, ds, split, "early")
    path = dest / ds / split / "early_scores.npz"
    scores = handoff.load(path, ds, split, "margin")
    pred = scores.argmax(1)
    stats, cm, f1 = tb.metrics(y, pred, len(names))
    summary = next(
        r
        for r in read(args.out / f"{split}_metrics.csv")
        if r["dataset"] == ds and r["method"] == "early"
    )
    for key, value in stats.items():
        np.testing.assert_allclose(float(summary[key]), value)
    rows = read(args.out / ds / split / "early_confusion.csv")
    require([r["actual"] for r in rows] == names, "confusion row order")
    np.testing.assert_array_equal(cm, [[int(r[c]) for c in names] for r in rows])
    classes = [
        r
        for r in read(args.out / f"{split}_class_comparison.csv")
        if r["dataset"] == ds
    ]
    require([r["label"] for r in classes] == names, "class names")
    np.testing.assert_allclose(f1, [float(r["early"]) for r in classes])
    for key in ("hsv", "bovw"):
        p = baseline(ds, split, key, ids, truth, names)
        a, b = p == y, pred == y
        row = next(
            r
            for r in read(args.out / f"{split}_changes.csv")
            if r["dataset"] == ds and r["baseline"] == key
        )
        require(
            int(row["fixed"]) == int((~a & b).sum())
            and int(row["lost"]) == int((a & ~b).sum()),
            "pairing",
        )
    return scores


def verify_bundle(args, ds, split, config, scores):
    args.bovw_root = args.inputs
    data = inputs(args, ds, split)
    if split == "test":
        hashes = next(
            r for r in read(args.out / "test_inputs.csv") if r["dataset"] == ds
        )
    else:
        hashes = config["inputs"][split]
    require(all(hashes[k] == v for k, v in data[2].items()), "feature checksums")
    if split == "train":
        return
    _, _, names, truth = tb.target(ds, split)
    records = {
        r["method"]: r
        for r in read(args.out / f"{split}_metrics.csv")
        if r["dataset"] == ds
    }
    for name, info in config["models"].items():
        x = design(data, name, info["scheme"])
        model = tb.frozen(args.models / ds / (name + ".npz"), info, names)
        s = (x @ model.coef_.T + model.intercept_).astype(np.float32)
        if name == "early":
            np.testing.assert_allclose(s, scores, atol=1e-6, rtol=1e-6)
            np.testing.assert_array_equal(s.argmax(1), scores.argmax(1))
        stats = tb.metrics(truth, s.argmax(1), len(names))[0]
        np.testing.assert_allclose(stats["macro_f1"], float(records[name]["macro_f1"]))
        require(stats["correct"] == int(records[name]["correct"]), "correct count")
    if split == "val":
        return
    h, b = data[0]["hsv"], data[1]
    return {
        "dataset": ds,
        "split": split,
        "hsv_median_l2": np.median(np.linalg.norm(h, axis=1)),
        "bovw_median_l2": np.median(np.linalg.norm(b, axis=1)),
        "hsv_bytes": h.nbytes,
        "bovw_bytes": b.nbytes,
        "grid_bytes": data[0]["grid"].nbytes,
        "fused_bytes": h.nbytes + b.nbytes,
    }


def compare_handoff(args):
    """Hold the Chapter 1 classifier fixed and change only the validation HSV."""
    reference = json.loads((BASELINE / "selection.json").read_text(encoding="utf-8"))
    checks = read(args.out / "hsv_comparison.csv")
    rows = []
    with ZipFile(args.handoff) as z:
        for ds in SIZES:
            ids, truth, names, y = tb.target(ds, "val")
            data = z.read(f"artifacts/{ds}/val/hsv.npz")
            item = next(r for r in checks if r["dataset"] == ds and r["split"] == "val")
            x = handoff.load(io.BytesIO(data), ds, "val", "feature")
            require(
                hashlib.sha256(data).hexdigest() == item["handoff_sha256"],
                "handoff checksum",
            )
            meta = reference["models"][ds + "/hsv"]
            model = tb.frozen(args.baseline_models / ds / "hsv.npz", meta, names)
            original = baseline(ds, "val", "hsv", ids, truth, names)
            new = tb.scores(model, x, len(names)).argmax(1)
            rows.append(
                {
                    "dataset": ds,
                    "split": "val",
                    "n": len(y),
                    "C": model.C,
                    "original_correct": int((original == y).sum()),
                    "handoff_correct": int((new == y).sum()),
                    "different_predictions": int((original != new).sum()),
                }
            )
    write_csv(args.out / "handoff_predictions.csv", rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument(
        "--restore", choices=["val", "test"], help="Restore one split to --root"
    )
    p.add_argument("--root", type=Path, default=ROOT / "artifacts")
    p.add_argument(
        "--inputs", type=Path, help="Check all frozen features and model outputs"
    )
    p.add_argument("--models", type=Path, default=WORK / "models")
    p.add_argument("--handoff", type=Path, help="Optional first 02 train/val zip")
    p.add_argument("--baseline-models", type=Path, default=ROOT / "runs/01/models")
    p.add_argument(
        "--audit", type=Path, help="Write feature norms and storage statistics"
    )
    args = p.parse_args()
    verify_design()
    if args.handoff:
        compare_handoff(args)
    configs = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))[
        "datasets"
    ]
    stats = []
    with TemporaryDirectory() as tmp:
        for ds in SIZES:
            config = configs[ds]
            verify_selection(args.out, ds, config["models"])
            if args.inputs:
                verify_bundle(args, ds, "train", config, None)
            for split in [args.restore] if args.restore else ["val", "test"]:
                scores = verify_scores(
                    args, ds, split, args.root if args.restore else Path(tmp)
                )
                if args.inputs:
                    result = verify_bundle(args, ds, split, config, scores)
                    if result:
                        stats.append(result)
    if args.audit:
        require(bool(stats), "--audit requires --inputs and test data")
        write_csv(args.audit, stats)
    print("Chapter 2 checks passed")


if __name__ == "__main__":
    main()
