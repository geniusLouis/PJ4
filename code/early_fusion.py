"""Train early fusion and spatial controls on the fixed PJ4 splits."""

import argparse
import json
import platform
import time
import warnings
from pathlib import Path

import handoff
import numpy as np
import sklearn
import train_baselines as tb
from check_inputs import feature
from check_project import DATA, ROOT, SIZES, read, require
from extract_hsv import BASELINE, WORK, grid_check
from prepare_protocol import sha, write_csv, write_json
from sklearn.exceptions import ConvergenceWarning
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

SCHEMES = {"direct": None, "unit": None, "a25": 0.25, "a50": 0.5, "a75": 0.75}
CONTROLS = ("coarse", "repeated", "grid")
EXTRAS = ("coarse_fused", "grid_fused")


def unit(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return np.divide(x, lengths, out=np.zeros_like(x), where=lengths != 0)


def fuse(h, b, scheme):
    require(scheme in SCHEMES and len(h) == len(b), "fusion inputs")
    if scheme != "direct":
        h, b = unit(h), unit(b)
        alpha = SCHEMES[scheme]
        if alpha is not None:
            h = h * np.float32(np.sqrt(alpha))
            b = b * np.float32(np.sqrt(1 - alpha))
    return np.concatenate((h, b), axis=1)


def colors(h, grid):
    # Check the count identity up to the rounding of stored float32 fractions.
    coarse = h.reshape(len(h), 8, 2, 64).sum(2).reshape(len(h), -1)
    require(
        np.allclose(grid.reshape(len(h), 4, 512).sum(1), coarse, atol=1e-7, rtol=1e-6),
        "grid does not pool to HSV",
    )
    return {
        "hsv": h,
        "coarse": coarse,
        "repeated": np.tile(coarse, (1, 4)) / 4,
        "grid": grid,
    }


def inputs(args, ds, split):
    chapter = read(
        BASELINE / ("test_inputs.csv" if split == "test" else "val_inputs.csv")
    )
    digests = {}
    matrices = {}
    for key in ("hsv", "bovw"):
        root = args.bovw_root if key == "bovw" else args.inputs
        x, info = feature(root, ds, split, key)
        expected = next(
            r
            for r in chapter
            if (r["dataset"], r["split"], r["method"]) == (ds, split, key)
        )
        require(
            info["sha256"] == expected["sha256"],
            f"{ds}/{split}/{key}: use the Chapter 1 input",
        )
        digests[key], matrices[key] = info["sha256"], x
    path = args.inputs / ds / split / "hsv_grid.npz"
    grid = handoff.load(path, ds, split, "feature")
    grid_check(grid)
    digests["hsv_grid"] = sha(path)
    return colors(matrices["hsv"], grid), matrices["bovw"], digests


def design(data, method, scheme):
    color, bow, _ = data
    if method in CONTROLS:
        return color[method]
    key = method.removesuffix("_fused") if method in EXTRAS else "hsv"
    return fuse(color[key], bow, scheme)


def fit(x, y, val, truth, k, c):
    start = time.perf_counter()
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = LinearSVC(C=c, **tb.SETTINGS).fit(x, y)
    elapsed = time.perf_counter() - start
    pred = tb.scores(model, val, k).argmax(1)
    stats = tb.metrics(truth, pred, k)[0]
    return model, dict(C=c, **stats, fit_seconds=elapsed, iterations=int(model.n_iter_))


def search(args, ds, train, val, trials):
    y, truth = tb.target(ds, "train")[-1], tb.target(ds, "val")[-1]
    names = tb.target(ds, "val")[2]

    def tune(method, scheme, options):
        x, v = design(train, method, scheme), design(val, method, scheme)
        require(x.shape[1] == v.shape[1] and x.dtype == v.dtype == np.float32, "design")
        best = None
        for c in options:
            model, stats = fit(x, y, v, truth, len(names), c)
            row = dict(
                dataset=ds,
                method=method,
                scheme=scheme,
                alpha=SCHEMES.get(scheme),
                width=x.shape[1],
                **stats,
                best_C=0,
                selected_early=0,
            )
            trials.append(row)
            if best is None or row["macro_f1"] > best[1]["macro_f1"]:
                best = model, row
        best[1]["best_C"] = 1
        print(ds, method, best[1]["C"], round(best[1]["macro_f1"], 5), flush=True)
        return best

    candidates = [tune(m, m, tb.C_VALUES) for m in SCHEMES]
    # Ties favor smaller C then the earlier scheme.
    winner = max(candidates, key=lambda item: (item[1]["macro_f1"], -item[1]["C"]))
    winner[1]["selected_early"] = 1
    models = {"early": winner}
    for m in CONTROLS:
        models[m] = tune(m, None, tb.C_VALUES)
    for m in EXTRAS:
        models[m] = tune(m, winner[1]["scheme"], [winner[1]["C"]])
    selected = {}
    for key, (model, row) in models.items():
        path = args.work / "models" / ds / (key + ".npz")
        tb.export_model(path, model, names)
        selected[key] = {
            "C": row["C"],
            "scheme": row["scheme"],
            "width": row["width"],
            "model_sha256": sha(path),
        }
    return selected


def baseline(ds, split, method, ids, truth, names):
    rows = read(BASELINE / ds / split / f"{method}_predictions.csv")
    require(
        [(r["sample_id"], r["y_true"]) for r in rows] == list(zip(ids, truth)), "01 IDs"
    )
    return np.array([names.index(r["y_pred"]) for r in rows])


def analyze(ds, split, pred, truth, names, paired, changes, classes, intervals):
    # Each trial in a bootstrap draw uses the same image for both approaches.
    early = pred["early"]
    for base in ("hsv", "bovw", "coarse_fused"):
        a, b = pred[base] == truth, early == truth
        fixed = int((~a & b).sum())
        lost = int((a & ~b).sum())
        require(fixed - lost == int(b.sum() - a.sum()), "paired counts")
        changes.append(
            {
                "dataset": ds,
                "split": split,
                "baseline": base,
                "fixed": fixed,
                "lost": lost,
                "net": fixed - lost,
                "delta_pp": 100 * (fixed - lost) / len(truth),
            }
        )
        if split == "test":
            delta = b.astype(int) - a.astype(int)
            rng = np.random.default_rng(42)
            values = np.concatenate(
                [
                    delta[rng.integers(len(delta), size=(100, len(delta)))].mean(1)
                    for _ in range(100)
                ]
            )
            lo, hi = np.quantile(100 * values, [0.025, 0.975])
            intervals.append(
                {
                    "dataset": ds,
                    "baseline": base,
                    "n": len(truth),
                    "seed": 42,
                    "repetitions": len(values),
                    "lower_pp": lo,
                    "upper_pp": hi,
                    "delta_pp": 100 * delta.mean(),
                }
            )
    h, b, e = (pred[key] == truth for key in ("hsv", "bovw", "early"))
    for label, mask in (
        ("both", h & b),
        ("hsv_only", h & ~b),
        ("bovw_only", ~h & b),
        ("neither", ~h & ~b),
    ):
        count = int(mask.sum())
        kept = int((mask & e).sum())
        paired.append(
            {
                "dataset": ds,
                "split": split,
                "group": label,
                "n": count,
                "early_correct": kept,
                "early_wrong": count - kept,
                "rate": kept / count if count else None,
            }
        )
    f1s = {key: tb.metrics(truth, p, len(names))[2] for key, p in pred.items()}
    for i, name in enumerate(names):
        classes.append(
            dict(
                dataset=ds,
                split=split,
                label=name,
                n=int((truth == i).sum()),
                **{key: result[i] for key, result in f1s.items()},
                early_minus_bovw=f1s["early"][i] - f1s["bovw"][i],
            )
        )


def evaluate(
    args, ds, split, data, chosen, results, details, paired, changes, classes, intervals
):
    ids, truth, names, y = tb.target(ds, split)
    pred = {key: baseline(ds, split, key, ids, truth, names) for key in ("hsv", "bovw")}
    for method, info in chosen.items():
        x = design(data, method, info["scheme"])
        path = args.work / "models" / ds / (method + ".npz")
        model = tb.frozen(path, info, names)
        require(x.shape[1] == info["width"], "width")
        start = time.perf_counter()
        margins = tb.scores(model, x, len(names))
        elapsed = time.perf_counter() - start
        # Independently check the exported class order, weight matrix and bias.
        raw = (x @ model.coef_.T + model.intercept_).astype(np.float32)
        np.testing.assert_allclose(raw, margins, atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(raw.argmax(1), margins.argmax(1))
        if method == "early":
            score_path = args.scores / ds / split / "early_scores.npz"
            if score_path.exists():
                require(
                    np.array_equal(
                        handoff.load(score_path, ds, split, "margin"), margins
                    ),
                    f"Conflicting scores: {score_path}",
                )
            pred[method], stats, per_class = tb.publish(
                args.out / ds / split, args.scores, ds, split, method, margins, elapsed
            )
            details.extend(per_class)
        else:
            pred[method] = margins.argmax(1)
            stats = dict(
                dataset=ds,
                split=split,
                method=method,
                **tb.metrics(y, pred[method], len(names))[0],
                predict_seconds=elapsed,
            )
        results.append(
            dict(**stats, C=info["C"], scheme=info["scheme"], width=x.shape[1])
        )
    analyze(ds, split, pred, y, names, paired, changes, classes, intervals)
    print(ds, split, results[-len(chosen)], flush=True)


def run(args):
    split = "val" if args.stage == "select" else "test"
    lock = args.out / "selection.json"
    if split == "val":
        require(
            not lock.exists() and not (args.out / "test_metrics.csv").exists(),
            "Use a new --out and --work",
        )
        config = {
            "criterion": "max val macro-F1, then smaller C, then scheme order",
            "schemes": SCHEMES,
            "order": list(SCHEMES),
            "C_values": tb.C_VALUES,
            "settings": tb.SETTINGS,
            "python": platform.python_version(),
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
            "datasets": {},
        }
    else:
        config = json.loads(lock.read_text(encoding="utf-8"))
    results, details, paired, changes, classes, intervals, trials, hashes = (
        [] for _ in range(8)
    )
    for ds in SIZES:
        train = inputs(args, ds, "train")
        val = inputs(args, ds, "val")
        checks = {
            "manifest": sha(DATA / f"splits/{ds}.csv"),
            "labels": sha(DATA / f"{ds}_labels.csv"),
            "train": train[2],
            "val": val[2],
        }
        if split == "val":
            models = search(args, ds, train, val, trials)
            config["datasets"][ds] = {"inputs": checks, "models": models}
            data = val
        else:
            saved = config["datasets"][ds]
            require(
                saved["inputs"] == checks, f"Changed training/validation features: {ds}"
            )
            models = saved["models"]
            data = inputs(args, ds, "test")
            hashes.append(dict(dataset=ds, **data[2]))
        evaluate(
            args,
            ds,
            split,
            data,
            models,
            results,
            details,
            paired,
            changes,
            classes,
            intervals,
        )
    for name, table in [
        ("metrics", results),
        ("per_class", details),
        ("groups", paired),
        ("changes", changes),
        ("class_comparison", classes),
    ]:
        write_csv(args.out / f"{split}_{name}.csv", table)
    if split == "val":
        write_csv(args.out / "early_search.csv", trials)
        write_json(lock, config)
    else:
        write_csv(args.out / "test_inputs.csv", hashes)
        write_csv(args.out / "paired_bootstrap.csv", intervals)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--inputs", type=Path, default=ROOT / "artifacts")
    p.add_argument(
        "--bovw-root",
        type=Path,
        help="Alternate directory with the frozen Chapter 1 BoVW",
    )
    p.add_argument("--scores", type=Path, default=ROOT / "artifacts")
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--out", type=Path, default=WORK / "results")
    args = p.parse_args()
    if args.bovw_root is None:
        args.bovw_root = args.inputs
    with threadpool_limits(limits=1):
        run(args)
