"""Select on train/val only. A separate invocation evaluates the frozen classifiers."""

import argparse
import json
import platform
import warnings
from pathlib import Path
from time import perf_counter

import handoff
import numpy as np
import scipy
import sklearn
from check_inputs import FEATURES, feature
from check_project import DATA, ROOT, SIZES, read, require
from prepare_protocol import OUT, RUN, sha, write_csv, write_json
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.svm import LinearSVC
from threadpoolctl import threadpool_limits

C_VALUES = (0.1, 1.0, 10.0)
SETTINGS = {
    "dual": "auto",
    "loss": "squared_hinge",
    "penalty": "l2",
    "multi_class": "ovr",
    "tol": 1e-4,
    "max_iter": 10000,
    "fit_intercept": True,
    "random_state": 42,
}


def metrics(y, pred, k):
    """Fixed class order. Cross-check sklearn F1 against integer confusion counts."""
    classes = np.arange(k)
    cm = confusion_matrix(y, pred, labels=classes)
    support, called, tp = cm.sum(1), cm.sum(0), cm.diagonal()
    f1 = 2 * tp / np.maximum(support + called, 1)
    require(cm.sum() == len(y) and tp.sum() == np.sum(y == pred), "prediction counts")
    require(
        np.allclose(f1, f1_score(y, pred, labels=classes, average=None, zero_division=0)),
        "F1 mismatch",
    )
    stats = {
        "n": len(y),
        "correct": int(tp.sum()),
        "accuracy": float(tp.sum() / len(y)),
        "macro_f1": float(f1.mean()),
    }
    return stats, cm, f1


def target(ds, split):
    ids, truth, names = handoff.expected(ds, split)
    # Contiguous numeric targets keep LinearSVC.classes_ in label_id order.
    return ids, truth, names, np.array([names.index(label) for label in truth])


def scores(model, x, k):
    require(np.array_equal(model.classes_, np.arange(k)), "unexpected class order")
    margins = model.decision_function(x).astype(np.float32)
    handoff.validate(margins, "margin", len(x), k)
    require(np.array_equal(margins.argmax(1), model.predict(x)), "float32 changed prediction")
    return margins


def select(train, labels, val, y, k):
    trials = []
    for c in C_VALUES:
        start = perf_counter()
        with warnings.catch_warnings():
            warnings.simplefilter("error", ConvergenceWarning)
            model = LinearSVC(C=c, **SETTINGS).fit(train, labels)
        fit_s = perf_counter() - start
        pred = scores(model, val, k).argmax(1)
        stats, _, _ = metrics(y, pred, k)
        trials.append((model, dict(C=c, **stats, iterations=int(model.n_iter_), fit_seconds=fit_s)))
    best, _ = max(trials, key=lambda t: (t[1]["macro_f1"], -t[1]["C"]))
    return best, [dict(**stats, selected=int(m is best)) for m, stats in trials]


def export_model(path, model, names):
    # Numeric arrays only. No pickle, no arbitrary executable objects.
    path.parent.mkdir(exist_ok=True, parents=True)
    np.savez_compressed(path, weights=model.coef_, bias=model.intercept_, classes=names, C=model.C)


def frozen(path, meta, names):
    require(sha(path) == meta["model_sha256"], "model file changed since selection")
    with np.load(path, allow_pickle=False) as z:
        require(z["classes"].tolist() == names and float(z["C"]) == meta["C"], "model metadata")
        model = LinearSVC(C=meta["C"], **SETTINGS)
        model.coef_, model.intercept_ = z["weights"], z["bias"]
        model.classes_ = np.arange(len(names))
        model.n_features_in_ = model.coef_.shape[1]
    return model


def paired(y, a, b):
    u, v = a == y, b == y
    counts = [int(mask.sum()) for mask in (u & v, u & ~v, ~u & v, ~u & ~v)]
    both, only_a, only_b, neither = counts
    require(sum(counts) == len(y) and only_b - only_a == v.sum() - u.sum(), "pair counts")
    return {
        "n": len(y),
        "both": both,
        "hsv_only": only_a,
        "bovw_only": only_b,
        "neither": neither,
        "either_accuracy": 1 - neither / len(y),
    }


def publish(folder, dest, ds, split, method, margins, elapsed):
    ids, truth, names, y = target(ds, split)
    k = len(names)
    pred = margins.argmax(1)
    path = dest / ds / split / f"{method}_scores.npz"
    handoff.save(path, ds, split, ids, truth, names, margins, "margin")
    require(np.array_equal(margins, handoff.load(path, ds, split, "margin")), "score round trip")
    stats, cm, f1 = metrics(y, pred, k)
    key = {"dataset": ds, "split": split, "method": method}
    rows = [
        {"sample_id": i, "y_true": t, "y_pred": names[j]}
        for i, t, j in zip(ids, truth, pred, strict=True)
    ]
    write_csv(folder / f"{method}_predictions.csv", rows)
    write_csv(
        folder / f"{method}_margins.csv",
        [
            dict(sample_id=i, y_true=t, **dict(zip(names, map(str, row), strict=True)))
            for i, t, row in zip(ids, truth, margins, strict=True)
        ],
    )
    write_csv(
        folder / f"{method}_confusion.csv",
        [dict(actual=label, **dict(zip(names, row, strict=True))) for label, row in zip(names, cm)],
    )
    detail = [
        dict(
            **key,
            label=c,
            support=int(cm[i].sum()),
            predicted=int(cm[:, i].sum()),
            tp=int(cm[i, i]),
            f1=float(f1[i]),
        )
        for i, c in enumerate(names)
    ]
    return pred, dict(**key, **stats, predict_seconds=elapsed, score_sha256=sha(path)), detail


def run(args):
    out, src, work = args.out, args.inputs, args.work
    is_val = args.stage == "select"
    split = "val" if is_val else "test"
    lock = out / "selection.json"
    if is_val:
        require(not (out / "test_metrics.csv").exists(), "Use fresh --out and --work for a new run")
        chosen = {}
    else:
        chosen = json.loads(lock.read_text(encoding="utf-8"))["models"]
    tests, trials, stats, detail, pairs, inputs = [], [], [], [], [], []
    for ds in SIZES:
        ids, _, names, y = target(ds, split)
        k = len(names)
        predictions = {}
        for method in FEATURES:
            key = ds + "/" + method
            path = work / "models" / ds / (method + ".npz")
            x, meta = feature(src, ds, split, method)
            inputs.append(meta)
            digest = sha(DATA / f"splits/{ds}.csv")
            if is_val:
                train, train_info = feature(src, ds, "train", method)
                inputs.append(train_info)
                model, grid = select(train, target(ds, "train")[-1], x, y, k)
                trials.extend(dict(dataset=ds, method=method, **row) for row in grid)
                export_model(path, model, names)
                chosen[key] = {
                    "C": model.C,
                    "model_sha256": sha(path),
                    "split_sha256": digest,
                    "train_sha256": train_info["sha256"],
                    "val_sha256": meta["sha256"],
                }
            ref = chosen[key]
            require(digest == ref["split_sha256"], "split changed")
            if not is_val:
                for phase in ("train", "val"):
                    require(
                        sha(src / ds / phase / (method + ".npz")) == ref[phase + "_sha256"],
                        f"{key}: training or validation features changed",
                    )
            saved = frozen(path, ref, names)
            start = perf_counter()
            margins = scores(saved, x, k)
            duration = perf_counter() - start
            if is_val:
                require(np.array_equal(margins, scores(model, x, k)), "saved model mismatch")
            pred, row, per_class = publish(
                out / ds / split, args.scores, ds, split, method, margins, duration
            )
            stats.append(dict(**row, C=ref["C"]))
            detail.extend(per_class)
            predictions[method] = pred
            print(
                key, split, ref["C"], row["correct"], row["accuracy"], row["macro_f1"], flush=True
            )
            if split == "test" and ds == "food101":
                overlaps = read(out / "pixel_overlaps.csv")
                excluded = [
                    r["sample_id"] for r in overlaps if r["dataset"] == ds and r["split"] == "test"
                ]
                require(excluded == ["waffles/899285"], "unexpected overlap")
                idx = ids.index(excluded[0])
                mask = np.arange(len(y)) != idx
                reduced, _, _ = metrics(y[mask], pred[mask], k)
                tests.append(
                    dict(
                        method=method,
                        excluded=ids[idx],
                        predicted=names[pred[idx]],
                        **reduced,
                        delta_pp=100 * (reduced["accuracy"] - row["accuracy"]),
                        delta_f1=reduced["macro_f1"] - row["macro_f1"],
                    )
                )
        a, b = predictions["hsv"], predictions["bovw"]
        pairs.append(dict(dataset=ds, split=split, **paired(y, a, b)))
    write_csv(out / f"{split}_inputs.csv", inputs)
    write_csv(out / f"{split}_metrics.csv", stats)
    write_csv(out / f"{split}_per_class.csv", detail)
    write_csv(out / f"{split}_pairs.csv", pairs)
    if is_val:
        write_csv(out / "baseline_search.csv", trials)
        write_json(
            lock,
            {
                "models": chosen,
                "criterion": "max validation macro-F1, then smaller C",
                "candidates": C_VALUES,
                "settings": SETTINGS,
                "python": platform.python_version(),
                "platform": platform.system(),
                "architecture": platform.machine(),
                "sklearn": sklearn.__version__,
                "numpy": np.__version__,
                "scipy": scipy.__version__,
            },
        )
    else:
        write_csv(out / "overlap_sensitivity.csv", tests)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["select", "test"])
    p.add_argument("--inputs", type=Path, default=ROOT / "artifacts")
    p.add_argument("--scores", type=Path, default=ROOT / "artifacts")
    p.add_argument("--out", type=Path, default=OUT)
    p.add_argument("--work", type=Path, default=RUN)
    with threadpool_limits(limits=1):
        run(p.parse_args())
