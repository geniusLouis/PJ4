"""Recompute chapter 3 scores, class statistics and matched case studies independently."""
import argparse
import json
from pathlib import Path

import numpy as np

import handoff
from check_project import ROOT, SIZES, manifest, read, require
from late_fusion import combine, standardize
from prepare_protocol import sha, write_csv


def sanity():
    x = np.array([[1., 1., 1.], [0., 2., 2.]])
    require(np.all(standardize(x)[0] == 0), "constant row")
    require(np.allclose(standardize(x), standardize(x * 8 + 3)), "affine invariance")
    ranks = combine(x, x[:, ::-1], "rank", None)
    require(np.array_equal(ranks, [[-4, -4, -4], [-4.5, -3, -4.5]]), "midrank")
    require(ranks.argmax(1).tolist() == [0, 1], "tie break")


def audit(ds, split, out, root):
    folder = out / ds / split
    ids, labels, names = handoff.expected(ds, split)
    y = np.array([names.index(t) for t in labels])
    k = len(names)
    rows = read(folder / "paired_predictions.csv")
    require([(r["sample_id"], r["y_true"]) for r in rows] == list(zip(ids, labels)), "rows")
    inputs = {}
    for method in ("hsv", "bovw", "early", "late"):
        path = root / ds / split / f"{method}_scores.npz"
        mat = handoff.load(path, ds, split, "margin")
        inputs[method] = mat.astype(float)
        p = mat.argmax(1)
        col = "y_pred" if method == "late" else method
        check = read(folder / "late_predictions.csv") if method == "late" else rows
        require([(r["sample_id"], r["y_true"], r[col]) for r in check] ==
                list(zip(ids, labels, np.array(names)[p])), "predictions")
        require([r[method] for r in rows] == np.array(names)[p].tolist(), "paired")
        cm = np.bincount(k * y + p, minlength=k*k).reshape(k, k)
        if method == "late":
            saved = read(folder / "late_confusion.csv")
            require([r["actual"] for r in saved] == names and
                    np.array_equal(cm, [[int(r[c]) for c in names] for r in saved]), "confusion")
            entry = next(r for r in read(out / f"{split}_exports.csv") if r["dataset"] == ds)
            require(sha(path) == entry["score_sha256"], "score digest")
        f1 = 2 * cm.diagonal() / (cm.sum(0) + cm.sum(1))
        row = next(r for r in read(out / f"{split}_metrics.csv")
                   if r["dataset"] == ds and r["method"] == method)
        require(int(row["correct"]) == cm.trace() and abs(float(row["macro_f1"]) - f1.mean()) < 1e-12,
                "metrics")
        detail = [r for r in read(out / f"{split}_per_class.csv")
                  if r["dataset"] == ds and r["method"] == method]
        require([r["label"] for r in detail] == names and
                np.allclose([float(r["f1"]) for r in detail], f1), "per class")

    def z(x):
        delta = x - x.mean(1)[:, None]
        length = np.linalg.norm(delta, axis=1)[:, None]
        return delta * np.sqrt(k) / np.where(length == 0, 1, length)

    h, b = z(inputs["hsv"]), z(inputs["bovw"])
    rule = json.loads((out / "selection.json").read_text(encoding="utf-8"))[ds]["fusion"]
    a = rule["alpha"]
    if rule["rule"] == "weighted":
        require(np.allclose(inputs["late"], a*h + (1-a)*b, atol=1e-7), "weighted scores")
    else:
        def borda(x):
            diff = x[:, None, :] - x[:, :, None]
            return (diff > 0).sum(2) + ((diff == 0).sum(2) + 1) / 2
        require(np.array_equal(inputs["late"], -borda(h) - borda(b)), "rank scores")
    print(ds, split, len(rows), "scores, predictions, F1 and confusion OK")
    return rows, names, h, b, inputs["late"]


def cases(ds, data):
    rows, names, h, b, late = data
    focus, confusion = ("takoyaki", "tacos") if ds == "food101" else ("chain saw", "tench")
    paths = {r["sample_id"]: r["path"] for r in manifest(ds)[0]}
    found = {}
    for i, r in enumerate(rows):
        truth = r["y_true"]
        hits = [r[m] == truth for m in ("hsv", "bovw", "early", "late")]
        if hits == [0, 0, 0, 1]:
            case = "recovered"
        elif truth == focus and hits == [0, 1, 1, 0]:
            case = "regressed"
        elif truth == focus and hits == [0, 0, 0, 0] and r["late"] == confusion:
            case = "failed"
        else:
            continue
        if case not in found:
            j = names.index(truth)
            found[case] = dict(dataset=ds, case=case, **r, path=paths[r["sample_id"]],
                               hsv_rank=1+int((h[i] > h[i,j]).sum()),
                               bovw_rank=1+int((b[i] > b[i,j]).sum()),
                               hsv_true_z=h[i,j], bovw_true_z=b[i,j], late_true=late[i,j],
                               late_best_other=np.delete(late[i], j).max())
    return [found[c] for c in ("recovered", "regressed", "failed")]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/03")
    parser.add_argument("--write-cases", action="store_true")
    args = parser.parse_args()
    sanity()
    examples = []
    for dataset in SIZES:
        audit(dataset, "val", args.out, args.artifacts)
        examples.extend(cases(dataset, audit(dataset, "test", args.out, args.artifacts)))
    if args.write_cases:
        write_csv(args.out / "cases.csv", examples)
