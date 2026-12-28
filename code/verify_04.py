"""Chapter 4. Independently verify exported transfer features, multilevel logits, metrics, and case studies."""

import argparse
import json
from pathlib import Path

import numpy as np

import handoff
from check_project import ROOT, SIZES, manifest, read, require
from prepare_protocol import sha, write_csv


def compute_cm_f1(y_true, y_pred, k):
    cm = np.bincount(k * y_true + y_pred, minlength=k * k).reshape(k, k)
    tp = cm.diagonal().astype(np.float64)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.where(denom > 0, 2.0 * tp / denom, 0.0)
    return cm, f1


def verify_exports(artifacts, out):
    exp_summary = json.loads((out / "export_summary.json").read_text(encoding="utf-8"))
    for ds in SIZES:
        bn = exp_summary["datasets"][ds]["bn_audit"]
        require(bn["batchnorm_layers"] == 20 and bn["batchnorm_all_eval"], f"{ds}: BN eval check failed")
        require(bn["backbone_param_tensors_changed"] == 0, f"{ds}: backbone params changed")
        require(bn["backbone_buffers_changed"] == 0, f"{ds}: backbone buffers changed")
        require(bn["explicit_vs_backbone_l4_max_abs_diff"] < 1e-6, f"{ds}: l4 consistency failed")
        require(bn["explicit_vs_model_logits_max_abs_diff"] < 1e-6, f"{ds}: logits consistency failed")

    for row in read(out / "export_files.csv"):
        ds, split, fname, kind = row["dataset"], row["split"], row["filename"], row["kind"]
        path = artifacts / ds / split / fname
        mat = handoff.load(path, ds, split, kind)
        require(mat.shape == (int(row["rows"]), int(row["cols"])), f"{path}: shape mismatch")
        require(sha(path) == row["sha256"], f"{path}: sha256 mismatch")
    print("Exported features, logits, shapes, SHA-256 and BN audit OK")


def verify_split(ds, split, artifacts, out, primary_method):
    ids, labels, names = handoff.expected(ds, split)
    y = np.array([names.index(t) for t in labels], dtype=np.int64)
    k = len(names)

    # Verify handoff export CSV digests
    exports = {r["file"]: r for r in read(out / f"{split}_exports.csv") if r["dataset"] == ds}
    for fname, method_name, pred_file in [
        ("transfer_logits.npz", "orig_transfer", "orig_transfer_predictions.csv"),
        ("multilevel_scores.npz", primary_method, "multilevel_predictions.csv"),
    ]:
        path = artifacts / ds / split / fname
        mat = handoff.load(path, ds, split, "logits")
        rel = f"artifacts/{ds}/{split}/{fname}"
        require(sha(path) == exports[rel]["sha256"], f"{rel}: digest mismatch")
        pred = mat.argmax(axis=1)
        cm, f1 = compute_cm_f1(y, pred, k)

        # Check predictions CSV
        pred_rows = read(out / ds / split / pred_file)
        require(
            [(r["sample_id"], r["y_true"], r["y_pred"]) for r in pred_rows]
            == list(zip(ids, labels, [names[p] for p in pred])),
            f"{ds}/{split}/{pred_file}: prediction mismatch",
        )

        # Check metrics CSV
        mrow = next(
            r for r in read(out / f"{split}_metrics.csv")
            if r["dataset"] == ds and r["method"] == method_name
        )
        require(int(mrow["correct"]) == int(cm.trace()), f"{ds}/{split}/{method_name}: correct mismatch")
        require(abs(float(mrow["accuracy"]) - cm.trace() / len(y)) < 1e-12, f"{ds}/{split}/{method_name}: acc mismatch")
        require(abs(float(mrow["macro_f1"]) - float(f1.mean())) < 1e-12, f"{ds}/{split}/{method_name}: f1 mismatch")

        # Check per-class F1
        pc_rows = [
            r for r in read(out / f"{split}_per_class.csv")
            if r["dataset"] == ds and r["method"] == method_name
        ]
        require([r["label"] for r in pc_rows] == names, f"{ds}/{split}/{method_name}: class order")
        require(np.allclose([float(r["f1"]) for r in pc_rows], f1, atol=1e-12), f"{ds}/{split}/{method_name}: per-class f1")

        # Check confusion matrix for multilevel
        if fname == "multilevel_scores.npz":
            cm_rows = read(out / ds / split / "multilevel_confusion.csv")
            require([r["actual"] for r in cm_rows] == names, f"{ds}/{split}: confusion rows")
            saved_cm = np.array([[int(r[c]) for c in names] for r in cm_rows])
            require(np.array_equal(saved_cm, cm), f"{ds}/{split}: confusion values")

    print(f"{ds}/{split}: logits, predictions, metrics, per-class F1 and confusion OK")


def extract_cases(ds, artifacts, out):
    ids, labels, names = handoff.expected(ds, "test")
    paths = {r["sample_id"]: r["path"] for r in manifest(ds)[0]}
    orig_logits = handoff.load(artifacts / ds / "test" / "transfer_logits.npz", ds, "test", "logits")
    ml_logits = handoff.load(artifacts / ds / "test" / "multilevel_scores.npz", ds, "test", "logits")
    paired = read(out / ds / "test" / "paired_predictions.csv")

    def softmax_probs(lg):
        s = lg - lg.max(axis=1, keepdims=True)
        e = np.exp(s)
        return e / e.sum(axis=1, keepdims=True)

    p_orig = softmax_probs(orig_logits)
    p_ml = softmax_probs(ml_logits)

    found = {}
    # Pick highest-margin / clearest representative for recovered, regressed, both_wrong
    candidates = {"recovered": [], "regressed": [], "both_wrong": []}
    for i, r in enumerate(paired):
        truth = r["y_true"]
        ti = names.index(truth)
        o_ok = r["orig_transfer"] == truth
        m_ok = r["multilevel"] == truth
        rec = {
            "dataset": ds,
            "sample_id": r["sample_id"],
            "path": paths[r["sample_id"]],
            "y_true": truth,
            "orig_transfer": r["orig_transfer"],
            "l3_linear": r["l3_linear"],
            "l4_linear": r["l4_linear"],
            "multilevel": r["multilevel"],
            "orig_true_prob": round(float(p_orig[i, ti]), 4),
            "ml_true_prob": round(float(p_ml[i, ti]), 4),
            "delta_true_prob": round(float(p_ml[i, ti] - p_orig[i, ti]), 4),
        }
        if (not o_ok) and m_ok:
            candidates["recovered"].append((float(p_ml[i, ti] - p_orig[i, ti]), rec))
        elif o_ok and (not m_ok):
            candidates["regressed"].append((float(p_orig[i, ti] - p_ml[i, ti]), rec))
        elif (not o_ok) and (not m_ok):
            candidates["both_wrong"].append((float(1.0 - max(p_orig[i, ti], p_ml[i, ti])), rec))

    result = []
    for kind in ("recovered", "regressed", "both_wrong"):
        if candidates[kind]:
            candidates[kind].sort(key=lambda x: (-x[0], x[1]["sample_id"]))
            item = dict(case=kind, **candidates[kind][0][1])
            result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/04")
    parser.add_argument("--write-cases", action="store_true")
    args = parser.parse_args()

    verify_exports(args.artifacts, args.out)
    selection = json.loads((args.out / "selection.json").read_text(encoding="utf-8"))
    all_cases = []
    for ds in SIZES:
        primary = selection[ds]["primary_method"]
        verify_split(ds, "val", args.artifacts, args.out, primary)
        verify_split(ds, "test", args.artifacts, args.out, primary)
        all_cases.extend(extract_cases(ds, args.artifacts, args.out))

    if args.write_cases and all_cases:
        write_csv(args.out / "cases.csv", all_cases)
        print(f"Wrote {len(all_cases)} representative test cases to {args.out / 'cases.csv'}")


if __name__ == "__main__":
    main()
