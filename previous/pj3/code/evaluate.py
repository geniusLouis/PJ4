"""Chapter 5: audit and evaluate the four selected checkpoints, with PJ2-compatible labels."""
import argparse
import csv
import hashlib
import json
import math
import platform
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/"data"
SETS = {"food101": (6, 1500), "imagenette": (10, 3925)}
METHODS = {"scratch": "end_to_end", "transfer": "transfer"}


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def manifest(ds):
    labels = sorted(read(DATA/f"{ds}_labels.csv"), key=lambda x: int(x["label_id"]))
    names = [x["label"] for x in labels]
    rows = read(DATA/"splits"/f"{ds}.csv")
    official = read(DATA/f"{ds}_split.csv")
    test = [r for r in rows if r["split"] == "test"]
    n, size = SETS[ds]
    check(len(set(names)) == n and [int(x["label_id"]) for x in labels] == list(range(n)),
          f"{ds}: class index mismatch")
    check(len(test) == size and {r["label"] for r in test} == set(names), f"{ds}: incomplete test")
    for key in ("sample_id", "path"):
        check(len({r[key] for r in rows}) == len(rows), f"{ds}: duplicate {key}")
    check(test == [r for r in official if r["split"] == "test"], f"{ds}: PJ2 test mismatch")
    check([dict(r, split="train") for r in rows if r["split"] in ("train", "val")] ==
          [r for r in official if r["split"] == "train"], f"{ds}: training pool changed")
    return names, test


def selected(base, ds, method, names):
    folder = base/"results"/METHODS[method]/ds
    summary = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    history = read(folder/"history.csv")
    best = max(history, key=lambda r: float(r["val_macro_f1"]))
    check(len(history) == summary["epochs"] and
          [int(r["epoch"]) for r in history] == list(range(1, len(history)+1)) and
          int(best["epoch"]) == summary["best"]["epoch"] and
          float(best["val_macro_f1"]) == summary["best"]["val_macro_f1"], "Invalid epoch selection")
    check(summary["dataset"] == ds and summary["class_names"] == names and
          summary["freeze_backbone"] == summary["pretrained"] == (method == "transfer"),
          f"{ds}/{method}: model configuration mismatch")
    raw = (DATA/"splits"/f"{ds}.csv").read_bytes()
    lf = raw.replace(b"\r\n", b"\n")
    check(summary["split_sha256"] in {digest(lf), digest(lf.replace(b"\n", b"\r\n"))},
          f"{ds}: unexpected split digest, only LF/CRLF differences are permitted")
    ck = base/"runs"/f"{ds}_{method}_best.pt"
    check(ck.relative_to(base).as_posix() == summary["checkpoint"], "Wrong checkpoint path")
    if ck.is_file():
        check(digest(ck.read_bytes()) == summary["checkpoint_sha256"], f"Wrong weights: {ck}")
    return summary, ck


def audit(raw, base, out):
    results = {}
    for ds in SETS:
        names, test = manifest(ds)
        for r in test:
            with Image.open(raw/r["path"]) as im:
                ImageOps.exif_transpose(im).convert("RGB").load()
        item = dict(decoded=len(test), unique_ids=len({r["sample_id"] for r in test}),
                    pj2_order_labels_paths_match=True, support=dict(Counter(r["label"] for r in test)),
                    models={})
        for method in METHODS:
            s, path = selected(base, ds, method, names)
            item["models"][method] = dict(best_epoch=s["best"]["epoch"], split_match=True,
                val_macro_f1=s["best"]["val_macro_f1"], expected_sha256=s["checkpoint_sha256"],
                checkpoint="verified" if path.is_file() else "missing")
        results[ds] = item
        print(ds, len(test), "decoded", {m: r["checkpoint"] for m,r in item["models"].items()})
    save(out/"audit.json", results)


def metrics(names, test, predictions):
    check(len(predictions) == len(test), "Missing or extra prediction")
    check(all((p["sample_id"], p["y_true"]) == (t["sample_id"], t["label"])
              and p["y_pred"] in names for p,t in zip(predictions,test)), "ID, order or label mismatch")
    y = [r["y_true"] for r in predictions]
    yp = [r["y_pred"] for r in predictions]
    m = confusion_matrix(y, yp, labels=names)
    pr, rc, f, support = precision_recall_fscore_support(y, yp, labels=names, zero_division=0)
    correct = int(m.trace())
    acc = float(accuracy_score(y, yp))
    macro = float(f1_score(y, yp, labels=names, average="macro", zero_division=0))
    check(int(m.sum()) == len(test) and math.isclose(correct/len(test), acc) and
          np.allclose(f, 2*m.diagonal()/(support+m.sum(0))) and math.isclose(f.mean(), macro),
          "Matrix cross-check failed")
    rows = [dict(label_id=i, label=name, support=int(support[i]), predicted=int(m[:,i].sum()),
                 tp=int(m[i,i]), precision=float(pr[i]), recall=float(rc[i]), f1=float(f[i]))
            for i,name in enumerate(names)]
    wrong = m.copy()
    np.fill_diagonal(wrong, 0)
    i, j = np.unravel_index(wrong.argmax(), m.shape)
    scores = dict(n=len(test), correct=correct, errors=len(test)-correct, accuracy=acc, macro_f1=macro,
                  most_confused=[names[i], names[j], int(m[i,j])] if wrong.any() else None)
    return scores, rows, m


def export(out, title, names, test, predictions):
    from matplotlib.figure import Figure
    scores, rows, m = metrics(names, test, predictions)
    write(out/"predictions.csv", predictions)
    write(out/"per_class.csv", rows)
    save(out/"metrics.json", scores)
    norm = m / m.sum(1, keepdims=True)
    for suffix, matrix in [("counts", m), ("row", norm)]:
        write(out/f"confusion_{suffix}.csv",
              [{"actual": n, **dict(zip(names, row))} for n,row in zip(names, matrix)])
    fig = Figure(figsize=(9, 7.5), layout="constrained")
    ax = fig.subplots()
    ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set(xticks=range(len(names)), yticks=range(len(names)), yticklabels=names,
           xlabel="Predicted class", ylabel="True class")
    ax.set_xticklabels(names, rotation=35, ha="right", rotation_mode="anchor")
    ax.set_title(title+"   /   counts and within-class percentages", pad=14, fontsize=13)
    for (i,j), value in np.ndenumerate(m):
        label = f"{value}\n{norm[i,j]:.1%}" if value else "0"
        ax.text(j,i,label,fontsize=9 if len(names)>6 else 11,ha="center",va="center",
                color="white" if norm[i,j]>.54 else "#173552")
    fig.savefig(out/"confusion.png", dpi=190)
    return scores


def infer(args, ds, method, summary, path, names, test):
    import torch
    from dataset import build_dataloaders
    from models import build_model

    loaders, classes = build_dataloaders(ds, raw_root=args.raw_root, batch_size=args.batch_size,
        splits=("test",), num_workers=args.workers, pin_memory=args.device == "cuda")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    check(list(classes) == list(ckpt["class_names"]) == names, "Unmatched class order")
    check(ckpt["epoch"] == summary["best"]["epoch"] and
          ckpt["val_macro_f1"] == summary["best"]["val_macro_f1"], "Unmatched best epoch")
    for k in ("dataset", "model", "pretrained", "freeze_backbone", "split_sha256"):
        check(ckpt["config"][k] == summary[k], f"Wrong checkpoint metadata: {k}")
    model = build_model(len(names), pretrained=False, freeze_backbone=method == "transfer")
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(args.device).eval()
    predictions = []
    with torch.inference_mode():
        for images, targets, ids in loaders["test"]:
            logits = model(images.to(args.device))
            check(tuple(logits.shape) == (len(ids), len(names)) and torch.isfinite(logits).all().item(),
                  "Invalid logits")
            top = logits.argmax(dim=1).cpu().tolist()
            predictions.extend(dict(sample_id=s, y_true=names[t], y_pred=names[j])
                               for s,t,j in zip(ids, targets.tolist(), top))
    return predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", type=Path, default=DATA/"raw")
    ap.add_argument("--base", type=Path, default=ROOT, help="Root containing runs/ and results/")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--audit-only", action="store_true")
    ap.add_argument("--device", choices=["cpu","cuda","xpu"], default="cpu")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--workers", type=int, default=0)
    args = ap.parse_args()
    out = args.out or args.base/"results"/"evaluation"
    if args.audit_only:
        audit(args.raw_root, args.base, out)
        return
    jobs = []
    for ds in SETS:
        names, test = manifest(ds)
        for method in METHODS:
            summary, path = selected(args.base, ds, method, names)
            jobs.append((ds, method, summary, path, names, test))
    missing = [str(j[3]) for j in jobs if not j[3].is_file()]
    if missing:
        ap.error("Missing checkpoint(s): "+"; ".join(missing))
    import torch
    import torchvision
    if args.device != "cpu" and not getattr(torch, args.device).is_available():
        ap.error(f"Device {args.device} is unavailable")
    torch.set_num_threads(8)
    env = dict(python=platform.python_version(), torch=str(torch.__version__),
               torchvision=str(torchvision.__version__), device=args.device, precision="FP32",
               batch_size=args.batch_size, workers=args.workers, threads=torch.get_num_threads())
    totals = []
    for ds, method, summary, path, names, test in jobs:
        start = perf_counter()
        predictions = infer(args, ds, method, summary, path, names, test)
        dest = out/ds/method
        scores = export(dest, f"{ds} / ResNet-18 / {method}", names, test, predictions)
        totals.append(dict(dataset=ds, method=method, epoch=summary["best"]["epoch"],
                           **{k:v for k,v in scores.items() if k != "most_confused"}))
        save(dest/"run.json", dict(**env, checkpoint_sha256=summary["checkpoint_sha256"],
             seconds_including_export=perf_counter()-start, predictions_sha256=digest((dest/"predictions.csv").read_bytes())))
        print(totals[-1], flush=True)
    write(out/"summary.csv", totals)


if __name__ == "__main__":
    main()
