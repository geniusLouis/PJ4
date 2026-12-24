"""Check chapter 5 metrics against PJ2 and optionally export the separate CPU CNN results."""
import argparse
import json
from pathlib import Path
from evaluate import ROOT, SETS, read, write, export, metrics, check, manifest, save, digest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pj2-results", type=Path, required=True)
    parser.add_argument("--supplement", type=Path)
    args = parser.parse_args()
    out = ROOT/"results"/"evaluation"
    checks, cnn = [], []
    for ds in SETS:
        names, test = manifest(ds)
        for method, folder in [("global","color_classification"), ("local","bovw_classification")]:
            path = args.pj2_results/folder/f"{ds}_predictions.csv"
            y = read(path)
            s, _, _ = metrics(names, test, y)
            ref = next(r for r in read(ROOT/"results"/"pj2"/f"{method}_summary.csv") if r["dataset"] == ds)
            for score in ("accuracy","macro_f1"):
                check(abs(s[score]-float(ref[score])) < 1e-12, f"{ds}/{method}: wrong {score}")
            checks.append(dict(dataset=ds,method=method,correct=s["correct"],n=s["n"],
                               accuracy=s["accuracy"],macro_f1=s["macro_f1"],matches_pj2=True))
            for bad in [y[:-1], y[1:]+y[:1], [y[1]]+y[1:], [dict(y[0], y_pred="unknown")]+y[1:]]:
                try:
                    metrics(names, test, bad)
                except ValueError:
                    continue
                raise AssertionError("Invalid predictions accepted")
        if args.supplement:
            folder = args.supplement/ds
            dest = ROOT/"results"/"supplement"/ds
            hist = json.loads((folder/"history.json").read_text(encoding="utf-8"))
            best = max(hist["history"], key=lambda r:r["val_macro_f1"])
            check(hist["best_epoch"] == best["epoch"] and hist["classes"] == names, "Wrong selected epoch")
            preds = read(folder/"predictions.csv")
            report = export(dest, f"{ds} / Supplementary CNN", names, test, preds)
            hist["checkpoint_sha256"] = digest((folder/"best.npz").read_bytes())
            save(dest/"history.json",hist)
            print(ds, hist["parameters"], best["epoch"], report)
            cnn.append(dict(dataset=ds, epoch=best["epoch"], val_macro_f1=best["val_macro_f1"],
                            **{k:v for k,v in report.items() if k!="most_confused"}))
    write(out/"pj2_check.csv",checks)
    if cnn:
        write(ROOT/"results"/"supplement"/"summary.csv",cnn)


if __name__ == "__main__":
    main()
