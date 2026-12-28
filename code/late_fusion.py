"""Chapter 3. Select a late-fusion rule on val; evaluate its locked form on test."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.stats import rankdata

import handoff
from check_inputs import restore
from check_project import DATA, ROOT, SIZES, require
from prepare_protocol import sha, write_csv, write_json
from train_baselines import metrics, publish, target

SOURCES = {"hsv": "01", "bovw": "01", "early": "02"}


def standardize(x):
    """A constant classifier row contributes no evidence for any class."""
    x = np.asarray(x, dtype=np.float64)
    centered = x - x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    return np.divide(centered, std, out=np.zeros_like(x), where=std > 0)


def combine(h, b, rule, alpha):
    if rule == "rank":
        # Borda with midranks. A smaller total rank is better.
        return -(rankdata(-h, axis=1, method="average") +
                 rankdata(-b, axis=1, method="average")).astype(np.float32)
    require(rule == "weighted" and 0 <= alpha <= 1, "unknown fusion rule")
    return (alpha * standardize(h) + (1 - alpha) * standardize(b)).astype(np.float32)


def search(h, b, y):
    """Endpoints are controls. Ties prefer equal weights, then rank, then central alpha."""
    trials = []
    for rule, a in [("weighted", i / 10) for i in range(11)] + [("rank", None)]:
        x = combine(h, b, rule, a)
        pred = x.argmax(1)  # first maximum = lowest label_id
        endpoint = a in (0, 1)
        if endpoint:
            require(np.array_equal(pred, (h if a == 1 else b).argmax(1)), "endpoint")
        stats = metrics(y, pred, x.shape[1])[0]
        ties = int(((x == x.max(1, keepdims=True)).sum(1) > 1).sum())
        trials.append(dict(rule=rule, alpha=a, endpoint=int(endpoint), ties=ties, **stats))

    def priority(row):
        a = row["alpha"]
        return (row["macro_f1"], a == 0.5, a is None,
                -abs(round(10 * (a or 0)) - 5), -(a or 0))

    winner = max((r for r in trials if not r["endpoint"]), key=priority)
    for r in trials:
        r["selected"] = int(r is winner)
    return {k: winner[k] for k in ("rule", "alpha")}, trials


def inputs(ds, split, root):
    matrices, records = {}, []
    for method, chapter in SOURCES.items():
        source = ROOT / "results" / chapter
        restore(source, root, ds, split, method)
        path = root / ds / split / f"{method}_scores.npz"
        x = handoff.load(path, ds, split, "margin")
        matrices[method] = x
        records.append(dict(dataset=ds, split=split, method=method, file=path.name,
                            n=len(x), width=x.shape[1], sha256=sha(path),
                            constant_rows=int((np.ptp(x, axis=1) == 0).sum())))
    return matrices, records


def provenance(ds):
    paths = [DATA / f"splits/{ds}.csv", DATA / f"{ds}_labels.csv",
             ROOT / "results/01/selection.json", Path(__file__).resolve()]
    paths += [ROOT / "results/01" / ds / "val" / f"{m}_margins.csv" for m in ("hsv", "bovw")]
    return {p.name: sha(p) for p in paths}


def evaluate(ds, split, matrices, rule, out, dest):
    folder = out / ds / split
    ids, truth, names, y = target(ds, split)
    h, b = matrices["hsv"], matrices["bovw"]
    for a, x in ((0, b), (1, h)):
        require(np.array_equal(combine(h, b, "weighted", a).argmax(1), x.argmax(1)), "endpoint")
    start = perf_counter()
    late = combine(h, b, **rule)
    elapsed = perf_counter() - start
    pred, stats, _ = publish(folder, dest, ds, split, "late", late, elapsed)
    preds = {m: x.argmax(1) for m, x in matrices.items()}
    preds["late"] = pred
    write_csv(folder / "paired_predictions.csv", [
        dict(sample_id=sid, y_true=t, **{m: names[p[i]] for m, p in preds.items()})
        for i, (sid, t) in enumerate(zip(ids, truth, strict=True))])
    key = dict(dataset=ds, split=split)
    summary, classes, pairs = [], [], []
    for method, p in preds.items():
        totals, cm, f1 = metrics(y, p, len(names))
        summary.append(dict(**key, method=method, **totals))
        classes.extend(dict(**key, method=method, label=c, support=int(cm[j].sum()),
                            predicted=int(cm[:, j].sum()), tp=int(cm[j, j]), f1=float(f1[j]))
                       for j, c in enumerate(names))
        if method != "late":
            a, z = p == y, pred == y
            fixed, lost = int((~a & z).sum()), int((a & ~z).sum())
            require(fixed - lost == stats["correct"] - totals["correct"], "paired net")
            pairs.append(dict(**key, reference=method, both=int((a & z).sum()), fixed=fixed,
                              lost=lost, neither=int((~a & ~z).sum()), net=fixed - lost))
    groups = []
    for ph, pb, label in [(1, 1, "both"), (1, 0, "hsv_only"), (0, 1, "bovw_only"), (0, 0, "neither")]:
        mask = ((preds["hsv"] == y) == ph) & ((preds["bovw"] == y) == pb)
        groups.append(dict(**key, group=label, n=int(mask.sum()),
                           early_correct=int((mask & (preds["early"] == y)).sum()),
                           late_correct=int((mask & (pred == y)).sum())))
    return summary, classes, pairs, groups, stats


def plot(rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), layout="constrained", sharey=True)
    for ax, ds, title in zip(axes, SIZES, ("Food-101", "Imagenette"), strict=True):
        grid = [r for r in rows if r["dataset"] == ds and r["rule"] == "weighted"]
        x, y = zip(*[(r["alpha"], 100*r["macro_f1"]) for r in grid])
        j = int(np.argmax(y))
        ax.plot(x, y, color="#165879", lw=2, marker="o", ms=4)
        ax.scatter(x[j], y[j], color="#b04418", s=45, zorder=3)
        ax.annotate(f"α = {x[j]:.1f}   {y[j]:.2f}%", (x[j], y[j]), xytext=(0, 8),
                    textcoords="offset points", ha="center", color="#973811")
        ax.set(xticks=x, xlabel="HSV weight α", title=f"{title}  (n = {grid[0]['n']})")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.25)
        ax.set_ylim(32, 61)
    axes[0].set_ylabel("Validation Macro-F1 (%)")
    fig.savefig(out / "late_weights.png", dpi=250)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["select", "test"])
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/03")
    args = parser.parse_args()
    out = args.out
    lock = out / "selection.json"
    split = "val" if args.stage == "select" else "test"
    if split == "val":
        require(not (out / "test_metrics.csv").exists(), "Use a fresh --out for new selection")
        selected = {}
    else:
        selected = json.loads(lock.read_text(encoding="utf-8"))
        for ds in SIZES:
            require(selected[ds]["sha256"] == provenance(ds), "changed inputs or code")
    grid, files, exports = [], [], []
    tables = {k: [] for k in ("metrics", "per_class", "paired", "agreement")}
    for ds in SIZES:
        matrices, records = inputs(ds, split, args.artifacts)
        files.extend(records)
        if split == "val":
            chosen, rows = search(matrices["hsv"], matrices["bovw"], target(ds, split)[-1])
            selected[ds] = dict(fusion=chosen, sha256=provenance(ds))
            grid.extend(dict(dataset=ds, split=split, **row) for row in rows)
        rule = selected[ds]["fusion"]
        *data, stats = evaluate(ds, split, matrices, rule, out, args.artifacts)
        for table, rows in zip(tables.values(), data, strict=True):
            table.extend(rows)
        exports.append(dict(**stats, **rule))
        print(ds, rule, stats)
    for key, data in tables.items():
        write_csv(out / f"{split}_{key}.csv", data)
    write_csv(out / f"{split}_inputs.csv", files)
    write_csv(out / f"{split}_exports.csv", exports)
    if split == "val":
        write_csv(out / "late_search.csv", grid)
        plot(grid, out)
        write_json(lock, selected)


if __name__ == "__main__":
    main()
