"""Compare HSV, SIFT BoVW, end-to-end ResNet-18 and transfer ResNet-18 on matching test images."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
PJ2 = ROOT / "results" / "pj2"
DEFAULT_BASE = ROOT / "results" / "reproduction"
DATASETS = ("food101", "imagenette")
METHODS = ("hsv", "sift", "scratch", "transfer")
METHOD_NAMES = {"hsv": "HSV", "sift": "SIFT BoVW", "scratch": "ResNet-18 scratch",
                "transfer": "ResNet-18 transfer"}
PAIR_ORDER = (("hsv", "sift"), ("hsv", "scratch"), ("hsv", "transfer"),
              ("sift", "scratch"), ("sift", "transfer"), ("scratch", "transfer"))


def check(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write(path, rows, fields=None):
    check(bool(rows), "Refusing to write an empty table")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields or list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def labels_for(dataset):
    rows = read(DATA / f"{dataset}_labels.csv")
    rows.sort(key=lambda row: int(row["label_id"]))
    check([int(row["label_id"]) for row in rows] == list(range(len(rows))),
          f"{dataset}: label IDs must be consecutive")
    return [row["label"] for row in rows]


def manifest(dataset):
    labels = labels_for(dataset)
    rows = read(DATA / "splits" / f"{dataset}.csv")
    official = read(DATA / f"{dataset}_split.csv")
    test = [row for row in rows if row["split"] == "test"]
    check(test == [row for row in official if row["split"] == "test"],
          f"{dataset}: test order differs from the PJ2 manifest")
    for key in ("sample_id", "path"):
        check(len({row[key] for row in test}) == len(test), f"{dataset}: duplicate test {key}")
    check({row["label"] for row in test} == set(labels), f"{dataset}: missing test class")
    return labels, test


def load_paired(base, dataset):
    path = base / "evaluation" / f"{dataset}_paired.csv"
    check(path.is_file(), f"Missing paired predictions: {path}")
    rows = read(path)
    check(len(rows) == (1500 if dataset == "food101" else 3925),
          f"{dataset}: unexpected number of paired rows")
    return rows


def validate(rows, test, labels):
    check(len(rows) == len(test), "Prediction count differs from the test manifest")
    for row, expected in zip(rows, test):
        check(row["sample_id"] == expected["sample_id"] and row["y_true"] == expected["label"],
              "Prediction row differs from the test manifest or is out of order")
        for method in METHODS:
            check(row[method] in labels, f"Unknown predicted label in {method}")
    check(len({row["sample_id"] for row in rows}) == len(rows), "Duplicate sample ID")


def expected_scores(base, dataset):
    """Read the scores already published by PJ2 and Chapter 5."""
    result = {}
    for method, filename in (("hsv", "global_summary.csv"), ("sift", "local_summary.csv")):
        row = next(row for row in read(PJ2 / filename) if row["dataset"] == dataset)
        n = int(row["test_samples"])
        result[method] = {
            "n": n,
            "correct": round(float(row["accuracy"]) * n),
            "accuracy": float(row["accuracy"]),
            "macro_f1": float(row["macro_f1"]),
        }
    for row in read(base / "evaluation" / "summary.csv"):
        if row["dataset"] != dataset:
            continue
        result[row["method"]] = {
            "n": int(row["n"]),
            "correct": int(row["correct"]),
            "accuracy": float(row["accuracy"]),
            "macro_f1": float(row["macro_f1"]),
        }
    check(set(result) == set(METHODS), f"{dataset}: missing published scores")
    return result


def summarize(rows, labels):
    n = len(rows)
    scores, per_class, matrices = {}, [], {}
    for method in METHODS:
        matrix = Counter((row["y_true"], row[method]) for row in rows)
        matrices[method] = matrix
        correct = sum(matrix[label, label] for label in labels)
        f1_values = []
        for label_id, label in enumerate(labels):
            support = sum(matrix[label, other] for other in labels)
            predicted = sum(matrix[other, label] for other in labels)
            true_positive = matrix[label, label]
            precision = true_positive / predicted if predicted else 0.0
            recall = true_positive / support if support else 0.0
            f1 = 2 * true_positive / (support + predicted) if support + predicted else 0.0
            f1_values.append(f1)
            per_class.append({
                "method": method,
                "label_id": label_id,
                "label": label,
                "support": support,
                "predicted": predicted,
                "tp": true_positive,
                "precision": precision,
                "recall": recall,
                "f1": f1,
            })
        scores[method] = {
            "n": n,
            "correct": correct,
            "accuracy": correct / n,
            "macro_f1": sum(f1_values) / len(labels),
        }
    return scores, per_class, matrices


def pair_counts(rows, method_a, method_b):
    counts = Counter()
    for row in rows:
        a = row[method_a] == row["y_true"]
        b = row[method_b] == row["y_true"]
        if a and b:
            counts["both_correct"] += 1
        elif a:
            counts["only_a"] += 1
        elif b:
            counts["only_b"] += 1
        else:
            counts["both_wrong"] += 1
    return counts


def case_counts(rows):
    result = {
        "deep_both_correct_traditional_both_wrong": 0,
        "sift_only_correct": 0,
        "transfer_only_correct": 0,
        "all_wrong": 0,
    }
    for row in rows:
        truth = row["y_true"]
        hsv, sift = row["hsv"] == truth, row["sift"] == truth
        scratch, transfer = row["scratch"] == truth, row["transfer"] == truth
        if scratch and transfer and not hsv and not sift:
            result["deep_both_correct_traditional_both_wrong"] += 1
        if sift and not (hsv or scratch or transfer):
            result["sift_only_correct"] += 1
        if transfer and not (hsv or sift or scratch):
            result["transfer_only_correct"] += 1
        if not (hsv or sift or scratch or transfer):
            result["all_wrong"] += 1
    return result


def example_rows(rows, dataset):
    cases = (
        ("两种深度都正确，两种传统都错误",
         lambda row: row["scratch"] == row["y_true"] and row["transfer"] == row["y_true"]
         and row["hsv"] != row["y_true"] and row["sift"] != row["y_true"]),
        ("仅 SIFT 正确",
         lambda row: row["sift"] == row["y_true"]
         and all(row[method] != row["y_true"] for method in ("hsv", "scratch", "transfer"))),
        ("仅迁移正确",
         lambda row: row["transfer"] == row["y_true"]
         and all(row[method] != row["y_true"] for method in ("hsv", "sift", "scratch"))),
        ("四种方法都错误",
         lambda row: all(row[method] != row["y_true"] for method in METHODS)),
    )
    result = []
    for category, predicate in cases:
        match = next((row for row in rows if predicate(row)), None)
        if match:
            result.append({"dataset": dataset, "category": category, **match})
    return result


def plot_overall(summary_rows, path):
    from matplotlib.figure import Figure
    short = ["HSV", "SIFT", "Scratch", "Transfer"]
    names = ["HSV", "SIFT BoVW", "ResNet-18 scratch", "ResNet-18 transfer"]
    colors = ["#8FAFD0", "#4D7FB3", "#E2A05B", "#B84A3E"]
    fig = Figure(figsize=(10.4, 7.0))
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.93, bottom=0.17, hspace=0.34, wspace=0.18)
    for row, (dataset, title) in enumerate(zip(DATASETS, ("Food-101", "Imagenette"))):
        values = {item["method"]: item for item in summary_rows if item["dataset"] == dataset}
        for column, (metric, label) in enumerate((("accuracy", "Accuracy"), ("macro_f1", "Macro-F1"))):
            ax = axes[row, column]
            scores = [values[method][metric] for method in METHODS]
            ax.bar(range(len(METHODS)), scores, color=colors)
            for position, score in enumerate(scores):
                ax.text(position, score + 0.018, f"{score:.3f}", ha="center", va="bottom", fontsize=8)
            ax.set_title(f"{title} / {label}")
            ax.set_xticks(range(len(METHODS)), short, fontsize=8)
            ax.set_ylim(0, 1.12)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.18)
    handles = [axes[0, 0].patches[i] for i in range(len(METHODS))]
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.015),
               ncol=4, frameon=False)
    fig.savefig(path, dpi=190)
    return fig


def plot_per_class(per_class, dataset, labels, path):
    from matplotlib.figure import Figure
    rows = {(row["method"], row["label"]): row["f1"] for row in per_class
            if row["method"] in METHODS}
    short = ["HSV", "SIFT BoVW", "ResNet-18\nscratch", "ResNet-18\ntransfer"]
    colors = ["#8FAFD0", "#4D7FB3", "#E2A05B", "#B84A3E"]
    fig = Figure(figsize=(11.0, 5.8))
    ax = fig.subplots()
    fig.subplots_adjust(left=0.08, right=0.98, top=0.91, bottom=0.32)
    positions = list(range(len(labels)))
    width = 0.2
    for offset, method, name, color in zip((-1.5, -0.5, 0.5, 1.5), METHODS, short, colors):
        values = [rows[method, label] for label in labels]
        ax.bar([position + offset * width for position in positions], values, width,
               label=name, color=color)
    ax.set_xticks(positions, labels, rotation=30, ha="right", rotation_mode="anchor")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Per-class F1")
    ax.set_title("Food-101" if dataset == "food101" else "Imagenette")
    ax.grid(axis="y", alpha=0.18)
    handles, names = ax.get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", bbox_to_anchor=(0.5, 0.012),
               ncol=4, frameon=False)
    fig.savefig(path, dpi=190)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="Evaluation root containing results/evaluation/*_paired.csv")
    parser.add_argument("--out", type=Path,
                        help="Output directory; defaults to <base>/comparison")
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args()
    base = args.base.resolve()
    output = args.out or base / "comparison"
    output.mkdir(parents=True, exist_ok=True)
    output = output.resolve()

    summary_rows, class_rows, pair_rows, confusion_rows, examples = [], [], [], [], []
    summary = {}
    for dataset in DATASETS:
        labels, test = manifest(dataset)
        rows = load_paired(base, dataset)
        validate(rows, test, labels)
        scores, per_class, matrices = summarize(rows, labels)
        published = expected_scores(base, dataset)
        for method in METHODS:
            check(scores[method]["n"] == published[method]["n"],
                  f"{dataset}/{method}: test count differs from the published summary")
            check(scores[method]["correct"] == published[method]["correct"],
                  f"{dataset}/{method}: correct count differs from the published summary")
            check(math.isclose(scores[method]["accuracy"], published[method]["accuracy"],
                               rel_tol=0.0, abs_tol=1e-12),
                  f"{dataset}/{method}: accuracy differs from the published summary")
            check(math.isclose(scores[method]["macro_f1"], published[method]["macro_f1"],
                               rel_tol=0.0, abs_tol=1e-12),
                  f"{dataset}/{method}: Macro-F1 differs from the published summary")
        baseline = scores["sift"]
        for method in METHODS:
            row = {"dataset": dataset, "method": method, **scores[method],
                   "delta_accuracy": scores[method]["accuracy"] - baseline["accuracy"],
                   "delta_macro_f1": scores[method]["macro_f1"] - baseline["macro_f1"]}
            summary_rows.append(row)
        class_rows.extend({"dataset": dataset, **row} for row in per_class)
        for method_a, method_b in PAIR_ORDER:
            counts = pair_counts(rows, method_a, method_b)
            check(counts["only_b"] - counts["only_a"]
                  == scores[method_b]["correct"] - scores[method_a]["correct"],
                  f"{dataset}/{method_a}/{method_b}: paired counts do not reconcile")
            pair_rows.append({
                "dataset": dataset, "method_a": method_a, "method_b": method_b,
                "n": len(rows), **{key: counts[key] for key in
                                   ("both_correct", "only_a", "only_b", "both_wrong")},
                "delta_accuracy": scores[method_b]["accuracy"] - scores[method_a]["accuracy"],
                "delta_macro_f1": scores[method_b]["macro_f1"] - scores[method_a]["macro_f1"],
            })
        for method in METHODS:
            for (truth, predicted), count in sorted(
                    matrices[method].items(), key=lambda item: (-item[1], item[0])):
                if truth != predicted:
                    confusion_rows.append({
                        "dataset": dataset, "method": method, "truth": truth,
                        "predicted": predicted, "count": count,
                    })
        examples.extend(example_rows(rows, dataset))
        summary[dataset] = {
            "n": len(rows),
            "labels": labels,
            "published_verified": True,
            "metrics": scores,
            "cases": case_counts(rows),
        }

    write(output / "summary.csv", summary_rows)
    write(output / "per_class.csv", class_rows)
    write(output / "pairwise.csv", pair_rows)
    write(output / "confusions.csv", confusion_rows)
    write(output / "examples.csv", examples,
          ["dataset", "category", "sample_id", "y_true", "hsv", "sift", "scratch", "transfer"])
    save(output / "summary.json", summary)

    inputs = [base / "evaluation" / "summary.csv"] + [
        base / "evaluation" / f"{dataset}_paired.csv" for dataset in DATASETS
    ] + [PJ2 / "global_summary.csv", PJ2 / "local_summary.csv"]
    metadata = {
        "base": base.relative_to(ROOT).as_posix() if base.is_relative_to(ROOT) else str(base),
        "output": output.relative_to(ROOT).as_posix() if output.is_relative_to(ROOT) else str(output),
        "method_order": list(METHODS),
        "input_sha256": {path.relative_to(ROOT).as_posix(): digest(path)
                         for path in inputs if path.is_relative_to(ROOT)},
    }
    save(output / "metadata.json", metadata)

    if not args.no_figures:
        from matplotlib import use
        use("Agg")
        plot_overall(summary_rows, output / "overall_metrics.png")
        for dataset in DATASETS:
            labels = summary[dataset]["labels"]
            plot_per_class(class_rows, dataset, labels,
                           output / f"{dataset}_per_class_f1.png")

    for dataset in DATASETS:
        text = summary[dataset]
        print(dataset, text["n"], "samples; published summaries verified")
        for method in METHODS:
            score = text["metrics"][method]
            print(f'  {METHOD_NAMES[method]:20s} {score["correct"]:4d} {score["accuracy"]:.4f} '
                  f'{score["macro_f1"]:.4f}')
        print("  cases", text["cases"])
    print("wrote", output)


if __name__ == "__main__":
    main()
