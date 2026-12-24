"""Split the PJ2 training pool by class, preserving the official test rows."""
import csv
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"


def main():
    output = DATA / "splits"
    output.mkdir(exist_ok=True)
    for dataset in ("food101", "imagenette"):
        with (DATA / f"{dataset}_split.csv").open(newline="", encoding="utf-8") as stream:
            reader = csv.DictReader(stream)
            fields = reader.fieldnames
            rows = list(reader)
        if len({row["sample_id"] for row in rows}) != len(rows):
            raise ValueError(f"{dataset}: duplicate IDs")
        groups = defaultdict(list)
        for row in rows:
            if row["split"] == "train":
                groups[row["label"]].append(row["sample_id"])
            elif row["split"] != "test":
                raise ValueError(f"{dataset}: unexpected split")
        rng = random.Random(42)
        validation = set()
        for label in sorted(groups):
            members = sorted(groups[label])
            validation.update(rng.sample(members, round(len(members) * 0.15)))
        for row in rows:
            if row["sample_id"] in validation:
                row["split"] = "val"
        with (output / f"{dataset}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
        print(dataset, dict(Counter(row["split"] for row in rows)))


if __name__ == "__main__":
    main()
