"""Export frozen PJ3 scratch features and original classifier scores."""
import argparse
import csv
import hashlib
import json
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torchvision
from torch.utils.data import DataLoader

import handoff
from check_project import ROOT, DATA, PJ3, SIZES, manifest, read, require

sys.path.insert(0, str(PJ3 / "code"))
from dataset import CourseDataset, build_transform
from models import build_model

OUT = ROOT / "results/05"
CACHE = ROOT / "artifacts"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@torch.inference_mode()
def export(ds, args):
    rows, names = manifest(ds)
    path = args.weights / f"{ds}_scratch_best.pt"
    source = next(r for r in read(DATA / "checkpoints.csv")
                  if r["文件名"] == path.name and r["建议先联系"] == "竺钱成")
    require(digest(path) == source["SHA256"], f"Wrong PJ3 checkpoint: {ds}")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    require(list(ckpt["class_names"]) == names and ckpt["config"]["dataset"] == ds, "checkpoint labels")
    model = build_model(len(names), pretrained=False).eval().requires_grad_(False).to(args.device)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    # One deterministic loader, including the training split. No randomized augmentation.
    ordered = [r for split in ("val", "train", "test") for r in rows if r["split"] == split]
    data = CourseDataset(ordered, names, args.raw_root, build_transform("val"))
    loader = DataLoader(data, batch_size=64, shuffle=False, num_workers=args.workers)
    features, scores, ids, labels = [], [], [], []
    start = perf_counter()
    for images, targets, batch_ids in loader:
        x = images.to(args.device)
        pooled = model.backbone(x)
        logits = model.fc(pooled)
        if not features:
            torch.testing.assert_close(logits, model(x))
        features.append(pooled.cpu().numpy())
        scores.append(logits.cpu().numpy())
        ids.extend(batch_ids)
        labels.extend(names[i] for i in targets.tolist())
    elapsed = perf_counter() - start
    require(all(torch.equal(before[k], v) for k, v in model.state_dict().items()), "backbone changed")
    features, scores = np.concatenate(features), np.concatenate(scores)
    require(features.shape == (len(rows), 512), "pool shape")
    files = []
    for split in ("val", "train", "test"):
        mask = np.array([r["split"] == split for r in ordered])
        for key, kind, values in (("scratch", "feature", features), ("scratch_logits", "logits", scores)):
            if split == "train" and kind == "logits":
                continue
            dest = CACHE / ds / split / (key + ".npz")
            handoff.save(dest, ds, split, np.array(ids)[mask], np.array(labels)[mask], names, values[mask], kind)
            arr = handoff.load(dest, ds, split, kind)
            files.append(dict(path=dest.relative_to(ROOT).as_posix(), rows=len(arr), cols=arr.shape[1],
                              sha256=digest(dest)))
    print(ds, len(ids), round(elapsed, 2), flush=True)
    return dict(checkpoint=path.name, sha256=source["SHA256"], epoch=ckpt["epoch"],
                classes=names, seconds=elapsed, files=files, state_unchanged=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA / "raw")
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    torch.manual_seed(42)
    torch.set_num_threads(4)
    OUT.mkdir(exist_ok=True, parents=True)
    result = dict(python=platform.python_version(), torch=str(torch.__version__),
                  torchvision=str(torchvision.__version__), numpy=np.__version__, device=args.device,
                  hardware=torch.cuda.get_device_name() if args.device == "cuda" else platform.processor(),
                  workers=args.workers, batch_size=64, transform="PJ3 build_transform(val), all splits",
                  seed=42, datasets={ds: export(ds, args) for ds in SIZES})
    (OUT / "export.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
