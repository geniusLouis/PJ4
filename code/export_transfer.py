"""Chapter 4. Export frozen PJ3 transfer-learning layer3/layer4 features and original logits."""

import argparse
import hashlib
import platform
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torch.utils.data import DataLoader

import handoff
from check_project import DATA, PJ3, ROOT, SIZES, SPLITS, manifest, read, require
from prepare_protocol import sha, write_csv, write_json

PJ3_CODE = PJ3 / "code"
if str(PJ3_CODE) not in sys.path:
    sys.path.insert(0, str(PJ3_CODE))

from dataset import CourseDataset, build_transform  # noqa: E402
from models import build_model, count_parameters  # noqa: E402


def snapshot(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def lookup_checkpoint_source(digest):
    for row in read(DATA / "checkpoints.csv"):
        if row["SHA256"] == digest:
            return f"{row['来源']} ({row['建议先联系']})"
    return "UNKNOWN"


def extract_multilevel(model, images):
    """Run explicit forward pass through ResNet-18 backbone up to layer3, layer4, and fc."""
    bb = model.backbone
    x = bb.conv1(images)
    x = bb.bn1(x)
    x = bb.relu(x)
    x = bb.maxpool(x)
    x = bb.layer1(x)
    x = bb.layer2(x)
    x = bb.layer3(x)
    feat_l3 = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    x = bb.layer4(x)
    feat_l4 = F.adaptive_avg_pool2d(x, (1, 1)).flatten(1)
    logits = model.fc(feat_l4)
    return feat_l3, feat_l4, logits


def compute_metrics(logits, labels, class_names):
    y_true = np.array([class_names.index(lbl) for lbl in labels], dtype=np.int64)
    y_pred = logits.argmax(axis=1)
    k = len(class_names)
    cm = np.bincount(k * y_true + y_pred, minlength=k * k).reshape(k, k)
    correct = int(cm.trace())
    n = int(cm.sum())
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.where(denom > 0, 2.0 * cm.diagonal() / denom, 0.0)
    return {
        "n": n,
        "correct": correct,
        "accuracy": float(correct / n),
        "macro_f1": float(f1.mean()),
    }


def export_dataset(dataset, args, device):
    rows, class_names = manifest(dataset)
    ckpt_path = args.weights / f"{dataset}_transfer_best.pt"
    require(ckpt_path.is_file(), f"Checkpoint not found: {ckpt_path}")
    ckpt_sha = sha(ckpt_path)
    ckpt_source = lookup_checkpoint_source(ckpt_sha)

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    require(tuple(ckpt["class_names"]) == tuple(class_names), f"{dataset}: checkpoint class_names mismatch")

    model = build_model(len(class_names), pretrained=False, freeze_backbone=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.to(device)
    model.eval()

    bn_layers = [m for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d)]
    require(len(bn_layers) == 20, f"Expected 20 BatchNorm2d layers, got {len(bn_layers)}")
    require(not model.backbone.training and all(not m.training for m in bn_layers), "Backbone/BN not in eval mode")

    backbone_before = snapshot(model.backbone)
    fc_before = snapshot(model.fc)
    # Deterministic val/test transform for ALL splits (including train), no random crop, no shuffle.
    transform = build_transform("val")

    file_records = []
    split_summary = {}
    consistency_max_l4_diff = 0.0
    consistency_max_logit_diff = 0.0

    for split in args.splits:
        subset = [r for r in rows if r["split"] == split]
        ds_obj = CourseDataset(subset, class_names, args.raw_root, transform)
        loader = DataLoader(
            ds_obj,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.workers,
            drop_last=False,
            pin_memory=(device.type == "cuda"),
        )

        ids_all, labels_all = [], []
        l3_chunks, l4_chunks, logit_chunks = [], [], []
        t0 = perf_counter()
        checked_first = False
        with torch.inference_mode():
            for images, targets, sample_ids in loader:
                images = images.to(device, non_blocking=(device.type == "cuda"))
                f3, f4, logits = extract_multilevel(model, images)
                if not checked_first:
                    ref_f4 = model.backbone(images)
                    ref_logits = model(images)
                    consistency_max_l4_diff = max(
                        consistency_max_l4_diff, float((f4 - ref_f4).abs().max().item())
                    )
                    consistency_max_logit_diff = max(
                        consistency_max_logit_diff, float((logits - ref_logits).abs().max().item())
                    )
                    require(
                        torch.allclose(f4, ref_f4, atol=1e-6),
                        f"{dataset}/{split}: explicit layer4 differs from model.backbone",
                    )
                    require(
                        torch.allclose(logits, ref_logits, atol=1e-6),
                        f"{dataset}/{split}: explicit logits differ from model(images)",
                    )
                    checked_first = True

                l3_chunks.append(f3.cpu().numpy().astype(np.float32, copy=False))
                l4_chunks.append(f4.cpu().numpy().astype(np.float32, copy=False))
                logit_chunks.append(logits.cpu().numpy().astype(np.float32, copy=False))
                ids_all.extend(sample_ids)
                labels_all.extend(class_names[int(t)] for t in targets)

        elapsed = perf_counter() - t0
        mat_l3 = np.concatenate(l3_chunks, axis=0)
        mat_l4 = np.concatenate(l4_chunks, axis=0)
        mat_logits = np.concatenate(logit_chunks, axis=0)

        require(mat_l3.shape == (len(subset), 256), f"{dataset}/{split}: unexpected l3 shape {mat_l3.shape}")
        require(mat_l4.shape == (len(subset), 512), f"{dataset}/{split}: unexpected l4 shape {mat_l4.shape}")
        require(
            mat_logits.shape == (len(subset), len(class_names)),
            f"{dataset}/{split}: unexpected logits shape {mat_logits.shape}",
        )

        out_dir = args.artifacts / dataset / split
        exports = [
            ("transfer_l3.npz", mat_l3, "feature"),
            ("transfer_l4.npz", mat_l4, "feature"),
        ]
        if split in ("val", "test"):
            exports.append(("transfer_logits.npz", mat_logits, "logits"))

        for fname, mat, kind in exports:
            out_path = out_dir / fname
            handoff.save(out_path, dataset, split, ids_all, labels_all, class_names, mat, kind)
            reloaded = handoff.load(out_path, dataset, split, kind)
            require(reloaded.shape == mat.shape, f"{out_path}: reload shape mismatch")
            file_records.append(
                {
                    "dataset": dataset,
                    "split": split,
                    "filename": fname,
                    "relative_path": f"artifacts/{dataset}/{split}/{fname}",
                    "kind": kind,
                    "rows": int(mat.shape[0]),
                    "cols": int(mat.shape[1]),
                    "bytes": int(out_path.stat().st_size),
                    "sha256": sha(out_path),
                    "extract_seconds": round(elapsed, 4),
                }
            )

        metrics = compute_metrics(mat_logits, labels_all, class_names)
        split_summary[split] = {
            "samples": len(subset),
            "extract_seconds": elapsed,
            "images_per_second": len(subset) / elapsed if elapsed > 0 else 0.0,
            "orig_transfer_metrics": metrics,
            "l3_mean": float(mat_l3.mean()),
            "l3_std": float(mat_l3.std()),
            "l4_mean": float(mat_l4.mean()),
            "l4_std": float(mat_l4.std()),
        }
        print(
            f"[export] {dataset}/{split} n={len(subset)} "
            f"orig_acc={metrics['accuracy']:.4f} orig_f1={metrics['macro_f1']:.4f} "
            f"time={elapsed:.2f}s",
            flush=True,
        )

    # Verify backbone parameters and BatchNorm buffers did not change at all.
    changed_params = [
        name for name, p in model.backbone.named_parameters()
        if not torch.equal(backbone_before[name], p.detach().cpu())
    ]
    changed_buffers = [
        name for name, b in model.backbone.named_buffers()
        if not torch.equal(backbone_before[name], b.detach().cpu())
    ]
    changed_fc = [
        name for name, p in model.fc.named_parameters()
        if not torch.equal(fc_before[name], p.detach().cpu())
    ]
    require(not changed_params, f"{dataset}: backbone parameters changed: {changed_params[:5]}")
    require(not changed_buffers, f"{dataset}: backbone buffers changed: {changed_buffers[:5]}")
    require(not changed_fc, f"{dataset}: fc parameters changed: {changed_fc[:5]}")

    summary = {
        "dataset": dataset,
        "class_names": list(class_names),
        "checkpoint_file": ckpt_path.name,
        "checkpoint_sha256": ckpt_sha,
        "checkpoint_source": ckpt_source,
        "checkpoint_epoch": int(ckpt.get("epoch", -1)),
        "checkpoint_recorded_val_macro_f1": float(ckpt.get("val_macro_f1", float("nan"))),
        "parameters": count_parameters(model),
        "transform": "PJ3 build_transform('val') -> Resize(256, bilinear, antialias=True) + CenterCrop(224) + ImageNet Normalize",
        "shuffle": False,
        "inference_mode": True,
        "bn_audit": {
            "batchnorm_layers": len(bn_layers),
            "batchnorm_all_eval": True,
            "backbone_param_tensors_total": sum(1 for _ in model.backbone.parameters()),
            "backbone_param_tensors_changed": len(changed_params),
            "backbone_buffers_total": sum(1 for _ in model.backbone.buffers()),
            "backbone_buffers_changed": len(changed_buffers),
            "explicit_vs_backbone_l4_max_abs_diff": consistency_max_l4_diff,
            "explicit_vs_model_logits_max_abs_diff": consistency_max_logit_diff,
        },
        "splits": split_summary,
    }
    return summary, file_records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=DATA / "raw")
    parser.add_argument("--weights", type=Path, required=True, help="Directory with *_transfer_best.pt")
    parser.add_argument("--dataset", choices=tuple(SIZES), default=None)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/04")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    datasets = [args.dataset] if args.dataset else list(SIZES)
    all_summaries = {}
    all_files = []
    for ds in datasets:
        ds_summary, ds_files = export_dataset(ds, args, device)
        all_summaries[ds] = ds_summary
        all_files.extend(ds_files)

    env_info = {
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "numpy": str(np.__version__),
        "device": str(device),
        "threads": torch.get_num_threads() if device.type == "cpu" else None,
        "hardware": torch.cuda.get_device_name() if device.type == "cuda" else (platform.processor() or platform.machine()),
        "batch_size": args.batch_size,
        "workers": args.workers,
    }
    write_json(args.out / "export_summary.json", {"environment": env_info, "datasets": all_summaries})
    write_csv(args.out / "export_files.csv", all_files)
    print(f"Export complete. Wrote {len(all_files)} NPZ files and metadata to {args.out}")


if __name__ == "__main__":
    main()
