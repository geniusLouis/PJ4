"""Train a separate randomly initialized ResNet-18 on each PJ3 training split."""
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader

from dataset import DATASETS, DATA_DIR, build_dataloaders
from models import build_model, count_parameters

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def epoch_pass(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    classes = model.fc.out_features
    counts = torch.zeros(classes * classes, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    criterion = nn.CrossEntropyLoss()
    with torch.set_grad_enabled(training):
        for images, targets, _ in loader:
            images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach() * len(targets)
            indices = targets * classes + logits.detach().argmax(1)
            counts.scatter_add_(0, indices, torch.ones_like(indices))
    matrix = counts.reshape(classes, classes).cpu().double()
    n = int(matrix.sum())
    if n != len(loader.dataset) or not math.isfinite(loss_sum.item()):
        raise RuntimeError("Incomplete epoch or nonfinite loss")
    # Each class F1 is 2 TP / (true count + predicted count).
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return loss_sum.item() / n, matrix.trace().item() / n, f1.mean().item()


def plot_history(rows, best_epoch, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 3.25), layout="constrained")
    axes = fig.subplots(1, 2)
    epochs = [r["epoch"] for r in rows]
    for ax, metric, title in zip(axes, ("loss", "macro_f1"), ("Cross-entropy", "Macro-F1")):
        for split, color in (("train", "#20557d"), ("val", "#b74d21")):
            ax.plot(epochs, [r[f"{split}_{metric}"] for r in rows],
                    marker="o", markersize=4, label=split, color=color)
        ax.axvline(best_epoch, linestyle=":", color="#505050", label=f"Selected epoch {best_epoch}")
        ax.set(xlabel="Epoch", ylabel=title, xticks=epochs)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)


def train(dataset, args):
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA training requires BF16 support. Use --device cpu otherwise.")
    loaders, names = build_dataloaders(
        dataset, raw_root=args.raw_root, batch_size=64, seed=SEED,
        splits=("train", "val"), pin_memory=cuda, num_workers=args.workers,
    )
    if args.workers:
        # Reuse the chapter 1 datasets and sampler, keeping Windows workers alive.
        base = loaders["train"]
        loaders["train"] = DataLoader(
            base.dataset, batch_sampler=base.batch_sampler, generator=base.generator,
            num_workers=args.workers, persistent_workers=True, pin_memory=cuda,
        )
        # Validation is deterministic; keep a smaller persistent worker pool.
        base = loaders["val"]
        loaders["val"] = DataLoader(
            base.dataset, batch_sampler=base.batch_sampler, generator=base.generator,
            num_workers=min(2, args.workers), persistent_workers=True, pin_memory=cuda,
        )
    model = build_model(len(names), pretrained=False, freeze_backbone=False)
    model.to(device, memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
    output = ROOT / "results" / "end_to_end" / dataset
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "runs" / f"{dataset}_scratch_best.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    config = dict(
        dataset=dataset, class_names=names, seed=SEED, epochs=args.epochs, batch_size=64,
        num_workers={k: v.num_workers for k, v in loaders.items()},
        samples={k: len(v.dataset) for k, v in loaders.items()},
        model="ResNet-18", pretrained=False, freeze_backbone=False,
        parameters=count_parameters(model), loss="CrossEntropyLoss", optimizer="AdamW",
        lr=0.001, weight_decay=0.01, scheduler="CosineAnnealingLR", eta_min=1e-5,
        precision="BF16 autocast" if cuda else "FP32", device=str(device),
        hardware=torch.cuda.get_device_name() if cuda else platform.processor(),
        python=platform.python_version(), torch=str(torch.__version__),
        torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
        split_sha256=hashlib.sha256((DATA_DIR / "splits" / f"{dataset}.csv").read_bytes()).hexdigest(),
        checkpoint=checkpoint.relative_to(ROOT).as_posix(), selection="max val_macro_f1, earliest tie",
    )
    best = None
    rows = []
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"])
        for split, loader in loaders.items():
            values = epoch_pass(model, loader, device, optimizer if split == "train" else None)
            for metric, value in zip(("loss", "accuracy", "macro_f1"), values):
                row[f"{split}_{metric}"] = value
        row["seconds"] = perf_counter() - started
        rows.append(row)
        scheduler.step()
        if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
            best = row
            temporary = checkpoint.with_suffix(".tmp.pt")
            torch.save(dict(model_state_dict=model.state_dict(), class_names=names,
                            epoch=epoch, val_macro_f1=best["val_macro_f1"], config=config), temporary)
            temporary.replace(checkpoint)
        print(dataset, epoch, "val F1", round(row["val_macro_f1"], 5),
              "seconds", round(row["seconds"], 2), flush=True)
        with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(config, best=best, checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    plot_history(rows, best["epoch"], output / "curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dataset", choices=DATASETS)
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0:
        parser.error("Use positive epochs and nonnegative workers")
    torch.set_num_threads(4)
    for dataset in ([args.dataset] if args.dataset else DATASETS):
        train(dataset, args)


if __name__ == "__main__":
    main()
