"""Train a linear head on a frozen ImageNet-pretrained ResNet-18 for each PJ3 split."""
import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path
from time import perf_counter

ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def snapshot(module):
    return {name: value.detach().cpu().clone() for name, value in module.state_dict().items()}


def verify_freeze_state(model, backbone_before, head_before, optimizer_param_ids, *, require_head_changed):
    """Verify frozen backbone parameters, gradients, BatchNorm mode, and buffers."""
    from torch import nn

    bn_layers = [module for module in model.backbone.modules() if isinstance(module, nn.BatchNorm2d)]
    if not bn_layers:
        raise RuntimeError("Expected BatchNorm2d layers in ResNet-18 backbone")
    if not model.fc.training:
        raise RuntimeError("Linear head should be in train mode during training check")
    if model.backbone.training or any(layer.training for layer in bn_layers):
        raise RuntimeError("Frozen backbone or BatchNorm2d switched to train mode")

    backbone_param_ids = {id(p) for p in model.backbone.parameters()}
    head_param_ids = {id(p) for p in model.fc.parameters()}
    if optimizer_param_ids != head_param_ids or (optimizer_param_ids & backbone_param_ids):
        raise RuntimeError("Optimizer must contain only linear head parameters")

    for name, param in model.backbone.named_parameters():
        if param.requires_grad or param.grad is not None:
            raise RuntimeError(f"Frozen backbone parameter became trainable or got grad: {name}")
    for name, param in model.fc.named_parameters():
        if not param.requires_grad:
            raise RuntimeError(f"Linear head parameter is not trainable: {name}")

    import torch

    changed_params = [
        name for name, param in model.backbone.named_parameters()
        if not torch.equal(backbone_before[name], param.detach().cpu())
    ]
    changed_buffers = [
        name for name, buf in model.backbone.named_buffers()
        if not torch.equal(backbone_before[name], buf.detach().cpu())
    ]
    head_changed = all(
        not torch.equal(head_before[name], param.detach().cpu())
        for name, param in model.fc.named_parameters()
    )
    if changed_params:
        raise RuntimeError(f"Frozen backbone parameters changed: {changed_params[:5]}")
    if changed_buffers:
        raise RuntimeError(f"Frozen backbone buffers changed: {changed_buffers[:5]}")
    if require_head_changed and not head_changed:
        raise RuntimeError("Linear head parameters did not update during training")

    return {
        "backbone_training_mode": model.backbone.training,
        "head_training_mode": model.fc.training,
        "batchnorm_layers": len(bn_layers),
        "batchnorm_layers_in_eval": sum(not layer.training for layer in bn_layers),
        "backbone_param_tensors_total": sum(1 for _ in model.backbone.parameters()),
        "backbone_param_tensors_with_grad": sum(
            1 for p in model.backbone.parameters() if p.grad is not None
        ),
        "backbone_param_tensors_changed": len(changed_params),
        "backbone_buffers_total": sum(1 for _ in model.backbone.buffers()),
        "backbone_buffers_changed": len(changed_buffers),
        "head_weight_and_bias_changed": head_changed,
    }


def epoch_pass(model, loader, device, optimizer=None, *, verify_bn=False):
    import torch
    from torch import nn

    training = optimizer is not None
    model.train(training)
    if training and verify_bn:
        if model.backbone.training or any(
            m.training for m in model.backbone.modules() if isinstance(m, nn.BatchNorm2d)
        ):
            raise RuntimeError("Frozen backbone/BatchNorm entered train mode after model.train(True)")
    classes = model.fc.out_features
    counts = torch.zeros(classes * classes, dtype=torch.long, device=device)
    loss_sum = torch.zeros((), device=device)
    criterion = nn.CrossEntropyLoss()
    use_channels_last = device.type == "cuda"
    with torch.set_grad_enabled(training):
        for images, targets, _ in loader:
            if use_channels_last:
                images = images.to(device, non_blocking=True, memory_format=torch.channels_last)
            else:
                images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                # Keep backbone forward outside autograd while keeping fc trainable.
                with torch.no_grad():
                    features = model.backbone(images)
                logits = model.fc(features)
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
    f1 = 2 * matrix.diag() / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return loss_sum.item() / n, matrix.trace().item() / n, f1.mean().item()


def plot_history(rows, best_epoch, path):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9, 3.25), layout="constrained")
    axes = fig.subplots(1, 2)
    epochs = [int(r["epoch"]) for r in rows]
    for ax, metric, title in zip(axes, ("loss", "macro_f1"), ("Cross-entropy", "Macro-F1")):
        for split, color in (("train", "#20557d"), ("val", "#b74d21")):
            ax.plot(
                epochs,
                [float(r[f"{split}_{metric}"]) for r in rows],
                marker="o",
                markersize=4,
                label=split,
                color=color,
            )
        ax.axvline(best_epoch, linestyle=":", color="#505050", label=f"Selected epoch {best_epoch}")
        ax.set(xlabel="Epoch", ylabel=title, xticks=epochs)
        ax.grid(alpha=0.2)
    axes[0].legend(frameon=False, fontsize=8)
    fig.savefig(path, dpi=180)


def plot_from_results(dataset):
    output = ROOT / "results" / "transfer" / dataset
    summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
    with (output / "history.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    plot_history(rows, int(summary["best"]["epoch"]), output / "curves.png")
    print(dataset, "saved", output / "curves.png", flush=True)


def verify_checkpoint_reload(checkpoint_path, class_names, device):
    import torch
    from models import build_model

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if tuple(ckpt["class_names"]) != tuple(class_names):
        raise RuntimeError("Checkpoint class_names mismatch")
    restored = build_model(len(class_names), pretrained=False, freeze_backbone=True)
    restored.load_state_dict(ckpt["model_state_dict"], strict=True)
    restored.to(device).eval()
    return True


def train(dataset, args):
    import torch
    import torchvision
    from torch.utils.data import DataLoader

    from dataset import DATA_DIR, build_dataloaders
    from models import build_model, count_parameters

    torch.manual_seed(SEED)
    device = torch.device(args.device)
    cuda = device.type == "cuda"
    if cuda and not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA training requires BF16 support. Use --device cpu otherwise.")
    loaders, names = build_dataloaders(
        dataset, raw_root=args.raw_root, batch_size=args.batch_size, seed=SEED,
        splits=("train", "val"), pin_memory=cuda, num_workers=args.workers,
    )
    if args.workers:
        base = loaders["train"]
        loaders["train"] = DataLoader(
            base.dataset, batch_sampler=base.batch_sampler, generator=base.generator,
            num_workers=args.workers, persistent_workers=True, pin_memory=cuda,
        )
        base = loaders["val"]
        loaders["val"] = DataLoader(
            base.dataset, batch_sampler=base.batch_sampler, generator=base.generator,
            num_workers=min(2, args.workers), persistent_workers=True, pin_memory=cuda,
        )

    model = build_model(len(names), pretrained=True, freeze_backbone=True)
    if cuda:
        model.to(device, memory_format=torch.channels_last)
    else:
        model.to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    optimizer_param_ids = {id(p) for group in optimizer.param_groups for p in group["params"]}
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs, eta_min=args.eta_min
    )

    backbone_before = snapshot(model.backbone)
    head_before = snapshot(model.fc)
    # Explicitly verify eval -> train transition does not unfreeze backbone BatchNorm.
    model.eval()
    model.train()
    pre_check = verify_freeze_state(
        model, backbone_before, head_before, optimizer_param_ids, require_head_changed=False
    )

    output = ROOT / "results" / "transfer" / dataset
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = ROOT / "runs" / f"{dataset}_transfer_best.pt"
    checkpoint.parent.mkdir(exist_ok=True)
    config = dict(
        dataset=dataset, class_names=names, seed=SEED, epochs=args.epochs, batch_size=args.batch_size,
        num_workers={k: v.num_workers for k, v in loaders.items()},
        samples={k: len(v.dataset) for k, v in loaders.items()},
        model="ResNet-18", weights="IMAGENET1K_V1", pretrained=True, freeze_backbone=True,
        parameters=count_parameters(model), loss="CrossEntropyLoss", optimizer="AdamW",
        optimizer_param_count=sum(p.numel() for p in trainable_params),
        lr=args.lr, weight_decay=args.weight_decay, scheduler="CosineAnnealingLR", eta_min=args.eta_min,
        precision="BF16 autocast" if cuda else "FP32", device=str(device),
        threads=torch.get_num_threads(),
        hardware=torch.cuda.get_device_name() if cuda else (platform.processor() or platform.machine()),
        python=platform.python_version(), torch=str(torch.__version__),
        torchvision=str(torchvision.__version__), cuda=torch.version.cuda,
        split_sha256=hashlib.sha256((DATA_DIR / "splits" / f"{dataset}.csv").read_bytes()).hexdigest(),
        checkpoint=checkpoint.relative_to(ROOT).as_posix(), selection="max val_macro_f1, earliest tie",
    )
    best = None
    rows = []
    epoch_checks_passed = 0
    for epoch in range(1, args.epochs + 1):
        started = perf_counter()
        row = dict(epoch=epoch, lr=optimizer.param_groups[0]["lr"])
        for split, loader in loaders.items():
            values = epoch_pass(
                model, loader, device, optimizer if split == "train" else None,
                verify_bn=(split == "train"),
            )
            for metric, value in zip(("loss", "accuracy", "macro_f1"), values):
                row[f"{split}_{metric}"] = value
        row["seconds"] = perf_counter() - started
        rows.append(row)
        scheduler.step()

        model.eval()
        model.train()
        post_check = verify_freeze_state(
            model, backbone_before, head_before, optimizer_param_ids, require_head_changed=True
        )
        epoch_checks_passed += 1

        if best is None or row["val_macro_f1"] > best["val_macro_f1"]:
            best = row
            temporary = checkpoint.with_suffix(".tmp.pt")
            torch.save(
                dict(
                    model_state_dict=model.state_dict(),
                    class_names=names,
                    epoch=epoch,
                    val_macro_f1=best["val_macro_f1"],
                    config=config,
                ),
                temporary,
            )
            temporary.replace(checkpoint)

        print(
            dataset, epoch,
            "train F1", round(row["train_macro_f1"], 5),
            "val F1", round(row["val_macro_f1"], 5),
            "val Acc", round(row["val_accuracy"], 5),
            "seconds", round(row["seconds"], 2),
            flush=True,
        )
        with (output / "history.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)

    reload_ok = verify_checkpoint_reload(checkpoint, names, device)
    integrity_check = dict(
        status="passed",
        pre_train_check=pre_check,
        post_train_check=post_check,
        epoch_checks_passed=epoch_checks_passed,
        offline_reload_strict_ok=reload_ok,
    )
    summary = dict(
        config,
        best=best,
        integrity_check=integrity_check,
        checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if not args.no_plot:
        plot_history(rows, best["epoch"], output / "curves.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--eta-min", type=float, default=1e-5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    parser.add_argument("--dataset", choices=("food101", "imagenette"))
    parser.add_argument("--no-plot", action="store_true", help="Skip matplotlib plotting")
    parser.add_argument("--plot-only", action="store_true", help="Render curves.png from existing results")
    args = parser.parse_args()
    if args.epochs < 1 or args.workers < 0 or args.batch_size < 1 or args.threads < 1:
        parser.error("Use positive epochs/batch-size/threads and nonnegative workers")
    targets = [args.dataset] if args.dataset else ["food101", "imagenette"]
    if args.plot_only:
        for dataset in targets:
            plot_from_results(dataset)
        return
    import torch

    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(args.threads)
    for dataset in targets:
        train(dataset, args)


if __name__ == "__main__":
    main()
