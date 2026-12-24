"""ResNet-18 models for PJ3 and a reproducible, single-batch training check."""
import argparse
import json
import platform
from pathlib import Path

import torch
import torchvision
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


class ImageClassifier(nn.Module):
    """Expose the pooled 512-D features and keep frozen BatchNorm buffers fixed."""

    def __init__(self, num_classes, *, pretrained, freeze_backbone):
        super().__init__()
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.backbone = resnet18(weights=weights)
        feature_dim = self.backbone.fc.in_features
        self.backbone.fc = nn.Identity()
        self.fc = nn.Linear(feature_dim, num_classes)
        self.freeze_backbone = freeze_backbone
        if freeze_backbone:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_backbone:
            self.backbone.eval()
        return self

    def forward(self, images):
        return self.fc(self.backbone(images))


def build_model(num_classes, *, pretrained=False, freeze_backbone=None):
    """Default: train from scratch. pretrained=True defaults to a frozen backbone.

    To restore a complete transfer checkpoint offline, use pretrained=False,
    freeze_backbone=True and load the saved state_dict before inference.
    """
    if freeze_backbone is None:
        freeze_backbone = pretrained
    return ImageClassifier(num_classes, pretrained=pretrained, freeze_backbone=freeze_backbone)


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable, "frozen": total - trainable}


def snapshot(module):
    return {name: value.detach().clone() for name, value in module.state_dict().items()}


def check_batch(images, targets, num_classes, pretrained):
    model = build_model(num_classes, pretrained=pretrained)
    # A validation pass followed by train() must not unfreeze BatchNorm.
    model.eval()
    model.train()
    bn = [layer for layer in model.modules() if isinstance(layer, nn.BatchNorm2d)]
    if not model.fc.training or any(layer.training == pretrained for layer in bn):
        raise RuntimeError("Incorrect training mode after eval/train transition")
    old_backbone = snapshot(model.backbone)
    old_head = snapshot(model.fc)
    optimizer = torch.optim.SGD((p for p in model.parameters() if p.requires_grad), lr=0.01)
    optimizer.zero_grad(set_to_none=True)
    features = model.backbone(images)
    logits = model.fc(features)
    if features.shape != (len(images), 512) or logits.shape != (len(images), num_classes):
        raise RuntimeError("Unexpected feature or output shape")
    loss = nn.CrossEntropyLoss()(logits, targets)
    if not torch.isfinite(loss):
        raise RuntimeError("Non-finite loss")
    loss.backward()
    for name, param in model.named_parameters():
        expected = not pretrained or name.startswith("fc.")
        if param.requires_grad != expected or (param.grad is not None) != expected:
            raise RuntimeError(f"Unexpected gradient status: {name}")
        if expected and not torch.isfinite(param.grad).all():
            raise RuntimeError(f"Non-finite gradient: {name}")
    optimizer.step()
    changed_params = [name for name, p in model.backbone.named_parameters()
                      if not torch.equal(old_backbone[name], p)]
    changed_buffers = [name for name, b in model.backbone.named_buffers()
                       if not torch.equal(old_backbone[name], b)]
    head_changed = all(not torch.equal(old_head[name], p) for name, p in model.fc.named_parameters())
    if not head_changed or bool(changed_params) == pretrained or bool(changed_buffers) == pretrained:
        raise RuntimeError("Unexpected parameter or BatchNorm update")
    model.eval()
    with torch.no_grad():
        output = model(images)
        if output.shape != logits.shape or not torch.isfinite(output).all():
            raise RuntimeError("Invalid inference output")
    return {
        "mode": "transfer" if pretrained else "scratch",
        "weights": "IMAGENET1K_V1" if pretrained else None,
        "parameters": count_parameters(model),
        "features": list(features.shape), "logits": list(logits.shape),
        "initial_cross_entropy": loss.item(),
        "batchnorm_layers": len(bn),
        "backbone_parameter_tensors_changed": len(changed_params),
        "backbone_buffers_changed": len(changed_buffers),
        "head_weight_and_bias_changed": head_changed,
        "gradient_check": "passed", "inference_check": "passed",
    }


def main():
    from dataset import DATASETS, build_dataloaders

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, help="Override data/raw for an existing PJ2 copy")
    args = parser.parse_args()
    torch.set_num_threads(4)
    seed = 42
    report = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__), "device": "cpu", "threads": 4,
        "seed": seed, "num_workers": 0, "batch_size": 4, "split": "train",
        "optimizer": "SGD", "learning_rate": 0.01, "steps_per_model": 1,
        "datasets": {},
    }
    for dataset in DATASETS:
        torch.manual_seed(seed)
        loaders, names = build_dataloaders(dataset, raw_root=args.raw_root, splits=("train",),
                                           batch_size=4, num_workers=0, seed=seed)
        images, targets, ids = next(iter(loaders["train"]))
        checks = []
        for pretrained in (False, True):
            torch.manual_seed(seed)
            result = check_batch(images, targets, len(names), pretrained)
            checks.append(result)
            print(dataset, result["mode"], result["logits"], result["parameters"], flush=True)
        report["datasets"][dataset] = {
            "class_names": names, "sample_ids": ids, "targets": targets.tolist(),
            "input": list(images.shape), "checks": checks,
        }
    path = Path(__file__).resolve().parents[1] / "results" / "models" / "checks.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
