"""Manifest-driven PyTorch input pipelines for PJ3."""
import csv
from pathlib import Path, PurePosixPath

import torch
from PIL import Image, ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASETS = ("food101", "imagenette")
SPLITS = ("train", "val", "test")
IMAGE_SIZE = 224
EVAL_RESIZE = 256
RGB_MEAN = (0.485, 0.456, 0.406)
RGB_STD = (0.229, 0.224, 0.225)
CROP_SCALE = (0.72, 1.0)
CROP_RATIO = (0.75, 4 / 3)
FLIP_PROBABILITY = 0.5


def load_manifest(dataset, data_dir=DATA_DIR):
    """Return fixed split rows and class names in numeric label-ID order."""
    if dataset not in DATASETS:
        raise ValueError(f"Unknown dataset {dataset!r}; expected one of {DATASETS}")
    data_dir = Path(data_dir)
    with (data_dir / f"{dataset}_labels.csv").open(encoding="utf-8", newline="") as stream:
        labels = sorted(csv.DictReader(stream), key=lambda row: int(row["label_id"]))
    class_names = tuple(row["label"] for row in labels)
    if ([int(row["label_id"]) for row in labels] != list(range(len(labels)))
            or len(set(class_names)) != len(class_names) or not class_names):
        raise ValueError(f"{dataset}: labels must be unique with contiguous IDs from 0")

    with (data_dir / "splits" / f"{dataset}.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if len({row["sample_id"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset}: duplicate sample IDs")
    if len({row["path"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset}: duplicate image paths")
    class_set = set(class_names)
    for row in rows:
        path = PurePosixPath(row["path"])
        if (row["split"] not in SPLITS or row["label"] not in class_set
                or not row["sample_id"] or not path.parts or path.is_absolute()
                or ".." in path.parts or "\\" in row["path"]):
            raise ValueError(f"{dataset}: invalid manifest row {row!r}")
    if any({row["label"] for row in rows if row["split"] == split} != class_set
           for split in SPLITS):
        raise ValueError(f"{dataset}: each split must contain every class")
    return rows, class_names


def open_rgb(path):
    """Decode and convert to RGB after honoring the camera's EXIF orientation."""
    with Image.open(path) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


def build_transform(split):
    """Return a transform for the requested split, with fixed RGB statistics."""
    if split == "train":
        geometry = [
            transforms.RandomResizedCrop(
                IMAGE_SIZE, scale=CROP_SCALE, ratio=CROP_RATIO,
                interpolation=InterpolationMode.BILINEAR, antialias=True,
            ),
            transforms.RandomHorizontalFlip(p=FLIP_PROBABILITY),
        ]
    elif split in ("val", "test"):
        geometry = [
            transforms.Resize(EVAL_RESIZE, interpolation=InterpolationMode.BILINEAR,
                              antialias=True),
            transforms.CenterCrop(IMAGE_SIZE),
        ]
    else:
        raise ValueError(f"Unknown split {split!r}")
    return transforms.Compose([
        *geometry, transforms.ToTensor(), transforms.Normalize(RGB_MEAN, RGB_STD),
    ])


class CourseDataset(Dataset):
    """Return (float32 CHW image, integer class ID, stable sample ID)."""

    def __init__(self, rows, class_names, root, transform):
        self.rows = tuple(rows)
        self.class_names = tuple(class_names)
        self.class_to_idx = {label: index for index, label in enumerate(self.class_names)}
        self.root = Path(root)
        self.transform = transform

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        path = self.root / row["path"]
        try:
            image = open_rgb(path)
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot decode sample {row['sample_id']!r} at {path}") from exc
        return self.transform(image), self.class_to_idx[row["label"]], row["sample_id"]


def build_dataloaders(dataset, *, raw_root=None, data_dir=DATA_DIR, batch_size=32,
                      num_workers=0, seed=42, pin_memory=False, splits=SPLITS):
    """Build loaders and class names; use splits=('train', 'val') during training.

    Each loader has its own seed for sampling and worker initialization.
    Call torch.manual_seed(seed) in the entry point for model initialization
    and transform randomness when num_workers=0.
    """
    data_dir = Path(data_dir)
    root = Path(raw_root) if raw_root is not None else data_dir / "raw"
    if not root.is_dir():
        raise FileNotFoundError(f"{root} does not exist; run code/setup_data.py first")
    splits = tuple(splits)
    if not splits or len(set(splits)) != len(splits) or not set(splits).issubset(SPLITS):
        raise ValueError(f"Expected unique split names from {SPLITS}")
    rows, class_names = load_manifest(dataset, data_dir)
    loaders = {}
    for split in splits:
        subset = [row for row in rows if row["split"] == split]
        dataset_split = CourseDataset(subset, class_names, root, build_transform(split))
        generator = torch.Generator().manual_seed(seed + SPLITS.index(split))
        loaders[split] = DataLoader(
            dataset_split, batch_size=batch_size, shuffle=split == "train",
            num_workers=num_workers, drop_last=False, pin_memory=pin_memory,
            generator=generator,
        )
    return loaders, class_names
