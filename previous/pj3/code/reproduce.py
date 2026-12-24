"""Isolated ResNet-18 reproduction. Never overwrite the Chapter 3/4 training records."""
import argparse
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

from evaluate import ROOT, SETS, save


def benchmark(device, raw, threads):
    import torch
    from dataset import build_dataloaders
    from models import build_model
    from train_end_to_end import epoch_pass
    torch.manual_seed(42)
    torch.set_num_threads(threads)
    loaders, names = build_dataloaders("food101", raw_root=raw, batch_size=32, splits=("train",))
    iterator = iter(loaders["train"])
    batches = [next(iterator) for _ in range(4)]

    class Batches(list):
        @property
        def dataset(self):
            return range(sum(len(x) for x, _, _ in self))

    net = build_model(len(names), pretrained=False, freeze_backbone=False)
    dev = torch.device(device)
    net.to(dev, memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    epoch_pass(net, Batches(batches[:1]), dev, opt)
    start = perf_counter()
    epoch_pass(net, Batches(batches[1:]), dev, opt)
    # epoch_pass copies the confusion matrix and loss to CPU before returning.
    return 96/(perf_counter()-start)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--raw-root", type=Path, default=ROOT/"data"/"raw")
    ap.add_argument("--device", choices=["auto", "cpu", "xpu"], default="auto")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--benchmark-only", action="store_true")
    args = ap.parse_args()
    import torch
    import train_end_to_end as scratch
    import train_transfer as transfer
    base = ROOT/"runs"/("repro_"+datetime.now().strftime("%Y%m%d_%H%M%S"))
    base.mkdir(parents=True, exist_ok=False)
    print("Isolated outputs:", base, flush=True)
    xpu = hasattr(torch, "xpu") and torch.xpu.is_available()
    rates = {}
    info = dict(python=platform.python_version(), torch=str(torch.__version__), xpu_available=xpu,
                samples_per_second=rates, batch=32, timed_batches=3, threads=args.threads)
    if args.device == "xpu" and not xpu:
        raise RuntimeError("PyTorch XPU is unavailable; check the driver and XPU build")
    if args.device != "xpu":
        rates["cpu"] = benchmark("cpu", args.raw_root, args.threads)
    if args.device != "cpu" and xpu:
        try:
            info["xpu_name"] = torch.xpu.get_device_name(0)
            rates["xpu"] = benchmark("xpu", args.raw_root, args.threads)
        except (RuntimeError, NotImplementedError) as error:
            if args.device == "xpu":
                raise
            info["xpu_error"] = str(error)
    device = max(rates, key=rates.get)
    info["selected"] = device
    print(info, flush=True)
    save(base/"benchmark.json", info)
    if args.benchmark_only:
        return
    # Download once before starting the four jobs so a missing pretrained model
    # does not interrupt a long experiment halfway through.
    from torchvision.models import ResNet18_Weights
    ResNet18_Weights.IMAGENET1K_V1.get_state_dict(progress=True, check_hash=True)
    # Both trainers construct output paths from ROOT and read splits from dataset.DATA_DIR.
    # Change only the output root for this process; no source or group records are edited.
    scratch.ROOT = transfer.ROOT = base
    config = argparse.Namespace(device=device, raw_root=args.raw_root, workers=args.workers,
        batch_size=64, lr=.001, weight_decay=.01, eta_min=1e-5, no_plot=False, epochs=10)
    for trainer in (scratch, transfer):
        torch.set_num_threads(args.threads)
        for ds in SETS:
            trainer.train(ds, config)
    subprocess.run([sys.executable, str(ROOT/"code"/"evaluate.py"), "--base", str(base),
                    "--raw-root", str(args.raw_root), "--device", device], check=True)
    subprocess.run([sys.executable, str(ROOT/"code"/"chapter5.py"), "--base", str(base)], check=True)


if __name__ == "__main__":
    main()
