"""Chapter 5. Select frozen two-branch heads on validation, then evaluate locked heads."""
import argparse
import json
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import handoff
from check_project import ROOT, SIZES, read, require
from export_scratch import OUT, CACHE, digest, write_rows

RUNS = ROOT / "runs/05"
SEEDS = (42, 43, 44)
METHODS = ("scratch", "transfer", "concat", "fixed", "gated", "weighted")
EPOCHS = 20
BATCH = 128


class Head(nn.Module):
    def __init__(self, method, classes):
        super().__init__()
        self.method = method
        if method in ("concat", "weighted"):
            self.project = nn.Sequential(nn.Linear(1024, 256), nn.ReLU())
        elif method in ("fixed", "gated"):
            self.left = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
            self.right = nn.Sequential(nn.Linear(512, 256), nn.ReLU())
        self.fc = nn.Linear(512 if method in METHODS[:2] else 256, classes)
        self.dropout = nn.Dropout(0.2)
        if method == "gated":
            self.gate = nn.Linear(512, 256)
            nn.init.zeros_(self.gate.weight)
            nn.init.zeros_(self.gate.bias)

    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        g = None
        if self.method == "scratch":
            z = a
        elif self.method == "transfer":
            z = b
        elif self.method == "weighted":
            z = self.project(torch.cat((0.2 * a, b), dim=1))
        elif self.method == "concat":
            z = self.project(x)
        else:
            u, v = self.left(a), self.right(b)
            g = 0.5
            if self.method == "gated":
                g = torch.sigmoid(self.gate(torch.cat((u, v), dim=1)))
            z = g * u + (1 - g) * v
        return self.fc(self.dropout(z)), g


def inputs(ds, split):
    folder = CACHE / ds / split
    ids, labels, names = handoff.expected(ds, split)
    refs = read(ROOT / "results/04/export_files.csv")
    hashes = {r["relative_path"]: r["sha256"] for r in refs}
    info = json.loads((OUT / "export.json").read_text(encoding="utf-8"))
    hashes.update({r["path"]: r["sha256"] for r in info["datasets"][ds]["files"]})
    parts = []
    for key in ("scratch", "transfer_l4"):
        path = folder / (key + ".npz")
        require(digest(path) == hashes[path.relative_to(ROOT).as_posix()], str(path))
        x = handoff.load(path, ds, split, "feature")
        require(x.shape == (len(ids), 512), "feature width")
        parts.append(F.normalize(torch.from_numpy(x), dim=1))
    return torch.cat(parts, dim=1), torch.tensor([names.index(y) for y in labels]), names


def metrics(logits, y):
    k = logits.size(1)
    cm = torch.bincount(k * y + logits.argmax(1), minlength=k*k).reshape(k, k)
    f1 = 2 * cm.diag().double() / (cm.sum(0) + cm.sum(1)).clamp_min(1)
    return dict(loss=F.cross_entropy(logits, y).item(), accuracy=cm.trace().item()/len(y),
                macro_f1=f1.mean().item()), cm, f1


def fit(method, seed, train, val, path):
    x, y, names = train
    vx, vy, _ = val
    torch.manual_seed(seed)
    model = Head(method, len(names))
    torch.manual_seed(seed)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS)
    start = perf_counter()
    history = []
    best = -1
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(y), generator=rng).split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(x[idx])
            loss = F.cross_entropy(logits, y[idx])
            loss.backward()
            optimizer.step()
            total += loss.item() * len(idx)
        model.eval()
        with torch.inference_mode():
            scores, _ = model(vx)
            m, _, _ = metrics(scores, vy)
        history.append(dict(epoch=epoch, train_loss=total/len(y), lr=optimizer.param_groups[0]["lr"], **m))
        scheduler.step()
        if m["macro_f1"] > best:
            best = m["macro_f1"]
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            selected = epoch
    seconds = perf_counter() - start
    torch.save(dict(method=method, class_names=names, seed=seed, epoch=selected,
                    model_state_dict=state), path)
    write_rows(path.with_suffix(".csv"), history)
    return dict(method=method, seed=seed, epoch=selected, parameters=sum(p.numel() for p in model.parameters()),
                train_seconds=seconds, sha256=digest(path), val_macro_f1=best)


def summarize(rows):
    result = []
    for method in METHODS:
        group = [r for r in rows if r["method"] == method]
        stats = dict(method=method, parameters=group[0]["parameters"])
        for k in ("accuracy", "macro_f1", "train_seconds", "inference_ms"):
            vals = [r[k] for r in group]
            stats[k] = float(np.mean(vals))
            stats[k+"_sd"] = float(np.std(vals))
        result.append(stats)
    return result


@torch.inference_mode()
def evaluate(ds, split, data, lock):
    x, y, names = data
    ids, labels, _ = handoff.expected(ds, split)
    folder = OUT / ds / split
    folder.mkdir(parents=True, exist_ok=True)
    rows, gates, classes = [], [], []
    for item in lock["heads"]:
        method, seed = item["method"], item["seed"]
        path = RUNS / ds / f"{method}_{seed}.pt"
        require(digest(path) == item["sha256"], "locked weights changed")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        require(ckpt["class_names"] == names, "class order")
        model = Head(method, len(names)).eval()
        model.load_state_dict(ckpt["model_state_dict"])
        start = perf_counter()
        scores, g = model(x)
        elapsed = 1000 * (perf_counter() - start)
        m, cm, f1 = metrics(scores, y)
        rows.append(dict(**item, **m, inference_ms=elapsed))
        if method == "gated":
            means = g.mean(1).numpy()
            gates.append(dict(seed=seed, mean=means.mean(), sd=means.std(),
                              p05=np.percentile(means, 5), median=np.median(means),
                              p95=np.percentile(means, 95), fraction_above_half=(means > 0.5).mean()))
            np.save(RUNS / ds / f"{split}_gate_{seed}.npy", means)
        if seed == 42:
            predicted = scores.argmax(1).tolist()
            write_rows(folder / f"{method}_predictions.csv",
                       [dict(sample_id=i, y_true=t, y_pred=names[p]) for i,t,p in zip(ids, labels, predicted)])
            write_rows(folder / f"{method}_confusion.csv",
                       [dict(label=name, **dict(zip(names, row))) for name,row in zip(names,cm.tolist())])
            for i, name in enumerate(names):
                classes.append(dict(method=method, label=name, support=int(cm[i].sum()), f1=f1[i].item()))
            if method == lock["selected"]:
                path = CACHE / ds / split / "deep_scores.npz"
                handoff.save(path, ds, split, ids, labels, names, scores.numpy(), "logits")
                require(np.array_equal(handoff.load(path, ds, split, "logits"), scores.numpy()), "score mismatch")
                (folder / "deep_scores.sha256").write_bytes((digest(path)+"\n").encode("ascii"))
    for key, values in (("metrics",rows), ("summary",summarize(rows)), ("gates",gates), ("classes",classes)):
        write_rows(folder / (key+".csv"), values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["select", "test"])
    args = parser.parse_args()
    torch.set_num_threads(4)
    for ds in SIZES:
        folder = RUNS / ds
        folder.mkdir(parents=True, exist_ok=True)
        lockfile = OUT / ds / "selection.json"
        lockfile.parent.mkdir(parents=True, exist_ok=True)
        if args.phase == "select":
            train, val = inputs(ds, "train"), inputs(ds, "val")
            heads = []
            for method in METHODS:
                for seed in SEEDS:
                    heads.append(fit(method, seed, train, val, folder / f"{method}_{seed}.pt"))
                print(ds, method, [round(r["val_macro_f1"],4) for r in heads[-3:]], flush=True)
            # Only two-branch models are eligible to represent chapter 5.
            means = {m: float(np.mean([r["val_macro_f1"] for r in heads if r["method"] == m]))
                     for m in METHODS[2:]}
            chosen = max(means, key=lambda m: (means[m], -next(h["parameters"] for h in heads if h["method"] == m)))
            lock = dict(dataset=ds, selected=chosen, export_seed=42, means=means, heads=heads,
                        optimizer="AdamW", lr=0.003, weight_decay=0.01, scheduler="cosine",
                        batch_size=BATCH, epochs=EPOCHS, dropout=0.2, device="cpu", threads=4,
                        weighted_scratch_scale=0.2, normalization="per branch per sample L2", seeds=SEEDS)
            lockfile.write_text(json.dumps(lock, indent=2)+"\n", encoding="utf-8")
            evaluate(ds, "val", val, lock)
        else:
            lock = json.loads(lockfile.read_text(encoding="utf-8"))
            evaluate(ds, "test", inputs(ds, "test"), lock)


if __name__ == "__main__":
    main()
