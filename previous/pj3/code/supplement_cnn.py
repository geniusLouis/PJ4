"""Optional CPU cross-check on the fixed PJ3 splits. Independent of ResNet-18.

A non-overlapping k x k patch projected by the same matrix at each position
is a convolution with stride k. Use NHWC layout and explicit backpropagation.
"""
import argparse
import csv
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[1]
BLOCKS = [(4, 24), (2, 48), (2, 80), (2, 128)]


def rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def read_image(path):
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
        return np.asarray(ImageOps.fit(rgb, (72, 72), method=Image.Resampling.BILINEAR))


def initialize(n, rng):
    p = {}
    channels = 3
    for i, (k, width) in enumerate(BLOCKS):
        dim = k*k*channels
        p[f"W{i}"] = rng.normal(0, dim**-.5, (dim, width)).astype("f")
        p[f"g{i}"] = np.ones(width, "f")
        p[f"b{i}"] = np.zeros(width, "f")
        channels = width
    p["head"] = rng.normal(0, .05, (channels, n)).astype("f")
    p["bias"] = np.zeros(n, "f")
    return p


def forward(p, x, labels=None):
    """Return logits at inference or the gradient of mean cross-entropy."""
    cache = []
    batch = len(x)
    for i, (k, width) in enumerate(BLOCKS):
        _, height, _, channels = x.shape
        side = height // k
        shape = (batch, side, k, side, k, channels)
        patches = x.reshape(shape).transpose(0, 1, 3, 2, 4, 5).reshape(-1, k*k*channels)
        z = patches @ p[f"W{i}"]
        z -= z.mean(1, keepdims=True)
        inv = 1 / np.sqrt((z*z).mean(1, keepdims=True) + 1e-5)
        z *= inv
        a = np.maximum(z*p[f"g{i}"] + p[f"b{i}"], 0)
        cache.append((patches, z, inv, a, shape))
        x = a.reshape(batch, side, side, width)
    feats = x.mean((1, 2))
    logits = feats @ p["head"] + p["bias"]
    if labels is None:
        return logits
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    loss = -np.log(prob[np.arange(batch), labels]).mean()
    prob[np.arange(batch), labels] -= 1
    prob /= batch
    grads = {"head": feats.T @ prob, "bias": prob.sum(0)}
    d = np.repeat(prob @ p["head"].T / (side*side), side*side, axis=0)
    for i in reversed(range(len(cache))):
        patches, z, inv, a, shape = cache[i]
        d *= a > 0
        grads[f"b{i}"] = d.sum(0)
        grads[f"g{i}"] = (d*z).sum(0)
        d *= p[f"g{i}"]
        d = (d - d.mean(1, keepdims=True) - z*(z*d).mean(1, keepdims=True))*inv
        grads[f"W{i}"] = patches.T @ d
        if i:
            b, s, k, _, _, c = shape
            d = (d @ p[f"W{i}"].T).reshape(b,s,s,k,k,c).transpose(0,1,3,2,4,5).reshape(-1,c)
    return loss, grads


def normalized(x):
    return (x.astype("f") / 255 - np.array([.485, .456, .406], "f")) / np.array([.229, .224, .225], "f")


def predict(p, x):
    scores = np.vstack([forward(p, normalized(x[i:i+64, 4:68, 4:68]))
                        for i in range(0, len(x), 64)])
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite logits")
    return scores.argmax(1)


def train(dataset, raw, out):
    from sklearn.metrics import f1_score
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    names = [r["label"] for r in rows(ROOT/"data"/f"{dataset}_labels.csv")]
    data = rows(ROOT/"data"/"splits"/f"{dataset}.csv")
    def load(split):
        subset = [r for r in data if r["split"] == split]
        with ThreadPoolExecutor(5) as pool:
            x = np.stack(list(pool.map(read_image, [raw/r["path"] for r in subset])))
        return x, np.array([names.index(r["label"]) for r in subset]), subset
    x, y, _ = load("train")
    val, targets, _ = load("val")
    p = initialize(len(names), rng)
    m, v = ({k: np.zeros_like(t) for k, t in p.items()} for _ in range(2))
    step, best = 0, -1
    history = []
    for epoch in range(1, 11):
        start = perf_counter()
        lr = .00005 + .0015*(1+np.cos(np.pi*(epoch-1)/10))
        order = rng.permutation(len(y))
        ce = 0
        for j in range(0, len(y), 64):
            ids = order[j:j+64]
            aug = np.stack([x[idx, a:a+64, b:b+64, :][:, ::-1 if flip else 1]
                            for idx, (a,b), flip in zip(ids, rng.integers(0,9,(len(ids),2)),
                                                         rng.integers(0,2,len(ids)))])
            loss, g = forward(p, normalized(aug), y[ids])
            ce += float(loss)*len(ids)
            step += 1
            for k in g:
                m[k] = .9*m[k] + .1*g[k]
                v[k] = .999*v[k] + .001*g[k]**2
                p[k] -= lr*((m[k]/(1-.9**step))/(np.sqrt(v[k]/(1-.999**step))+1e-8) + .01*p[k])
        pred = predict(p, val)
        f1 = float(f1_score(targets, pred, average="macro", zero_division=0))
        record = dict(epoch=epoch, lr=float(lr), train_loss=ce/len(y),
                      val_macro_f1=f1, val_accuracy=float((pred == targets).mean()),
                      seconds=perf_counter()-start)
        print(dataset, record, flush=True)
        history.append(record)
        if f1 > best:
            best, best_epoch = f1, epoch
            np.savez(out/"best.npz", **p)
    with np.load(out/"best.npz", allow_pickle=False) as saved:
        p = dict(saved)
    test, truth, samples = load("test")
    guesses = predict(p, test)
    with (out/"predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["sample_id", "y_true", "y_pred"])
        writer.writerows((r["sample_id"], names[t], names[j]) for r,t,j in zip(samples,truth,guesses))
    info = dict(dataset=dataset, model="Supplementary NumPy CNN", seed=42, classes=names,
                parameters=sum(t.size for t in p.values()), best_epoch=best_epoch, history=history)
    (out/"history.json").write_text(json.dumps(info, indent=2)+"\n", encoding="utf-8")
    print(dataset, "held-out accuracy", float((truth == guesses).mean()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT/"data"/"raw")
    parser.add_argument("--out", type=Path, default=ROOT/"runs"/"supplement")
    args = parser.parse_args()
    for name in ("food101", "imagenette"):
        train(name, args.raw_root, args.out/name)
