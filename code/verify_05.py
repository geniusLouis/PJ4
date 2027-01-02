"""Recompute chapter 5 metrics, compare original logits and draw learning curves."""
import json
import numpy as np
import torch
from matplotlib.figure import Figure

import handoff
from check_project import SIZES, read, require, ROOT
from deep_fusion import Head, RUNS, SEEDS, inputs, metrics
from export_scratch import CACHE, OUT, digest, write_rows


def verify(ds):
    lock = json.loads((OUT / ds / "selection.json").read_text(encoding="utf-8"))
    method = lock["selected"]
    fig = Figure(figsize=(9, 3.5), layout="constrained")
    axes = fig.subplots(1, 2)
    for seed in SEEDS:
        history = read(RUNS / ds / f"{method}_{seed}.csv")
        for ax, metric, title in zip(axes, ("train_loss", "macro_f1"), ("Training loss", "Validation Macro-F1")):
            ax.plot([int(r["epoch"]) for r in history], [float(r[metric]) for r in history], label=str(seed))
            ax.set(xlabel="Epoch", ylabel=title, xticks=[1,5,10,15,20])
            ax.grid(alpha=0.2)
    axes[0].legend(frameon=False)
    fig.savefig(OUT / ds / "curves.png", dpi=180)
    for split in ("val", "test"):
        folder = OUT / ds / split
        x, y, names = inputs(ds, split)
        ids, truth, _ = handoff.expected(ds, split)
        for r in read(folder / "metrics.csv"):
            key = r["method"] + "_" + r["seed"]
            ckpt = torch.load(RUNS / ds / (key+".pt"), map_location="cpu", weights_only=True)
            history = read(RUNS / ds / (key+".csv"))
            best = max(history, key=lambda h: float(h["macro_f1"]))
            require(int(best["epoch"]) == ckpt["epoch"], "wrong epoch")
            head = Head(r["method"], len(names)).eval()
            head.load_state_dict(ckpt["model_state_dict"])
            with torch.inference_mode():
                scores, _ = head(x)
            pred = scores.argmax(1).numpy()
            f1 = np.mean([2*((pred==i)&(y.numpy()==i)).sum()/((pred==i).sum()+(y.numpy()==i).sum())
                          for i in range(len(names))])
            require(abs(f1-float(r["macro_f1"])) < 1e-10, key)
            if r["seed"] == "42":
                rows = read(folder / (r["method"]+"_predictions.csv"))
                require([(a["sample_id"], a["y_true"], a["y_pred"]) for a in rows] ==
                        [(i,t,names[p]) for i,t,p in zip(ids, truth, pred)], key)
        cache = CACHE / ds / split
        merged = handoff.load(cache/"deep_scores.npz", ds, split, "logits")
        require(digest(cache/"deep_scores.npz") == (folder/"deep_scores.sha256").read_text().strip(), "digest")
        actual = [names[i] for i in merged.argmax(1)]
        require(actual == [r["y_pred"] for r in read(folder/(method+"_predictions.csv"))], "handoff")
        comparisons = []
        for branch in ("scratch","transfer"):
            path = cache / (branch+"_logits.npz")
            if branch == "transfer":
                ref = next(r for r in read(ROOT/f"results/04/{split}_exports.csv")
                           if r["dataset"]==ds and r["method"]=="orig_transfer")
                require(digest(path)==ref["sha256"], "transfer logits")
            logits = torch.from_numpy(handoff.load(path,ds,split,"logits"))
            m, _, _ = metrics(logits,y)
            old = logits.argmax(1).numpy()
            fixed = (old!=y.numpy()) & (merged.argmax(1)==y.numpy())
            lost = (old==y.numpy()) & (merged.argmax(1)!=y.numpy())
            comparisons.append(dict(branch=branch,accuracy=m["accuracy"],macro_f1=m["macro_f1"],
                                    fixed=int(fixed.sum()),lost=int(lost.sum()),net=int(fixed.sum()-lost.sum())))
            if branch=="transfer":
                cases = [dict(sample_id=ids[i],truth=truth[i],original=names[old[i]],fusion=actual[i],
                              change="fixed" if fixed[i] else "lost") for i in np.flatnonzero(fixed|lost)]
                if cases:
                    write_rows(folder/"changed.csv",cases)
        write_rows(folder/"paired.csv",comparisons)
        print(ds,split,method,comparisons[-1])


def plot_comparison():
    fig = Figure(figsize=(9, 4), layout="constrained")
    for ax, ds in zip(fig.subplots(1, 2), SIZES):
        folder = OUT / ds / "test"
        records = read(folder / "changed.csv")
        labels = handoff.expected(ds, "test")[2]
        pos = np.arange(len(labels))
        for sign, change, color in ((1, "fixed", "#17796b"), (-1, "lost", "#bb542b")):
            values = [sum(r["truth"] == name and r["change"] == change for r in records)
                      for name in labels]
            ax.barh(pos, np.asarray(values)*sign, color=color)
        ax.axvline(0, color="black", lw=0.7)
        ax.set(yticks=pos, yticklabels=labels, title=ds, xlabel="New errors (-)    /    Corrections (+)")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=.2)
    fig.savefig(OUT / "paired.png", dpi=180)
    fig = Figure(figsize=(9, 3.1), layout="constrained")
    for ax, ds in zip(fig.subplots(1, 2, sharex=True), SIZES):
        for seed in SEEDS:
            values = np.load(RUNS / ds / f"test_gate_{seed}.npy", allow_pickle=False)
            ax.plot(np.sort(values), np.arange(1,len(values)+1)/len(values), label=str(seed))
        ax.axvline(.5, linestyle=":", color="gray")
        ax.set(title=ds, xlabel="Mean scratch gate per image", ylabel="Cumulative fraction")
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(OUT / "gates.png", dpi=180)


if __name__ == "__main__":
    torch.set_num_threads(4)
    for dataset in SIZES:
        verify(dataset)
    plot_comparison()
