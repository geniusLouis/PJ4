"""Chapter 4. Multi-level deep feature fusion on frozen PJ3 transfer ResNet-18 features."""

import argparse
import json
import math
import platform
import random
import shutil
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import handoff
from check_project import DATA, ROOT, SIZES, manifest, read, require
from prepare_protocol import sha, write_csv, write_json

TRAINABLE_METHODS = (
    "l3_linear",
    "l4_linear",
    "concat_linear",
    "concat_mlp",
    "equal_proj",
    "gated_proj",
)
MULTILEVEL_CANDIDATES = ("concat_linear", "concat_mlp", "equal_proj", "gated_proj")
ALL_METHODS = ("orig_transfer",) + TRAINABLE_METHODS
SEEDS = (42, 43, 44)
LR_GRID = (3e-4, 1e-3, 3e-3)
WD_GRID = (1e-4, 1e-2)
EPOCHS = 30
BATCH_SIZE = 64
PROJ_DIM = 256
DROPOUT = 0.2
ETA_MIN = 1e-5


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class SingleLinearHead(nn.Module):
    def __init__(self, in_dim, num_classes, source):
        super().__init__()
        self.source = source
        self.fc = nn.Linear(in_dim, num_classes)

    def forward(self, f3, f4):
        x = f3 if self.source == "l3" else f4
        return self.fc(x)


class ConcatLinearHead(nn.Module):
    def __init__(self, dim3, dim4, num_classes):
        super().__init__()
        self.fc = nn.Linear(dim3 + dim4, num_classes)

    def forward(self, f3, f4):
        return self.fc(torch.cat([f3, f4], dim=1))


class ConcatMLPHead(nn.Module):
    def __init__(self, dim3, dim4, num_classes, hidden_dim=PROJ_DIM, dropout=DROPOUT):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dim3 + dim4),
            nn.Linear(dim3 + dim4, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, f3, f4):
        return self.net(torch.cat([f3, f4], dim=1))


class ProjectedFusionHead(nn.Module):
    """Project layer3 (256-D) and layer4 (512-D) into a shared space, then sum via equal or learned gate."""

    def __init__(self, dim3, dim4, num_classes, proj_dim=PROJ_DIM, dropout=DROPOUT, gated=True):
        super().__init__()
        self.gated = gated
        self.proj3 = nn.Sequential(nn.Linear(dim3, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(inplace=True))
        self.proj4 = nn.Sequential(nn.Linear(dim4, proj_dim), nn.LayerNorm(proj_dim), nn.ReLU(inplace=True))
        self.gate = nn.Linear(proj_dim * 2, proj_dim) if gated else None
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(proj_dim, num_classes)

    def forward_with_gate(self, f3, f4):
        u = self.proj3(f3)
        v = self.proj4(f4)
        if self.gated:
            g = torch.sigmoid(self.gate(torch.cat([u, v], dim=1)))
        else:
            g = torch.full_like(u, 0.5)
        z = g * u + (1.0 - g) * v
        logits = self.classifier(self.drop(z))
        return logits, g

    def forward(self, f3, f4):
        logits, _ = self.forward_with_gate(f3, f4)
        return logits


def build_head(method, num_classes, dim3=256, dim4=512):
    if method == "l3_linear":
        return SingleLinearHead(dim3, num_classes, "l3")
    if method == "l4_linear":
        return SingleLinearHead(dim4, num_classes, "l4")
    if method == "concat_linear":
        return ConcatLinearHead(dim3, dim4, num_classes)
    if method == "concat_mlp":
        return ConcatMLPHead(dim3, dim4, num_classes, hidden_dim=PROJ_DIM, dropout=DROPOUT)
    if method == "equal_proj":
        return ProjectedFusionHead(dim3, dim4, num_classes, proj_dim=PROJ_DIM, dropout=DROPOUT, gated=False)
    if method == "gated_proj":
        return ProjectedFusionHead(dim3, dim4, num_classes, proj_dim=PROJ_DIM, dropout=DROPOUT, gated=True)
    raise ValueError(f"Unknown method: {method}")


def count_params(model):
    return int(sum(p.numel() for p in model.parameters()))


def fit_scaler(x_train):
    mean = x_train.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = x_train.std(axis=0, dtype=np.float64).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    return mean, std


def apply_scaler(x, mean, std):
    return ((x - mean) / std).astype(np.float32, copy=False)


def evaluate_logits(logits, y_true, class_names):
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = logits.argmax(axis=1)
    k = len(class_names)
    cm = np.bincount(k * y_true + y_pred, minlength=k * k).reshape(k, k)
    correct = int(cm.trace())
    n = int(cm.sum())
    tp = cm.diagonal().astype(np.float64)
    fp = cm.sum(axis=0) - tp
    fn = cm.sum(axis=1) - tp
    prec = np.where(tp + fp > 0, tp / (tp + fp), 0.0)
    rec = np.where(tp + fn > 0, tp / (tp + fn), 0.0)
    f1 = np.where(2 * tp + fp + fn > 0, 2.0 * tp / (2 * tp + fp + fn), 0.0)
    # Cross-entropy loss
    shifted = logits - logits.max(axis=1, keepdims=True)
    log_probs = shifted - np.log(np.exp(shifted).sum(axis=1, keepdims=True))
    loss = float(-log_probs[np.arange(n), y_true].mean())
    per_class = [
        {
            "label_id": i,
            "label": class_names[i],
            "support": int(cm[i].sum()),
            "predicted": int(cm[:, i].sum()),
            "correct": int(cm[i, i]),
            "precision": float(prec[i]),
            "recall": float(rec[i]),
            "f1": float(f1[i]),
        }
        for i in range(k)
    ]
    return {
        "n": n,
        "correct": correct,
        "accuracy": float(correct / n),
        "macro_f1": float(f1.mean()),
        "loss": loss,
        "cm": cm,
        "y_pred": y_pred,
        "per_class": per_class,
    }


def predict_head(model, f3, f4, device, batch_size=256, return_gate=False):
    model.eval()
    t0 = perf_counter()
    ds = TensorDataset(torch.from_numpy(f3), torch.from_numpy(f4))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)
    logits_list = []
    gate_list = []
    with torch.inference_mode():
        for b3, b4 in loader:
            b3 = b3.to(device)
            b4 = b4.to(device)
            if return_gate and isinstance(model, ProjectedFusionHead):
                out, g = model.forward_with_gate(b3, b4)
                gate_list.append(g.cpu().numpy().astype(np.float32, copy=False))
            else:
                out = model(b3, b4)
            logits_list.append(out.cpu().numpy().astype(np.float32, copy=False))
    elapsed = perf_counter() - t0
    logits = np.concatenate(logits_list, axis=0)
    if return_gate and gate_list:
        return logits, np.concatenate(gate_list, axis=0), elapsed
    return logits, elapsed


def train_one_run(method, num_classes, class_names, train_data, val_data, *, lr, weight_decay, seed, epochs, batch_size, device):
    set_seed(seed)
    f3_tr, f4_tr, y_tr = train_data
    f3_va, f4_va, y_va = val_data

    model = build_head(method, num_classes, dim3=f3_tr.shape[1], dim4=f4_tr.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=ETA_MIN)
    criterion = nn.CrossEntropyLoss()

    gen = torch.Generator().manual_seed(seed)
    tr_loader = DataLoader(
        TensorDataset(torch.from_numpy(f3_tr), torch.from_numpy(f4_tr), torch.from_numpy(y_tr)),
        batch_size=batch_size,
        shuffle=True,
        generator=gen,
    )

    best_state = None
    best_row = None
    best_val_logits = None
    history = []
    t_start = perf_counter()

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss_sum = 0.0
        tr_logits_all = []
        tr_y_all = []
        for b3, b4, by in tr_loader:
            b3, b4, by = b3.to(device), b4.to(device), by.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(b3, b4)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            tr_loss_sum += float(loss.detach().item()) * len(by)
            tr_logits_all.append(logits.detach().cpu().numpy())
            tr_y_all.append(by.cpu().numpy())
        scheduler.step()

        tr_metrics = evaluate_logits(np.concatenate(tr_logits_all, axis=0), np.concatenate(tr_y_all, axis=0), class_names)
        val_logits, val_pred_sec = predict_head(model, f3_va, f4_va, device)
        val_metrics = evaluate_logits(val_logits, y_va, class_names)

        row = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss": float(tr_loss_sum / len(y_tr)),
            "train_accuracy": tr_metrics["accuracy"],
            "train_macro_f1": tr_metrics["macro_f1"],
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(row)

        if best_row is None or row["val_macro_f1"] > best_row["val_macro_f1"] + 1e-12:
            best_row = dict(row)
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_logits = val_logits.copy()

    train_seconds = perf_counter() - t_start
    model.load_state_dict(best_state, strict=True)
    _, infer_seconds = predict_head(model, f3_va, f4_va, device)

    return {
        "model": model,
        "state_dict": best_state,
        "best_row": best_row,
        "val_logits": best_val_logits,
        "history": history,
        "train_seconds": train_seconds,
        "val_infer_seconds": infer_seconds,
        "params": count_params(model),
    }


def write_confusion_csv(path, cm, class_names):
    rows = []
    for i, actual in enumerate(class_names):
        row = {"actual": actual}
        for j, pred in enumerate(class_names):
            row[pred] = int(cm[i, j])
        rows.append(row)
    write_csv(path, rows, ["actual"] + list(class_names))


def write_predictions_csv(path, ids, labels, y_pred_idx, class_names):
    rows = [
        {"sample_id": sid, "y_true": truth, "y_pred": class_names[int(p)]}
        for sid, truth, p in zip(ids, labels, y_pred_idx, strict=True)
    ]
    write_csv(path, rows, ["sample_id", "y_true", "y_pred"])


def load_split_inputs(artifacts_root, dataset, split, need_logits=False):
    ids, labels, class_names = handoff.expected(dataset, split)
    y = np.array([class_names.index(lbl) for lbl in labels], dtype=np.int64)
    p_l3 = artifacts_root / dataset / split / "transfer_l3.npz"
    p_l4 = artifacts_root / dataset / split / "transfer_l4.npz"
    f3 = handoff.load(p_l3, dataset, split, "feature")
    f4 = handoff.load(p_l4, dataset, split, "feature")
    out = {
        "ids": ids,
        "labels": labels,
        "class_names": class_names,
        "y": y,
        "f3": f3,
        "f4": f4,
        "sha": {"transfer_l3": sha(p_l3), "transfer_l4": sha(p_l4)},
    }
    if need_logits:
        p_lg = artifacts_root / dataset / split / "transfer_logits.npz"
        out["orig_logits"] = handoff.load(p_lg, dataset, split, "logits")
        out["sha"]["transfer_logits"] = sha(p_lg)
    return out


def run_select(args, device):
    selection = {}
    search_rows = []
    seed_rows = []
    ablation_rows = []
    val_metrics_rows = []
    val_per_class_rows = []
    val_exports_rows = []
    val_gate_rows = []

    for ds in SIZES:
        tr = load_split_inputs(args.artifacts, ds, "train", need_logits=False)
        va = load_split_inputs(args.artifacts, ds, "val", need_logits=True)
        class_names = tr["class_names"]
        num_classes = len(class_names)

        # Fit channel-wise standardizer on train ONLY.
        m3, s3 = fit_scaler(tr["f3"])
        m4, s4 = fit_scaler(tr["f4"])
        tr_data = (apply_scaler(tr["f3"], m3, s3), apply_scaler(tr["f4"], m4, s4), tr["y"])
        va_data = (apply_scaler(va["f3"], m3, s3), apply_scaler(va["f4"], m4, s4), va["y"])

        # Original transfer baseline on val
        orig_eval = evaluate_logits(va["orig_logits"], va["y"], class_names)
        orig_params = (512 + 1) * num_classes
        ablation_rows.append(
            {
                "dataset": ds,
                "split": "val",
                "method": "orig_transfer",
                "params": orig_params,
                "lr": "",
                "weight_decay": "",
                "seeds": 1,
                "acc_mean": orig_eval["accuracy"],
                "acc_std": 0.0,
                "f1_mean": orig_eval["macro_f1"],
                "f1_std": 0.0,
                "seed42_correct": orig_eval["correct"],
                "seed42_acc": orig_eval["accuracy"],
                "seed42_f1": orig_eval["macro_f1"],
                "train_seconds_mean": 0.0,
                "infer_seconds_mean": 0.0,
            }
        )
        val_metrics_rows.append(
            {
                "dataset": ds,
                "split": "val",
                "method": "orig_transfer",
                "n": orig_eval["n"],
                "correct": orig_eval["correct"],
                "accuracy": orig_eval["accuracy"],
                "macro_f1": orig_eval["macro_f1"],
                "params": orig_params,
                "train_seconds": 0.0,
                "infer_seconds": 0.0,
            }
        )
        for pc in orig_eval["per_class"]:
            val_per_class_rows.append({"dataset": ds, "split": "val", "method": "orig_transfer", **pc})
        write_predictions_csv(
            args.out / ds / "val" / "orig_transfer_predictions.csv",
            va["ids"], va["labels"], orig_eval["y_pred"], class_names,
        )

        # Grid search per trainable method with seed=42
        best_hp = {}
        for method in TRAINABLE_METHODS:
            best_key = None
            for lr in LR_GRID:
                for wd in WD_GRID:
                    res = train_one_run(
                        method, num_classes, class_names, tr_data, va_data,
                        lr=lr, weight_decay=wd, seed=SEEDS[0], epochs=EPOCHS, batch_size=BATCH_SIZE, device=device,
                    )
                    b = res["best_row"]
                    search_rows.append(
                        {
                            "dataset": ds,
                            "method": method,
                            "lr": lr,
                            "weight_decay": wd,
                            "seed": SEEDS[0],
                            "params": res["params"],
                            "best_epoch": b["epoch"],
                            "val_loss": b["val_loss"],
                            "val_accuracy": b["val_accuracy"],
                            "val_macro_f1": b["val_macro_f1"],
                            "train_seconds": round(res["train_seconds"], 4),
                        }
                    )
                    # Higher val_macro_f1; tie-break: lower lr, higher wd, earlier epoch
                    key = (round(b["val_macro_f1"], 12), -lr, wd, -b["epoch"])
                    if best_key is None or key > best_key:
                        best_key = key
                        best_hp[method] = {"lr": lr, "weight_decay": wd}
            print(f"[search] {ds} {method} -> best hp={best_hp[method]}", flush=True)

        # Run 3 seeds for every trainable method using its selected hyperparameters
        runs_dir = args.runs / ds / "heads"
        runs_dir.mkdir(parents=True, exist_ok=True)
        curve_rows = []
        method_summary = {}
        seed42_results = {}

        for method in TRAINABLE_METHODS:
            hp = best_hp[method]
            accs, f1s, tr_secs, inf_secs = [], [], [], []
            for seed in SEEDS:
                res = train_one_run(
                    method, num_classes, class_names, tr_data, va_data,
                    lr=hp["lr"], weight_decay=hp["weight_decay"], seed=seed,
                    epochs=EPOCHS, batch_size=BATCH_SIZE, device=device,
                )
                b = res["best_row"]
                val_eval = evaluate_logits(res["val_logits"], va["y"], class_names)
                accs.append(val_eval["accuracy"])
                f1s.append(val_eval["macro_f1"])
                tr_secs.append(res["train_seconds"])
                inf_secs.append(res["val_infer_seconds"])

                ckpt_out = runs_dir / f"{method}_seed{seed}.pt"
                torch.save(
                    {
                        "dataset": ds,
                        "method": method,
                        "seed": seed,
                        "class_names": list(class_names),
                        "lr": hp["lr"],
                        "weight_decay": hp["weight_decay"],
                        "epochs": EPOCHS,
                        "batch_size": BATCH_SIZE,
                        "proj_dim": PROJ_DIM,
                        "dropout": DROPOUT,
                        "best_epoch": int(b["epoch"]),
                        "val_macro_f1": float(val_eval["macro_f1"]),
                        "val_accuracy": float(val_eval["accuracy"]),
                        "params": int(res["params"]),
                        "scaler": {"m3": m3, "s3": s3, "m4": m4, "s4": s4},
                        "state_dict": res["state_dict"],
                    },
                    ckpt_out,
                )
                seed_rows.append(
                    {
                        "dataset": ds,
                        "split": "val",
                        "method": method,
                        "seed": seed,
                        "lr": hp["lr"],
                        "weight_decay": hp["weight_decay"],
                        "params": res["params"],
                        "best_epoch": b["epoch"],
                        "correct": val_eval["correct"],
                        "n": val_eval["n"],
                        "accuracy": val_eval["accuracy"],
                        "macro_f1": val_eval["macro_f1"],
                        "loss": val_eval["loss"],
                        "train_seconds": round(res["train_seconds"], 4),
                        "infer_seconds": round(res["val_infer_seconds"], 6),
                    }
                )
                if seed == SEEDS[0]:
                    seed42_results[method] = (res, val_eval)
                    for h in res["history"]:
                        curve_rows.append({"dataset": ds, "method": method, "seed": seed, **h})
                    val_metrics_rows.append(
                        {
                            "dataset": ds,
                            "split": "val",
                            "method": method,
                            "n": val_eval["n"],
                            "correct": val_eval["correct"],
                            "accuracy": val_eval["accuracy"],
                            "macro_f1": val_eval["macro_f1"],
                            "params": res["params"],
                            "train_seconds": round(res["train_seconds"], 4),
                            "infer_seconds": round(res["val_infer_seconds"], 6),
                        }
                    )
                    for pc in val_eval["per_class"]:
                        val_per_class_rows.append({"dataset": ds, "split": "val", "method": method, **pc})

                    # Gate statistics for gated_proj on val
                    if method == "gated_proj":
                        _, gates, _ = predict_head(res["model"], va_data[0], va_data[1], device, return_gate=True)
                        for ci, cname in enumerate(class_names):
                            mask = va["y"] == ci
                            g_c = gates[mask]
                            val_gate_rows.append(
                                {
                                    "dataset": ds,
                                    "split": "val",
                                    "label_id": ci,
                                    "label": cname,
                                    "n": int(mask.sum()),
                                    "gate_l3_mean": float(g_c.mean()),
                                    "gate_l3_std": float(g_c.std()),
                                    "gate_l4_mean": float(1.0 - g_c.mean()),
                                }
                            )

            s42_res, s42_eval = seed42_results[method]
            summary_entry = {
                "dataset": ds,
                "split": "val",
                "method": method,
                "params": s42_res["params"],
                "lr": hp["lr"],
                "weight_decay": hp["weight_decay"],
                "seeds": len(SEEDS),
                "acc_mean": float(np.mean(accs)),
                "acc_std": float(np.std(accs, ddof=0)),
                "f1_mean": float(np.mean(f1s)),
                "f1_std": float(np.std(f1s, ddof=0)),
                "seed42_correct": s42_eval["correct"],
                "seed42_acc": s42_eval["accuracy"],
                "seed42_f1": s42_eval["macro_f1"],
                "train_seconds_mean": float(np.mean(tr_secs)),
                "infer_seconds_mean": float(np.mean(inf_secs)),
            }
            ablation_rows.append(summary_entry)
            method_summary[method] = summary_entry
            print(
                f"[val-3seed] {ds} {method:14s} F1={summary_entry['f1_mean']:.4f}+/-{summary_entry['f1_std']:.4f} "
                f"Acc={summary_entry['acc_mean']:.4f}+/-{summary_entry['acc_std']:.4f} params={summary_entry['params']}",
                flush=True,
            )

        write_csv(args.out / ds / "val_curves.csv", curve_rows)

        # Select primary multi-level fusion method by highest 3-seed mean val Macro-F1 (tie-break: fewer params)
        best_multi = max(
            MULTILEVEL_CANDIDATES,
            key=lambda m: (round(method_summary[m]["f1_mean"], 12), -method_summary[m]["params"]),
        )
        best_res, best_eval = seed42_results[best_multi]

        # Copy primary checkpoint to runs/04/<dataset>/multilevel_best.pt
        shutil.copy2(runs_dir / f"{best_multi}_seed{SEEDS[0]}.pt", args.runs / ds / "multilevel_best.pt")

        # Save artifacts/<dataset>/val/multilevel_scores.npz
        ml_val_path = args.artifacts / ds / "val" / "multilevel_scores.npz"
        handoff.save(ml_val_path, ds, "val", va["ids"], va["labels"], class_names, best_res["val_logits"], "logits")
        reloaded = handoff.load(ml_val_path, ds, "val", "logits")
        require(np.allclose(reloaded, best_res["val_logits"], atol=1e-6), f"{ml_val_path}: reload mismatch")

        write_predictions_csv(
            args.out / ds / "val" / "multilevel_predictions.csv",
            va["ids"], va["labels"], best_eval["y_pred"], class_names,
        )
        write_confusion_csv(args.out / ds / "val" / "multilevel_confusion.csv", best_eval["cm"], class_names)

        val_exports_rows.append(
            {
                "dataset": ds,
                "split": "val",
                "file": f"artifacts/{ds}/val/transfer_logits.npz",
                "kind": "logits",
                "shape": f"{va['orig_logits'].shape[0]}x{va['orig_logits'].shape[1]}",
                "sha256": va["sha"]["transfer_logits"],
                "method": "orig_transfer",
            }
        )
        val_exports_rows.append(
            {
                "dataset": ds,
                "split": "val",
                "file": f"artifacts/{ds}/val/multilevel_scores.npz",
                "kind": "logits",
                "shape": f"{best_res['val_logits'].shape[0]}x{best_res['val_logits'].shape[1]}",
                "sha256": sha(ml_val_path),
                "method": best_multi,
            }
        )

        selection[ds] = {
            "primary_method": best_multi,
            "primary_seed": SEEDS[0],
            "seeds": list(SEEDS),
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "proj_dim": PROJ_DIM,
            "dropout": DROPOUT,
            "selection_rule": "max 3-seed mean val_macro_f1 among multilevel candidates, tie-break fewer params",
            "input_sha256": {"train": tr["sha"], "val": va["sha"]},
            "methods": {
                m: {
                    "lr": best_hp[m]["lr"],
                    "weight_decay": best_hp[m]["weight_decay"],
                    "params": method_summary[m]["params"],
                    "val_f1_mean": method_summary[m]["f1_mean"],
                    "val_f1_std": method_summary[m]["f1_std"],
                    "val_acc_mean": method_summary[m]["acc_mean"],
                    "val_acc_std": method_summary[m]["acc_std"],
                }
                for m in TRAINABLE_METHODS
            },
            "orig_transfer_val": {
                "params": orig_params,
                "val_accuracy": orig_eval["accuracy"],
                "val_macro_f1": orig_eval["macro_f1"],
                "val_correct": orig_eval["correct"],
            },
        }
        print(f"[selected] {ds} primary multilevel method = {best_multi}", flush=True)

    write_csv(args.out / "val_search.csv", search_rows)
    write_csv(args.out / "val_seed_runs.csv", seed_rows)
    write_csv(args.out / "val_ablation.csv", ablation_rows)
    write_csv(args.out / "val_metrics.csv", val_metrics_rows)
    write_csv(args.out / "val_per_class.csv", val_per_class_rows)
    write_csv(args.out / "val_exports.csv", val_exports_rows)
    write_csv(args.out / "val_gate_stats.csv", val_gate_rows)
    write_json(args.out / "selection.json", selection)
    print(f"Selection complete. Locked configuration saved to {args.out / 'selection.json'}")


def paired_stats(dataset, split, ref_name, cmp_name, y_true, ref_pred, cmp_pred):
    ref_ok = ref_pred == y_true
    cmp_ok = cmp_pred == y_true
    both_ok = int(np.sum(ref_ok & cmp_ok))
    both_err = int(np.sum((~ref_ok) & (~cmp_ok)))
    fixed = int(np.sum((~ref_ok) & cmp_ok))
    lost = int(np.sum(ref_ok & (~cmp_ok)))
    return {
        "dataset": dataset,
        "split": split,
        "reference": ref_name,
        "method": cmp_name,
        "n": int(len(y_true)),
        "both_correct": both_ok,
        "fixed": fixed,
        "lost": lost,
        "both_wrong": both_err,
        "net_gain": fixed - lost,
    }


def run_test(args, device):
    sel_path = args.out / "selection.json"
    require(sel_path.is_file(), f"Missing {sel_path}; run `select` first")
    selection = json.loads(sel_path.read_text(encoding="utf-8"))

    test_seed_rows = []
    test_ablation_rows = []
    test_metrics_rows = []
    test_per_class_rows = []
    test_exports_rows = []
    paired_rows = []
    test_gate_rows = []

    for ds in SIZES:
        sel = selection[ds]
        primary_method = sel["primary_method"]
        te = load_split_inputs(args.artifacts, ds, "test", need_logits=True)
        class_names = te["class_names"]
        num_classes = len(class_names)

        orig_eval = evaluate_logits(te["orig_logits"], te["y"], class_names)
        orig_params = (512 + 1) * num_classes
        test_ablation_rows.append(
            {
                "dataset": ds,
                "split": "test",
                "method": "orig_transfer",
                "params": orig_params,
                "seeds": 1,
                "acc_mean": orig_eval["accuracy"],
                "acc_std": 0.0,
                "f1_mean": orig_eval["macro_f1"],
                "f1_std": 0.0,
                "seed42_correct": orig_eval["correct"],
                "seed42_acc": orig_eval["accuracy"],
                "seed42_f1": orig_eval["macro_f1"],
                "infer_seconds_mean": 0.0,
            }
        )
        test_metrics_rows.append(
            {
                "dataset": ds,
                "split": "test",
                "method": "orig_transfer",
                "n": orig_eval["n"],
                "correct": orig_eval["correct"],
                "accuracy": orig_eval["accuracy"],
                "macro_f1": orig_eval["macro_f1"],
                "params": orig_params,
                "infer_seconds": 0.0,
            }
        )
        for pc in orig_eval["per_class"]:
            test_per_class_rows.append({"dataset": ds, "split": "test", "method": "orig_transfer", **pc})
        write_predictions_csv(
            args.out / ds / "test" / "orig_transfer_predictions.csv",
            te["ids"], te["labels"], orig_eval["y_pred"], class_names,
        )

        runs_dir = args.runs / ds / "heads"
        seed42_preds = {"orig_transfer": orig_eval["y_pred"]}
        primary_logits = None
        primary_eval = None

        for method in TRAINABLE_METHODS:
            accs, f1s, inf_secs = [], [], []
            s42_eval = None
            params = None
            for seed in SEEDS:
                ckpt = torch.load(runs_dir / f"{method}_seed{seed}.pt", map_location="cpu", weights_only=False)
                require(tuple(ckpt["class_names"]) == tuple(class_names), f"{ds}/{method}: class_names mismatch")
                sc = ckpt["scaler"]
                f3_te = apply_scaler(te["f3"], sc["m3"], sc["s3"])
                f4_te = apply_scaler(te["f4"], sc["m4"], sc["s4"])

                model = build_head(method, num_classes, dim3=f3_te.shape[1], dim4=f4_te.shape[1]).to(device)
                model.load_state_dict(ckpt["state_dict"], strict=True)
                params = count_params(model)

                if method == "gated_proj" and seed == SEEDS[0]:
                    logits, gates, inf_sec = predict_head(model, f3_te, f4_te, device, return_gate=True)
                    for ci, cname in enumerate(class_names):
                        mask = te["y"] == ci
                        g_c = gates[mask]
                        test_gate_rows.append(
                            {
                                "dataset": ds,
                                "split": "test",
                                "label_id": ci,
                                "label": cname,
                                "n": int(mask.sum()),
                                "gate_l3_mean": float(g_c.mean()),
                                "gate_l3_std": float(g_c.std()),
                                "gate_l4_mean": float(1.0 - g_c.mean()),
                            }
                        )
                else:
                    logits, inf_sec = predict_head(model, f3_te, f4_te, device)

                ev = evaluate_logits(logits, te["y"], class_names)
                accs.append(ev["accuracy"])
                f1s.append(ev["macro_f1"])
                inf_secs.append(inf_sec)

                test_seed_rows.append(
                    {
                        "dataset": ds,
                        "split": "test",
                        "method": method,
                        "seed": seed,
                        "params": params,
                        "best_epoch": ckpt["best_epoch"],
                        "correct": ev["correct"],
                        "n": ev["n"],
                        "accuracy": ev["accuracy"],
                        "macro_f1": ev["macro_f1"],
                        "loss": ev["loss"],
                        "infer_seconds": round(inf_sec, 6),
                    }
                )
                if seed == SEEDS[0]:
                    s42_eval = ev
                    seed42_preds[method] = ev["y_pred"]
                    test_metrics_rows.append(
                        {
                            "dataset": ds,
                            "split": "test",
                            "method": method,
                            "n": ev["n"],
                            "correct": ev["correct"],
                            "accuracy": ev["accuracy"],
                            "macro_f1": ev["macro_f1"],
                            "params": params,
                            "infer_seconds": round(inf_sec, 6),
                        }
                    )
                    for pc in ev["per_class"]:
                        test_per_class_rows.append({"dataset": ds, "split": "test", "method": method, **pc})
                    if method == primary_method:
                        primary_logits = logits
                        primary_eval = ev

            test_ablation_rows.append(
                {
                    "dataset": ds,
                    "split": "test",
                    "method": method,
                    "params": params,
                    "seeds": len(SEEDS),
                    "acc_mean": float(np.mean(accs)),
                    "acc_std": float(np.std(accs, ddof=0)),
                    "f1_mean": float(np.mean(f1s)),
                    "f1_std": float(np.std(f1s, ddof=0)),
                    "seed42_correct": s42_eval["correct"],
                    "seed42_acc": s42_eval["accuracy"],
                    "seed42_f1": s42_eval["macro_f1"],
                    "infer_seconds_mean": float(np.mean(inf_secs)),
                }
            )
            print(
                f"[test-3seed] {ds} {method:14s} F1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f} "
                f"Acc={np.mean(accs):.4f}+/-{np.std(accs):.4f}",
                flush=True,
            )

        # Export primary multilevel_scores.npz for test
        ml_test_path = args.artifacts / ds / "test" / "multilevel_scores.npz"
        handoff.save(ml_test_path, ds, "test", te["ids"], te["labels"], class_names, primary_logits, "logits")
        reloaded = handoff.load(ml_test_path, ds, "test", "logits")
        require(np.allclose(reloaded, primary_logits, atol=1e-6), f"{ml_test_path}: reload mismatch")

        write_predictions_csv(
            args.out / ds / "test" / "multilevel_predictions.csv",
            te["ids"], te["labels"], primary_eval["y_pred"], class_names,
        )
        write_confusion_csv(args.out / ds / "test" / "multilevel_confusion.csv", primary_eval["cm"], class_names)

        # Paired predictions across key methods
        paired_pred_rows = []
        for i, (sid, truth) in enumerate(zip(te["ids"], te["labels"], strict=True)):
            row = {"sample_id": sid, "y_true": truth}
            for m in ALL_METHODS:
                row[m] = class_names[int(seed42_preds[m][i])]
            row["multilevel"] = class_names[int(primary_eval["y_pred"][i])]
            paired_pred_rows.append(row)
        write_csv(args.out / ds / "test" / "paired_predictions.csv", paired_pred_rows)

        # Paired summary comparisons
        for ref_m in ("orig_transfer", "l3_linear", "l4_linear"):
            paired_rows.append(
                paired_stats(ds, "test", ref_m, f"multilevel({primary_method})", te["y"], seed42_preds[ref_m], primary_eval["y_pred"])
            )
        paired_rows.append(
            paired_stats(ds, "test", "orig_transfer", "l4_linear", te["y"], seed42_preds["orig_transfer"], seed42_preds["l4_linear"])
        )
        paired_rows.append(
            paired_stats(ds, "test", "equal_proj", "gated_proj", te["y"], seed42_preds["equal_proj"], seed42_preds["gated_proj"])
        )

        test_exports_rows.append(
            {
                "dataset": ds,
                "split": "test",
                "file": f"artifacts/{ds}/test/transfer_logits.npz",
                "kind": "logits",
                "shape": f"{te['orig_logits'].shape[0]}x{te['orig_logits'].shape[1]}",
                "sha256": te["sha"]["transfer_logits"],
                "method": "orig_transfer",
            }
        )
        test_exports_rows.append(
            {
                "dataset": ds,
                "split": "test",
                "file": f"artifacts/{ds}/test/multilevel_scores.npz",
                "kind": "logits",
                "shape": f"{primary_logits.shape[0]}x{primary_logits.shape[1]}",
                "sha256": sha(ml_test_path),
                "method": primary_method,
            }
        )

    write_csv(args.out / "test_seed_runs.csv", test_seed_rows)
    write_csv(args.out / "test_ablation.csv", test_ablation_rows)
    write_csv(args.out / "test_metrics.csv", test_metrics_rows)
    write_csv(args.out / "test_per_class.csv", test_per_class_rows)
    write_csv(args.out / "test_exports.csv", test_exports_rows)
    write_csv(args.out / "paired_comparison.csv", paired_rows)
    write_csv(args.out / "test_gate_stats.csv", test_gate_rows)
    print(f"Test evaluation complete. Results written to {args.out}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("select", "test"))
    parser.add_argument("--artifacts", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--out", type=Path, default=ROOT / "results/04")
    parser.add_argument("--runs", type=Path, default=ROOT / "runs/04")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--device", choices=("cpu", "cuda"), default=None)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(args.threads)

    if args.stage == "select":
        run_select(args, device)
    else:
        run_test(args, device)


if __name__ == "__main__":
    main()
