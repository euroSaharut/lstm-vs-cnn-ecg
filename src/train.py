"""Part 4: train one model with the settings shared by every model (configs/config.yaml).

  - Loss BCEWithLogitsLoss (5 independent yes/no questions), AdamW lr 1e-3 wd 0.01, batch 64.
  - Up to 50 epochs; after each epoch measure val macro AUROC on fold 9. Keep the best model;
    stop if it has not improved for 8 epochs (early stopping).
  - LSTM / BiLSTM / GRU only: clip the gradient norm at 1.0 (stops rare huge updates).
  - Log per epoch: train loss, val loss, val macro AUROC, per-class val AUROC, time.
  - Fold 10 (test) is NOT loaded here at all.

The processed train/val arrays (~0.9 GB) are copied once to the GPU, so batches are cut
directly on the GPU (no DataLoader, little RAM). Shuffling uses a generator seeded with 42.

Outputs: checkpoints/{model}_best.pt, results/logs/{model}_log.csv, results/training_summary.md,
figures/training_curves.png (all models trained so far).

Run:  .\\.venv\\Scripts\\python.exe src\\train.py --model cnn      (cnn | lstm | bilstm | gru)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, count_params  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

RNNS = {"lstm", "bilstm", "gru"}
MODEL_ORDER = ["cnn", "lstm", "bilstm", "gru"]


def load_to_gpu(path: Path, dev, chunk: int = 2000) -> torch.Tensor:
    """Copy a (possibly large) .npy file to the GPU in chunks, so RAM use stays small."""
    X = np.load(path, mmap_mode="r")
    out = torch.empty(X.shape, dtype=torch.float32, device=dev)
    for i in range(0, len(X), chunk):
        out[i:i + chunk] = torch.from_numpy(np.array(X[i:i + chunk]))
    return out


@torch.no_grad()
def predict(model, X: torch.Tensor, bs: int) -> torch.Tensor:
    """Logits for every ECG in X (model in eval mode: no dropout, BatchNorm uses running stats)."""
    model.eval()
    return torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])


def macro_auroc(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, np.ndarray]:
    per_class = np.array([roc_auc_score(y_true[:, k], scores[:, k]) for k in range(y_true.shape[1])])
    return float(per_class.mean()), per_class


def plot_curves(log_dir: Path, fig_path: Path) -> None:
    logs = {m: pd.read_csv(log_dir / f"{m}_log.csv") for m in MODEL_ORDER
            if (log_dir / f"{m}_log.csv").exists()}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2))
    for i, (m, df) in enumerate(logs.items()):
        c = f"C{i}"
        axes[0].plot(df["epoch"], df["train_loss"], color=c, ls="--", lw=1, label=f"{m} train")
        axes[0].plot(df["epoch"], df["val_loss"], color=c, lw=1.5, label=f"{m} val")
        axes[1].plot(df["epoch"], df["val_macro_auroc"], color=c, lw=1.5, label=m)
        best = df["val_macro_auroc"].idxmax()
        axes[1].scatter(df["epoch"][best], df["val_macro_auroc"][best], color=c, zorder=3, s=25)
    axes[0].set(title="Loss (BCE)", xlabel="Epoch", ylabel="loss")
    axes[1].set(title="Validation macro AUROC (fold 9); dot = best epoch (saved)",
                xlabel="Epoch", ylabel="macro AUROC")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def write_summary(summary_json: Path, md_path: Path, classes: list[str]) -> None:
    runs = json.loads(summary_json.read_text())
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# Training summary (validation = fold 9; the test fold is not used here)\n\n"
                "| Model | Params | Best epoch | Epochs run | Best val macro AUROC | "
                + " | ".join(classes) + " | Train time (s) | s/epoch |\n"
                "|---|---|---|---|---|" + "---|" * len(classes) + "---|---|\n")
        for m in MODEL_ORDER:
            if m in runs:
                r = runs[m]
                f.write(f"| {m} | {r['params']:,} | {r['best_epoch']} | {r['epochs_run']} | "
                        f"**{r['best_val_auroc']:.4f}** | "
                        + " | ".join(f"{v:.3f}" for v in r["best_val_auroc_per_class"])
                        + f" | {r['train_time_s']:.0f} | {r['train_time_s'] / r['epochs_run']:.1f} |\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=MODEL_ORDER)
    args = parser.parse_args()
    name = args.model

    cfg = load_config()
    tr, p, classes = cfg["training"], cfg["paths"], cfg["data"]["classes"]
    set_seed(cfg["seed"])
    assert torch.cuda.is_available(), "CUDA not available"
    dev = torch.device("cuda")
    for d in [p["checkpoint_dir"], p["results_dir"] / "logs", p["figure_dir"]]:
        d.mkdir(parents=True, exist_ok=True)

    cache = p["cache_dir"]
    X_tr, X_va = load_to_gpu(cache / "Xp_train.npy", dev), load_to_gpu(cache / "Xp_val.npy", dev)
    y_tr = torch.from_numpy(np.load(cache / "y_train.npy")).to(dev)
    y_va_np = np.load(cache / "y_val.npy")
    y_va = torch.from_numpy(y_va_np).to(dev)
    print(f"Train {tuple(X_tr.shape)}, val {tuple(X_va.shape)} on {torch.cuda.get_device_name(0)}")

    set_seed(cfg["seed"])                        # same starting weights every run
    model = build_model(name, cfg).to(dev)
    n_params = count_params(model)
    loss_fn = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=tr["lr"], weight_decay=tr["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"])  # shuffling order, repeatable
    bs, clip = tr["batch_size"], (tr["lstm_grad_clip"] if name in RNNS else None)
    ckpt_path = p["checkpoint_dir"] / f"{name}_best.pt"
    print(f"Model {name}: {n_params:,} parameters | grad clip: {clip} | "
          f"max {tr['max_epochs']} epochs, patience {tr['patience']}\n")

    log, best, best_epoch, bad, t_start = [], -1.0, 0, 0, time.time()
    for epoch in range(1, tr["max_epochs"] + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(len(X_tr), generator=gen).to(dev)
        total, n = 0.0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(X_tr[idx]), y_tr[idx])
            loss.backward()
            if clip:
                nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            total += loss.item() * len(idx); n += len(idx)
        train_loss = total / n

        # validate in training-size batches and release the cache afterwards: on an 8 GB card
        # bigger eval batches made PyTorch hold so much memory that Windows spilled it to RAM
        logits = predict(model, X_va, bs)
        val_loss = loss_fn(logits, y_va).item()
        auroc, per_class = macro_auroc(y_va_np, torch.sigmoid(logits).cpu().numpy())
        gpu_mb = torch.cuda.max_memory_reserved() / 2**20
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        dt = time.time() - t0

        improved = auroc > best
        if improved:
            best, best_epoch, bad = auroc, epoch, 0
            torch.save({"model": name, "state_dict": model.state_dict(), "epoch": epoch,
                        "val_macro_auroc": auroc, "val_auroc_per_class": per_class.tolist(),
                        "classes": classes, "config": {k: cfg[k] for k in ("models", "training", "seed")}},
                       ckpt_path)
        else:
            bad += 1
        log.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                    "val_macro_auroc": auroc, **{f"auroc_{c}": v for c, v in zip(classes, per_class)},
                    "time_s": dt, "gpu_mb": gpu_mb})
        print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
              f"val macro AUROC {auroc:.4f} | {dt:5.1f} s | GPU {gpu_mb:5.0f} MB"
              + ("  * best, saved" if improved else ""),
              flush=True)
        pd.DataFrame(log).to_csv(p["results_dir"] / "logs" / f"{name}_log.csv", index=False)
        if bad >= tr["patience"]:
            print(f"Early stopping: no improvement for {tr['patience']} epochs.")
            break

    train_time = time.time() - t_start
    best_row = log[best_epoch - 1]
    print(f"\nBest val macro AUROC {best:.4f} at epoch {best_epoch} "
          f"({len(log)} epochs, {train_time:.0f} s). Saved {ckpt_path}")
    print("Per-class val AUROC at best epoch: "
          + ", ".join(f"{c} {best_row[f'auroc_{c}']:.3f}" for c in classes))

    summary_json = p["results_dir"] / "logs" / "train_summary.json"
    runs = json.loads(summary_json.read_text()) if summary_json.exists() else {}
    runs[name] = {"params": n_params, "best_epoch": best_epoch, "epochs_run": len(log),
                  "best_val_auroc": best,
                  "best_val_auroc_per_class": [best_row[f"auroc_{c}"] for c in classes],
                  "train_time_s": train_time}
    summary_json.write_text(json.dumps(runs, indent=2))
    write_summary(summary_json, p["results_dir"] / "training_summary.md", classes)
    plot_curves(p["results_dir"] / "logs", p["figure_dir"] / "training_curves.png")
    print(f"Updated {p['results_dir'] / 'training_summary.md'} and figures/training_curves.png")


if __name__ == "__main__":
    main()
