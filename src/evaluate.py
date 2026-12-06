"""Part 5: thresholds on fold 9, then ONE test run on fold 10.

  1. Load each model's best checkpoint (chosen in Part 4 by val macro AUROC).
  2. Thresholds: a model outputs a probability per class; to say yes/no we need a cut-off.
     For each class we pick the cut-off with the best F1 on VALIDATION (fold 9) only.
  3. Test (fold 10), using those thresholds unchanged: macro AUROC, per-class AUROC,
     per-class F1 / precision / recall, parameters and training time.
  4. Paired bootstrap on the test set (1,000 resamples, seed 42): how sure can we be that
     one model's macro AUROC is really higher than the CNN's? (No tuning happens here.)
  5. ROC curves per class for every model.

Nothing is tuned after looking at fold 10: the thresholds and checkpoints are fixed before it
is loaded. Outputs: results/test_results.md, results/test_results.csv, results/thresholds.json,
figures/roc_curves.png, data/cache/preds_{model}.npz (probabilities, for Part 6).

Run:  .\\.venv\\Scripts\\python.exe src\\evaluate.py
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.metrics import (f1_score, precision_recall_curve, precision_score,  # noqa: E402
                             recall_score, roc_auc_score, roc_curve)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, count_params  # noqa: E402
from train import load_to_gpu, predict  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

MODELS = ["cnn", "lstm", "bilstm"]
N_BOOT = 1000


def best_f1_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Cut-off that maximises F1 for one class (every distinct probability is tried)."""
    prec, rec, thr = precision_recall_curve(y, p)
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-12, None)
    return float(thr[np.argmax(f1)])


def class_metrics(y: np.ndarray, p: np.ndarray, thr: np.ndarray, classes: list[str]) -> pd.DataFrame:
    pred = (p >= thr).astype(int)
    rows = []
    for k, c in enumerate(classes):
        rows.append({"class": c, "auroc": roc_auc_score(y[:, k], p[:, k]),
                     "f1": f1_score(y[:, k], pred[:, k]),
                     "precision": precision_score(y[:, k], pred[:, k], zero_division=0),
                     "recall": recall_score(y[:, k], pred[:, k]),
                     "threshold": thr[k], "positives": int(y[:, k].sum())})
    return pd.DataFrame(rows)


def macro_auroc(y: np.ndarray, p: np.ndarray) -> float:
    return float(np.mean([roc_auc_score(y[:, k], p[:, k]) for k in range(y.shape[1])]))


def paired_bootstrap(y, p_a, p_b, seed: int) -> dict:
    """AUROC differences (a - b) on test, macro and per class: observed value, 95% interval and
    share of resamples where a is higher. Both models are scored on the SAME resampled ECGs."""
    rng = np.random.default_rng(seed)
    n, k, diffs = len(y), y.shape[1], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, n, n)
        yi = y[idx]
        if (yi.sum(axis=0) == 0).any():
            continue
        d = [roc_auc_score(yi[:, j], p_a[idx, j]) - roc_auc_score(yi[:, j], p_b[idx, j]) for j in range(k)]
        diffs.append(d + [np.mean(d)])
    diffs = np.array(diffs)                                    # (resamples, classes + macro)
    obs = [roc_auc_score(y[:, j], p_a[:, j]) - roc_auc_score(y[:, j], p_b[:, j]) for j in range(k)]
    obs.append(np.mean(obs))
    lo, hi = np.percentile(diffs, [2.5, 97.5], axis=0)
    return {"diff": np.array(obs), "lo": lo, "hi": hi, "share": (diffs > 0).mean(axis=0)}


def plot_roc(y_te, probs_te: dict, classes: list[str], fig_path: Path) -> None:
    fig, axes = plt.subplots(1, len(classes), figsize=(4 * len(classes), 4.6), sharey=True)
    for k, (ax, c) in enumerate(zip(axes, classes)):
        for i, (m, pr) in enumerate(probs_te.items()):
            fpr, tpr, _ = roc_curve(y_te[:, k], pr[:, k])
            ax.plot(fpr, tpr, color=f"C{i}", lw=1.4,
                    label=f"{m} (AUC {roc_auc_score(y_te[:, k], pr[:, k]):.3f})")
        ax.plot([0, 1], [0, 1], color="0.7", ls="--", lw=0.8)
        ax.set(title=c, xlabel="False positive rate", xlim=(0, 1), ylim=(0, 1.01))
        ax.legend(loc="lower right", fontsize=8)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("True positive rate")
    fig.suptitle("ROC curves on the test set (fold 10)")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    p, classes, bs = cfg["paths"], cfg["data"]["classes"], cfg["training"]["batch_size"]
    cache, res_dir = p["cache_dir"], p["results_dir"]
    dev = torch.device("cuda")
    train_info = json.loads((res_dir / "logs" / "train_summary.json").read_text())

    # --- 1-2) validation only: probabilities and thresholds, fixed before the test set is loaded
    X_va = load_to_gpu(cache / "Xp_val.npy", dev)
    y_va = np.load(cache / "y_val.npy")
    models, probs_va, thresholds = {}, {}, {}
    for m in MODELS:
        ckpt = torch.load(p["checkpoint_dir"] / f"{m}_best.pt", map_location=dev)
        model = build_model(m, cfg).to(dev)
        model.load_state_dict(ckpt["state_dict"])
        models[m] = model
        probs_va[m] = torch.sigmoid(predict(model, X_va, bs)).cpu().numpy()
        auc = macro_auroc(y_va, probs_va[m])
        assert abs(auc - ckpt["val_macro_auroc"]) < 1e-4, f"{m}: checkpoint does not reproduce val AUROC"
        thresholds[m] = np.array([best_f1_threshold(y_va[:, k], probs_va[m][:, k])
                                  for k in range(len(classes))])
        print(f"{m:7s} val macro AUROC {auc:.4f} (epoch {ckpt['epoch']}) | thresholds "
              + ", ".join(f"{c} {t:.2f}" for c, t in zip(classes, thresholds[m])))
    del X_va
    torch.cuda.empty_cache()
    (res_dir / "thresholds.json").write_text(json.dumps(
        {m: dict(zip(classes, map(float, t))) for m, t in thresholds.items()}, indent=2))

    # --- 3) the single test run on fold 10
    print("\n=== TEST (fold 10), thresholds fixed from fold 9 ===")
    X_te = load_to_gpu(cache / "Xp_test.npy", dev)
    y_te = np.load(cache / "y_test.npy")
    probs_te, per_class, summary = {}, {}, []
    for m in MODELS:
        probs_te[m] = torch.sigmoid(predict(models[m], X_te, bs)).cpu().numpy()
        np.savez(cache / f"preds_{m}.npz", val=probs_va[m], test=probs_te[m], thresholds=thresholds[m])
        df = class_metrics(y_te, probs_te[m], thresholds[m], classes)
        per_class[m] = df
        val_df = class_metrics(y_va, probs_va[m], thresholds[m], classes)
        summary.append({"model": m, "params": count_params(models[m]),
                        "macro_auroc": df["auroc"].mean(), "macro_f1": df["f1"].mean(),
                        "macro_precision": df["precision"].mean(), "macro_recall": df["recall"].mean(),
                        "val_macro_auroc": val_df["auroc"].mean(), "val_macro_f1": val_df["f1"].mean(),
                        "train_time_s": train_info[m]["train_time_s"],
                        "best_epoch": train_info[m]["best_epoch"]})
        print(f"{m:7s} test macro AUROC {df['auroc'].mean():.4f} | macro F1 {df['f1'].mean():.4f}")
    summ = pd.DataFrame(summary)

    # --- 4) is the difference real? paired bootstrap against the CNN
    boot = {}
    for m in MODELS[1:]:
        b = boot[m] = paired_bootstrap(y_te, probs_te[m], probs_te["cnn"], cfg["seed"])
        for j, name in enumerate(classes + ["macro"]):
            print(f"{m} - cnn {name:5s} AUROC: {b['diff'][j]:+.4f} (95% CI {b['lo'][j]:+.4f} .. "
                  f"{b['hi'][j]:+.4f}; {m} higher in {b['share'][j]:.0%} of resamples)")

    # --- save tables
    long = pd.concat([df.assign(model=m) for m, df in per_class.items()])
    long[["model", "class", "auroc", "f1", "precision", "recall", "threshold", "positives"]].to_csv(
        res_dir / "test_results.csv", index=False, float_format="%.4f")
    with open(res_dir / "test_results.md", "w", encoding="utf-8") as f:
        f.write("# Test results (fold 10, evaluated once)\n\n"
                "Checkpoints chosen by val macro AUROC; per-class thresholds chosen by best F1 on fold 9 "
                f"and applied unchanged to fold 10 ({len(y_te):,} ECGs).\n\n## Summary\n\n"
                "| Model | Params | Test macro AUROC | Test macro F1 | Macro precision | Macro recall | "
                "Val macro AUROC | Train time (s) |\n|---|---|---|---|---|---|---|---|\n")
        for r in summ.itertuples():
            f.write(f"| {r.model} | {r.params:,} | **{r.macro_auroc:.4f}** | {r.macro_f1:.4f} | "
                    f"{r.macro_precision:.4f} | {r.macro_recall:.4f} | {r.val_macro_auroc:.4f} | "
                    f"{r.train_time_s:.0f} |\n")
        f.write("\n## Test AUROC per class\n\n| Model | " + " | ".join(classes) + " |\n|---|"
                + "---|" * len(classes) + "\n")
        for m in MODELS:
            f.write(f"| {m} | " + " | ".join(f"{v:.3f}" for v in per_class[m]["auroc"]) + " |\n")
        for metric in ["f1", "precision", "recall"]:
            f.write(f"\n## Test {metric} per class\n\n| Model | " + " | ".join(classes) + " |\n|---|"
                    + "---|" * len(classes) + "\n")
            for m in MODELS:
                f.write(f"| {m} | " + " | ".join(f"{v:.3f}" for v in per_class[m][metric]) + " |\n")
        f.write("\n## Thresholds (from fold 9)\n\n| Model | " + " | ".join(classes) + " |\n|---|"
                + "---|" * len(classes) + "\n")
        for m in MODELS:
            f.write(f"| {m} | " + " | ".join(f"{t:.3f}" for t in thresholds[m]) + " |\n")
        f.write(f"\n## Is the difference real? (paired bootstrap, {N_BOOT} resamples of the test set)\n\n"
                "AUROC of the model minus AUROC of the CNN, on the same resampled ECGs. "
                "If the 95% interval contains 0, the test set cannot tell the two models apart.\n\n"
                "| Comparison | AUROC | Difference | 95% interval | Resamples where it is higher |\n"
                "|---|---|---|---|---|\n")
        for m, b in boot.items():
            for j, name in enumerate(classes + ["**macro**"]):
                f.write(f"| {m} - cnn | {name} | {b['diff'][j]:+.4f} | {b['lo'][j]:+.4f} .. "
                        f"{b['hi'][j]:+.4f} | {b['share'][j]:.0%} |\n")

    # --- 5) ROC curves: one panel per class, every model
    plot_roc(y_te, probs_te, classes, p["figure_dir"] / "roc_curves.png")
    print(f"\nSaved {res_dir / 'test_results.md'}, test_results.csv, thresholds.json, figures/roc_curves.png")


if __name__ == "__main__":
    main()
