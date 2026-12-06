"""Part 1, steps 2-5: labels, official split, .npy cache, checks and figures.

  1. Labels: map each ECG's diagnosis codes (only those with diagnostic == 1) to the
     5 superclasses NORM, MI, STTC, CD, HYP. One ECG can have several (multi-hot).
     ECGs with no superclass are dropped.
  2. Split with strat_fold: train = folds 1-8, val = fold 9, test = fold 10.
  3. Read every 100 Hz ECG with wfdb.rdsamp (1,000 steps x 12 leads, in mV) and cache
     X_{split}.npy / y_{split}.npy in data/cache. Signals are saved RAW: filtering and
     standardisation happen in Part 2.
  4. Check the counts: 21,388 ECGs; train 17,084 / val 2,146 / test 2,158.
  5. Save figures/class_counts.png, figures/example_ecg_raw.png, results/class_counts.md.

Run:  .\\.venv\\Scripts\\python.exe src\\prepare_data.py          (add --rebuild to redo the cache)
"""
import argparse
import ast
import sys
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save figures to files, no window
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import wfdb  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, set_seed  # noqa: E402

warnings.filterwarnings("ignore", message="rdsamp is deprecated")

SPLITS = ["train", "val", "test"]


def make_labels(raw_dir: Path, classes: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    df = pd.read_csv(raw_dir / "ptbxl_database.csv", index_col="ecg_id")
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)  # text -> dict

    scp = pd.read_csv(raw_dir / "scp_statements.csv", index_col=0)
    scp = scp[scp["diagnostic"] == 1]                    # diagnostic codes only
    code_to_class = scp["diagnostic_class"].to_dict()    # e.g. 'IMI' -> 'MI'

    df["superclasses"] = df["scp_codes"].apply(
        lambda codes: sorted({code_to_class[c] for c in codes if c in code_to_class}))
    n_all = len(df)
    df = df[df["superclasses"].map(len) > 0].copy()      # drop ECGs with no class
    print(f"ECGs in CSV: {n_all:,}; with at least one class: {len(df):,} "
          f"(dropped {n_all - len(df):,})")

    y = np.array([[int(c in s) for c in classes] for s in df["superclasses"]], dtype=np.float32)
    return df, y


def split_indices(df: pd.DataFrame, folds_cfg: dict) -> dict[str, np.ndarray]:
    folds = df["strat_fold"].values
    return {s: np.where(np.isin(folds, folds_cfg[s]))[0] for s in SPLITS}


def build_cache(df, y, idx, raw_dir: Path, cache_dir: Path, fname_col: str) -> None:
    cache_dir.mkdir(parents=True, exist_ok=True)
    X = np.zeros((len(df), 1000, 12), dtype=np.float32)
    for i, fname in enumerate(tqdm(df[fname_col], desc="Reading ECGs", unit="ecg")):
        signal, meta = wfdb.rdsamp(str(raw_dir / fname))
        X[i] = signal
    for s in SPLITS:
        np.save(cache_dir / f"X_{s}.npy", X[idx[s]])
        np.save(cache_dir / f"y_{s}.npy", y[idx[s]])

    # which ECG is in which row, so any result can be traced back to its record
    split_of = np.empty(len(df), dtype=object)
    for s in SPLITS:
        split_of[idx[s]] = s
    meta_df = df[["patient_id", "strat_fold", fname_col]].copy()
    meta_df["superclasses"] = df["superclasses"].map(",".join)
    meta_df["split"] = split_of
    meta_df.to_csv(cache_dir / "meta.csv")
    pd.Series(meta["sig_name"]).to_csv(cache_dir / "lead_names.csv", index=False, header=["lead"])
    print(f"Saved cache to {cache_dir}")


def check_counts(data: dict, expected: dict) -> None:
    for s in SPLITS:
        X, y = data[f"X_{s}"], data[f"y_{s}"]
        assert len(X) == expected[s], f"{s}: expected {expected[s]}, got {len(X)}. Check labels/split!"
        assert len(y) == len(X)
        assert X.shape[1:] == (1000, 12), f"{s}: bad shape {X.shape}"
        assert not np.isnan(X).any(), f"{s} contains NaN values"
        assert (y.sum(axis=1) > 0).all(), f"{s} has an ECG with no class"
    total = sum(len(data[f"X_{s}"]) for s in SPLITS)
    assert total == expected["total"], f"total: expected {expected['total']}, got {total}"
    print(f"All checks passed: {total:,} ECGs, train/val/test = "
          + " / ".join(f"{len(data[f'X_{s}']):,}" for s in SPLITS))


def save_figures(data: dict, classes: list[str], fig_dir: Path, results_dir: Path) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    counts = pd.DataFrame({s: data[f"y_{s}"].sum(axis=0).astype(int) for s in SPLITS}, index=classes)
    counts["total"] = counts.sum(axis=1)
    print("\nClass counts (one ECG can have several classes):\n" + counts.to_string())

    n_labels = pd.Series(np.concatenate([data[f"y_{s}"] for s in SPLITS]).sum(axis=1).astype(int))
    per_ecg = n_labels.value_counts().sort_index()
    print("\nNumber of classes per ECG:\n" + per_ecg.to_string())

    with open(results_dir / "class_counts.md", "w", encoding="utf-8") as f:
        f.write("# Class counts per split\n\nOne ECG can have several classes.\n\n")
        f.write("| Class | " + " | ".join(counts.columns) + " |\n")
        f.write("|---" * (len(counts.columns) + 1) + "|\n")
        for c, row in counts.iterrows():
            f.write(f"| {c} | " + " | ".join(f"{v:,}" for v in row) + " |\n")
        f.write("| **ECGs** | " + " | ".join(f"{len(data[f'y_{s}']):,}" for s in SPLITS)
                + f" | {len(n_labels):,} |\n\n")
        f.write("## Classes per ECG\n\n| Classes | ECGs |\n|---|---|\n")
        for k, v in per_ecg.items():
            f.write(f"| {k} | {v:,} |\n")

    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(classes))
    for i, s in enumerate(SPLITS):
        ax.bar(x + (i - 1) * 0.27, counts[s], width=0.27, label=s)
    ax.set_xticks(x, classes)
    ax.set_ylabel("Number of ECGs")
    ax.set_title("Class counts per split (one ECG can have several classes)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "class_counts.png", dpi=150)
    plt.close(fig)

    i = 0
    t = np.arange(1000) / 100
    labels = [c for c, v in zip(classes, data["y_train"][i]) if v]
    fig, ax = plt.subplots(figsize=(12, 3))
    ax.plot(t, data["X_train"][i, :, 1], lw=0.8)   # column 1 = lead II
    ax.set_title(f"Training ECG #{i}, lead II (raw). Labels: {labels}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("mV")
    fig.tight_layout()
    fig.savefig(fig_dir / "example_ecg_raw.png", dpi=150)
    plt.close(fig)
    print(f"\nSaved figures to {fig_dir} and table to {results_dir / 'class_counts.md'}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rebuild", action="store_true", help="rebuild the .npy cache")
    args = parser.parse_args()

    cfg = load_config()
    set_seed(cfg["seed"])
    p, d = cfg["paths"], cfg["data"]
    classes = d["classes"]

    df, y = make_labels(p["raw_dir"], classes)
    idx = split_indices(df, d["folds"])
    for s in SPLITS:
        print(f"{s:5s}: {len(idx[s]):6,d} ECGs")

    cache_files = [p["cache_dir"] / f"{a}_{s}.npy" for s in SPLITS for a in "Xy"]
    if args.rebuild or not all(f.exists() for f in cache_files):
        fname_col = "filename_lr" if d["sampling_rate"] == 100 else "filename_hr"
        build_cache(df, y, idx, p["raw_dir"], p["cache_dir"], fname_col)
    else:
        print("Cache found: loading it (use --rebuild to redo).")

    data = {f.stem: np.load(f) for f in cache_files}
    for k, v in data.items():
        print(f"{k:8s} {str(v.shape):18s} {v.dtype}")
    check_counts(data, d["expected_counts"])
    save_figures(data, classes, p["figure_dir"], p["results_dir"])


if __name__ == "__main__":
    main()
