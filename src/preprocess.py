"""Part 2: bandpass filter + per-lead standardisation (statistics from TRAINING data only).

  1. Butterworth bandpass 0.5-40 Hz, order 3, applied with filtfilt (forwards and
     backwards, so the waves are not shifted in time). It removes:
       - baseline wander (< 0.5 Hz: slow drift from breathing / body movement)
       - high-frequency noise (> 40 Hz: muscle activity, mains hum at 50 Hz)
  2. For each of the 12 leads, compute mean and std over all TRAINING ECGs and time
     steps (after filtering), then apply (x - mean) / std to train, val and test.
     Val/test statistics are never used, so no information leaks from them.
  3. Save data/cache/Xp_{split}.npy (processed signals) and norm_stats.npz, plus
     figures/filtering_before_after.png and results/norm_stats.md.

Works in chunks read straight from disk (memory-mapped), so it needs little RAM.

Run:  .\\.venv\\Scripts\\python.exe src\\preprocess.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.signal import butter, filtfilt  # noqa: E402
from tqdm import tqdm  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import load_config, set_seed  # noqa: E402

SPLITS = ["train", "val", "test"]
CHUNK = 1000  # ECGs per chunk


def make_filter(cfg: dict):
    pp, fs = cfg["preprocessing"], cfg["data"]["sampling_rate"]
    return butter(pp["filter_order"], [pp["bandpass_low"], pp["bandpass_high"]],
                  btype="bandpass", fs=fs)


def bandpass(x: np.ndarray, b, a) -> np.ndarray:
    """x: (n, 1000, 12) -> filtered along the time axis (axis 1)."""
    return filtfilt(b, a, x, axis=1).astype(np.float32)


def filter_split(src: Path, dst: Path, b, a, desc: str):
    """Filter one split chunk by chunk into dst. Returns per-lead sum, sum of squares, count."""
    X = np.load(src, mmap_mode="r")
    out = np.lib.format.open_memmap(dst, mode="w+", dtype=np.float32, shape=X.shape)
    s = np.zeros(X.shape[2]); ss = np.zeros(X.shape[2]); n = 0
    for i in tqdm(range(0, len(X), CHUNK), desc=desc, unit="chunk"):
        f = bandpass(np.asarray(X[i:i + CHUNK]), b, a)
        out[i:i + CHUNK] = f
        f64 = f.astype(np.float64)
        s += f64.sum(axis=(0, 1)); ss += (f64 ** 2).sum(axis=(0, 1)); n += f.shape[0] * f.shape[1]
    out.flush()
    del out
    return s, ss, n


def standardize_inplace(path: Path, mean: np.ndarray, std: np.ndarray) -> None:
    X = np.load(path, mmap_mode="r+")
    for i in range(0, len(X), CHUNK):
        X[i:i + CHUNK] = (X[i:i + CHUNK] - mean) / std
    X.flush()
    del X


def per_lead_stats(path: Path) -> tuple[np.ndarray, np.ndarray]:
    X = np.load(path, mmap_mode="r")
    s = np.zeros(X.shape[2]); ss = np.zeros(X.shape[2]); n = 0
    for i in range(0, len(X), CHUNK):
        c = np.asarray(X[i:i + CHUNK], dtype=np.float64)
        s += c.sum(axis=(0, 1)); ss += (c ** 2).sum(axis=(0, 1)); n += c.shape[0] * c.shape[1]
    mean = s / n
    return mean, np.sqrt(ss / n - mean ** 2)


def plot_before_after(raw: np.ndarray, filt: np.ndarray, leads: list[str], fig_path: Path,
                      title: str) -> None:
    t = np.arange(raw.shape[0]) / 100
    show = [leads.index("II"), leads.index("V2")]
    fig, axes = plt.subplots(len(show), 1, figsize=(12, 5.5), sharex=True)
    for ax, j in zip(axes, show):
        ax.plot(t, raw[:, j], lw=0.8, color="0.6", label="raw")
        ax.plot(t, filt[:, j], lw=0.9, color="C0", label="bandpass 0.5-40 Hz")
        ax.axhline(0, color="k", lw=0.4)
        ax.set_ylabel(f"lead {leads[j]} (mV)")
        ax.legend(loc="upper right", fontsize=8)
    axes[0].set_title(title)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    fig.savefig(fig_path, dpi=150)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    p, classes = cfg["paths"], cfg["data"]["classes"]
    cache, fig_dir, res_dir = p["cache_dir"], p["figure_dir"], p["results_dir"]
    leads = [l.strip().upper() for l in (cache / "lead_names.csv").read_text().split()[1:]]
    b, a = make_filter(cfg)

    # 1) filter every split; the sums from TRAIN give the normalisation statistics
    sums = {s: filter_split(cache / f"X_{s}.npy", cache / f"Xp_{s}.npy", b, a, f"Filtering {s}")
            for s in SPLITS}
    s, ss, n = sums["train"]
    mean = s / n
    std = np.sqrt(ss / n - mean ** 2)
    np.savez(cache / "norm_stats.npz", mean=mean.astype(np.float32), std=std.astype(np.float32),
             leads=np.array(leads))

    # 2) standardise all three splits with the TRAIN mean/std
    for sp in SPLITS:
        standardize_inplace(cache / f"Xp_{sp}.npy", mean.astype(np.float32), std.astype(np.float32))

    # 3) checks: train should be mean 0 / std 1 per lead; val and test only close to it
    rows = []
    for sp in SPLITS:
        m, sd = per_lead_stats(cache / f"Xp_{sp}.npy")
        rows.append((sp, m, sd))
        print(f"{sp:5s} per-lead mean in [{m.min():+.3f}, {m.max():+.3f}], "
              f"std in [{sd.min():.3f}, {sd.max():.3f}]")
        Xp = np.load(cache / f"Xp_{sp}.npy", mmap_mode="r")
        assert Xp.shape == np.load(cache / f"X_{sp}.npy", mmap_mode="r").shape
        assert np.isfinite(Xp[:CHUNK]).all() and np.isfinite(Xp[-CHUNK:]).all()
    m_tr, sd_tr = rows[0][1], rows[0][2]
    assert np.abs(m_tr).max() < 1e-3 and np.abs(sd_tr - 1).max() < 1e-3, "train is not standardised"
    print("Check passed: train is mean 0 / std 1 for every lead.")

    with open(res_dir / "norm_stats.md", "w", encoding="utf-8") as f:
        f.write("# Per-lead normalisation statistics\n\n"
                "Computed on the **filtered training set only** (folds 1-8) and applied unchanged "
                "to val and test. Units: mV.\n\n| Lead | mean | std |\n|---|---|---|\n")
        for l, mu, sd in zip(leads, mean, std):
            f.write(f"| {l} | {mu:+.5f} | {sd:.5f} |\n")
        f.write("\n## After standardisation (per-lead range over the 12 leads)\n\n"
                "| Split | mean | std |\n|---|---|---|\n")
        for sp, m, sd in rows:
            f.write(f"| {sp} | {m.min():+.3f} .. {m.max():+.3f} | {sd.min():.3f} .. {sd.max():.3f} |\n")

    # 4) figure: one training ECG before and after filtering (in mV, before standardising)
    i = 0
    raw = np.asarray(np.load(cache / "X_train.npy", mmap_mode="r")[i])
    y = np.load(cache / "y_train.npy")[i]
    labels = [c for c, v in zip(classes, y) if v]
    plot_before_after(raw, bandpass(raw[None], b, a)[0], leads, fig_dir / "filtering_before_after.png",
                      f"Training ECG #{i} before and after the bandpass filter. Labels: {labels}")
    print(f"Saved {cache / 'norm_stats.npz'}, Xp_*.npy, "
          f"{fig_dir / 'filtering_before_after.png'} and {res_dir / 'norm_stats.md'}")


if __name__ == "__main__":
    main()
