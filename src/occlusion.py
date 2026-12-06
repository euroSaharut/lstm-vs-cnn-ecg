"""Part 6: occlusion maps - which part of the ECG did the model use?

Idea: hide one piece of the ECG (set it to 0, which is the average after standardisation) and
see how much the model's probability for a class DROPS. A big drop = the model needed that piece.

  1. Maps (task spec): split the 10 s ECG into twenty 0.5 s windows; hide one window at a time
     (all 12 leads); plot the drop as a coloured overlay on lead II and chest lead V2, for the
     CNN and the LSTM side by side, on the SAME test ECGs:
       - 2 correctly predicted test ECGs each for MI, STTC and CD (single-label ECGs that both
         models get exactly right, most confident first)
       - 2 wrong predictions: an MI that both models miss, and a NORM ECG both call MI
  2. ST-segment check (extra): 0.5 s windows are too coarse to separate a QRS spike from the ST
     segment right after it (a beat is ~0.8 s), and hiding one beat hardly matters because the
     other ~10 beats look the same. So we hide the SAME 0.1 s part of EVERY beat at once (aligned
     on the QRS spike) and slide that mask from 0.3 s before to 0.5 s after the spike, over ALL
     test ECGs of the class that both models predict correctly. If the model uses the ST segment,
     the drop should peak about 0.05-0.25 s after the spike.

Explaining the test predictions does not change any model or threshold (no tuning).
Outputs: figures/occlusion/*.png, figures/occlusion_beat_profile.png, results/occlusion.md

Run:  .\\.venv\\Scripts\\python.exe src\\occlusion.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from scipy.signal import find_peaks  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

MODELS = ["cnn", "lstm"]
FS = 100
WIN = 50            # 0.5 s windows for the maps (task spec)
FINE = 10           # 0.1 s windows for the beat-aligned ST check
PRE, POST = 30, 50  # beat profile from 0.3 s before to 0.5 s after the spike
REGIONS = {"before QRS (-0.30..-0.05 s)": (-0.30, -0.05), "QRS spike (-0.05..+0.05 s)": (-0.05, 0.05),
           "ST segment (+0.05..+0.25 s)": (0.05, 0.25), "T wave (+0.25..+0.50 s)": (0.25, 0.50)}
SHOW_LEADS = ["II", "V2"]


@torch.no_grad()
def occlusion(model, x: torch.Tensor, win: int, logit: bool = False) -> np.ndarray:
    """x: (1000, 12). Returns drop[w, class] = score(full ECG) - score(window w hidden), where the
    score is the probability (maps, as in the task) or the log-odds (beat check: log-odds do not
    flatten out near P = 1, so ECGs the model is very sure about still show which part mattered)."""
    n_win = x.shape[0] // win
    batch = x.unsqueeze(0).repeat(n_win + 1, 1, 1)
    for w in range(n_win):
        batch[w + 1, w * win:(w + 1) * win, :] = 0.0
    s = model(batch)
    s = (s if logit else torch.sigmoid(s)).cpu().numpy()
    return s[0] - s[1:]


def qrs_peaks(x: np.ndarray) -> np.ndarray:
    """Find the big spikes (QRS complexes): where the 12 leads change fastest together."""
    energy = (np.diff(x, axis=0) ** 2).sum(axis=1)
    energy = np.convolve(energy, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(energy, distance=30, height=0.25 * np.percentile(energy, 99))
    return peaks


PHASE_STARTS = np.arange(-PRE, POST - FINE + 1, 5)   # 0.1 s mask, moved in 0.05 s steps


@torch.no_grad()
def phase_profile(model, x: torch.Tensor, peaks: np.ndarray, k: int) -> np.ndarray | None:
    """Hide the SAME 0.1 s part of EVERY heartbeat at once (e.g. the ST segment of all beats),
    for mask positions from 0.3 s before to 0.5 s after the QRS spike. Returns the drop in the
    class log-odds for each position. Hiding one beat only would hardly matter, because the other
    ~10 beats show the same pattern."""
    if len(peaks) < 2:
        return None
    batch = x.unsqueeze(0).repeat(len(PHASE_STARTS) + 1, 1, 1)
    for i, s in enumerate(PHASE_STARTS):
        for r in peaks:
            a, b = max(r + s, 0), min(r + s + FINE, x.shape[0])
            if a < b:
                batch[i + 1, a:b, :] = 0.0
    logits = model(batch)[:, k].cpu().numpy()
    return logits[0] - logits[1:]


def pick_examples(y, probs, thr, classes, meta_te) -> list[dict]:
    pred = {m: probs[m] >= thr[m] for m in MODELS}
    exact = np.logical_and.reduce([(pred[m] == y.astype(bool)).all(axis=1) for m in MODELS])
    single = y.sum(axis=1) == 1
    ex = []
    for c in ["MI", "STTC", "CD"]:
        k = classes.index(c)
        # confident but not saturated (P near 0.8 for both models): at P = 1.00 hiding any single
        # window barely moves the probability, so the map would be blank
        cand = np.where(single & (y[:, k] == 1) & exact)[0]
        conf = np.minimum(probs["cnn"][cand, k], probs["lstm"][cand, k])
        for i in cand[np.argsort(np.abs(conf - 0.8))][:2]:
            ex.append({"idx": int(i), "target": c, "kind": f"correct {c}"})
    k = classes.index("MI")
    both_miss = np.where(single & (y[:, k] == 1) & ~pred["cnn"][:, k] & ~pred["lstm"][:, k])[0]
    if len(both_miss):
        conf = np.maximum(probs["cnn"][both_miss, k], probs["lstm"][both_miss, k])
        ex.append({"idx": int(both_miss[np.argmin(conf)]), "target": "MI", "kind": "wrong: MI missed"})
    n = classes.index("NORM")
    false_mi = np.where(single & (y[:, n] == 1) & pred["cnn"][:, k] & pred["lstm"][:, k])[0]
    if len(false_mi):
        conf = np.minimum(probs["cnn"][false_mi, k], probs["lstm"][false_mi, k])
        ex.append({"idx": int(false_mi[np.argmax(conf)]), "target": "MI", "kind": "wrong: NORM called MI"})
    for e in ex:
        e["ecg_id"] = int(meta_te.index[e["idx"]])
    return ex


def plot_example(e, x_mv, drops, probs, thr, y, classes, leads, fig_path) -> None:
    k = classes.index(e["target"])
    t = np.arange(x_mv.shape[0]) / FS
    vmax = max(np.abs(drops[m][:, k]).max() for m in MODELS) or 1e-6
    norm, cmap = TwoSlopeNorm(vcenter=0, vmin=-vmax, vmax=vmax), plt.get_cmap("RdBu_r")
    fig, axes = plt.subplots(len(SHOW_LEADS), len(MODELS), figsize=(15, 5.2), sharex=True)
    for col, m in enumerate(MODELS):
        for row, lead in enumerate(SHOW_LEADS):
            ax, j = axes[row, col], leads.index(lead)
            for w, d in enumerate(drops[m][:, k]):
                ax.axvspan(w * WIN / FS, (w + 1) * WIN / FS, color=cmap(norm(d)), alpha=0.85, lw=0)
            ax.plot(t, x_mv[:, j], color="k", lw=0.8)
            ax.set_ylabel(f"lead {lead} (mV)")
            if row == 0:
                said = "yes" if probs[m][e["idx"], k] >= thr[m][k] else "no"
                ax.set_title(f"{m.upper()}: P({e['target']}) = {probs[m][e['idx'], k]:.2f} "
                             f"(threshold {thr[m][k]:.2f} -> {said})", fontsize=10)
        axes[-1, col].set_xlabel("Time (s)")
    true = [c for c, v in zip(classes, y[e["idx"]]) if v]
    fig.suptitle(f"Test ECG {e['ecg_id']} ({e['kind']}; true labels: {', '.join(true)}). "
                 f"Red = hiding this 0.5 s window lowers P({e['target']})", fontsize=11)
    fig.tight_layout(rect=(0, 0, 0.90, 0.95))
    cax = fig.add_axes((0.915, 0.12, 0.012, 0.74))
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax,
                 label=f"drop in P({e['target']})")
    fig.savefig(fig_path, dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    p, classes = cfg["paths"], cfg["data"]["classes"]
    cache, fig_dir = p["cache_dir"], p["figure_dir"]
    (fig_dir / "occlusion").mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda")

    X = np.load(cache / "Xp_test.npy", mmap_mode="r")
    y = np.load(cache / "y_test.npy")
    meta = pd.read_csv(cache / "meta.csv", index_col="ecg_id")
    meta_te = meta[meta["split"] == "test"]
    assert len(meta_te) == len(y)
    leads = [l.upper() for l in pd.read_csv(cache / "lead_names.csv")["lead"]]
    ns = np.load(cache / "norm_stats.npz")
    probs, thr, models = {}, {}, {}
    for m in MODELS:
        pr = np.load(cache / f"preds_{m}.npz")
        probs[m], thr[m] = pr["test"], pr["thresholds"]
        models[m] = build_model(m, cfg).to(dev)
        models[m].load_state_dict(torch.load(p["checkpoint_dir"] / f"{m}_best.pt", map_location=dev)["state_dict"])
        models[m].eval()

    # --- 1) maps for the chosen examples
    examples = pick_examples(y, probs, thr, classes, meta_te)
    rows = []
    for n, e in enumerate(examples, 1):
        x = torch.from_numpy(np.array(X[e["idx"]])).to(dev)
        drops = {m: occlusion(models[m], x, WIN) for m in MODELS}
        x_mv = np.array(X[e["idx"]]) * ns["std"] + ns["mean"]      # back to filtered mV for display
        name = f"{n:02d}_{e['kind'].replace('wrong: ', 'wrong_').replace(' ', '_')}_ecg{e['ecg_id']}.png"
        plot_example(e, x_mv, drops, probs, thr, y, classes, leads, fig_dir / "occlusion" / name)
        k = classes.index(e["target"])
        rows.append({**e, "file": name, "true": ",".join(c for c, v in zip(classes, y[e["idx"]]) if v),
                     **{f"p_{m}": probs[m][e["idx"], k] for m in MODELS},
                     **{f"top_{m}": ", ".join(f"{w * 0.5:.1f}-{w * 0.5 + 0.5:.1f}s"
                                              for w in np.argsort(-drops[m][:, k])[:3]) for m in MODELS}})
        print(f"{name}: P({e['target']}) cnn {probs['cnn'][e['idx'], k]:.2f} lstm {probs['lstm'][e['idx'], k]:.2f}")

    # --- 2) beat-aligned ST check over all correctly predicted test ECGs of MI and STTC
    pos = (PHASE_STARTS + FINE / 2) / FS       # centre of each 0.1 s mask, relative to the spike
    profiles, counts = {}, {}
    for c in ["MI", "STTC"]:
        k = classes.index(c)
        idx = np.where((y[:, k] == 1) & (probs["cnn"][:, k] >= thr["cnn"][k])
                       & (probs["lstm"][:, k] >= thr["lstm"][k]))[0]
        counts[c] = len(idx)
        for m in MODELS:
            prof = []
            for i in idx:
                xi = np.array(X[i])
                bp = phase_profile(models[m], torch.from_numpy(xi).to(dev), qrs_peaks(xi), k)
                if bp is not None:
                    prof.append(bp)
            profiles[(c, m)] = np.mean(prof, axis=0)
        print(f"Beat profile {c}: {len(idx)} correctly predicted test ECGs")

    region_means = {key: {r: float(prof[(pos >= a) & (pos <= b)].mean()) for r, (a, b) in REGIONS.items()}
                    for key, prof in profiles.items()}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), sharey=True)
    for ax, c in zip(axes, ["MI", "STTC"]):
        for (a, b), col in zip(REGIONS.values(), ["0.95", "#fde0c5", "#c6e3f7", "#e2f0d9"]):
            ax.axvspan(a, b, color=col, lw=0)
        for i, m in enumerate(MODELS):
            ax.plot(pos, profiles[(c, m)], color=f"C{i}", lw=1.8, marker="o", ms=3, label=m.upper())
        ax.axvline(0, color="k", lw=0.6, ls=":")
        ax.axhline(0, color="k", lw=0.6)
        ax.set(title=f"{c}: mean over {counts[c]} correctly predicted test ECGs",
               xlabel="Centre of the 0.1 s mask, relative to the QRS spike (s)",
               xlim=(-PRE / FS, POST / FS))
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("drop in log-odds of the class\n(0.1 s hidden in every beat)")
    for ax in axes:
        top = ax.get_ylim()[1]
        for name, (a, b) in REGIONS.items():
            ax.text((a + b) / 2, top * 0.97, name.split(" (")[0], ha="center", va="top", fontsize=8)
    fig.suptitle("Which part of the heartbeat matters? The same 0.1 s part is hidden in EVERY beat at once",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(fig_dir / "occlusion_beat_profile.png", dpi=150)
    plt.close(fig)

    with open(p["results_dir"] / "occlusion.md", "w", encoding="utf-8") as f:
        f.write("# Occlusion maps (test set, fold 10)\n\n"
                "Hiding a window = setting it to 0 (the average after standardisation) in all 12 leads. "
                "Drop = P(class | full ECG) - P(class | window hidden).\n\n"
                "## Examples (figures/occlusion/)\n\n"
                "| # | Kind | ECG id | True labels | Target | P CNN | P LSTM | Top 3 windows CNN | Top 3 windows LSTM | Figure |\n"
                "|---|---|---|---|---|---|---|---|---|---|\n")
        for n, r in enumerate(rows, 1):
            f.write(f"| {n} | {r['kind']} | {r['ecg_id']} | {r['true']} | {r['target']} | {r['p_cnn']:.2f} | "
                    f"{r['p_lstm']:.2f} | {r['top_cnn']} | {r['top_lstm']} | "
                    f"[png](../figures/occlusion/{r['file']}) |\n")
        f.write("\n## Beat-aligned check (figures/occlusion_beat_profile.png)\n\n"
                "The same 0.1 s part of every heartbeat is hidden at once, for mask positions from 0.3 s "
                "before to 0.5 s after the QRS spike. Values: mean drop in the class log-odds, by part of "
                "the heartbeat (higher = the model relies on it more; negative = hiding it makes the model "
                "MORE sure). Log-odds are used instead of probability because they do not flatten out "
                "when P is close to 1.\n\n"
                "| Class | Model | " + " | ".join(REGIONS) + " |\n|---|---|" + "---|" * len(REGIONS) + "\n")
        for (c, m), rm in region_means.items():
            f.write(f"| {c} | {m} | " + " | ".join(f"{v:+.3f}" for v in rm.values()) + " |\n")
        f.write("\nRegion boundaries are approximate (the exact ST segment depends on heart rate).\n")
    for (c, m), rm in region_means.items():
        print(f"{c:4s} {m:4s} " + " | ".join(f"{r.split(' (')[0]} {v:+.3f}" for r, v in rm.items()))
    print(f"Saved figures/occlusion/*.png, figures/occlusion_beat_profile.png, results/occlusion.md")


if __name__ == "__main__":
    main()
