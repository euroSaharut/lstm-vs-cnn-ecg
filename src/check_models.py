"""Part 3 check: build every model, count its parameters and run one real batch on the GPU.

For each model: output shape (64, 5), finite outputs, starting loss close to ln(2) = 0.693
(an untrained model is unsure about every class), time per training step and peak GPU memory,
and a rough estimate of one epoch's time. Writes results/models.md.

Run:  .\\.venv\\Scripts\\python.exe src\\check_models.py
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from models import build_model, count_params  # noqa: E402
from utils import load_config, set_seed  # noqa: E402

MODELS = ["cnn", "lstm", "bilstm", "gru"]
N_TIMED = 10


def main() -> None:
    cfg = load_config()
    set_seed(cfg["seed"])
    assert torch.cuda.is_available(), "CUDA not available: check the .venv PyTorch install"
    dev = torch.device("cuda")
    cache, bs = cfg["paths"]["cache_dir"], cfg["training"]["batch_size"]
    n_train = len(np.load(cache / "y_train.npy", mmap_mode="r"))
    n_val = len(np.load(cache / "y_val.npy", mmap_mode="r"))
    steps_train, steps_val = math.ceil(n_train / bs), math.ceil(n_val / bs)

    # one real batch: the first 64 validation ECGs (processed in Part 2)
    x = torch.from_numpy(np.array(np.load(cache / "Xp_val.npy", mmap_mode="r")[:bs])).to(dev)
    y = torch.from_numpy(np.load(cache / "y_val.npy")[:bs]).to(dev)
    print(f"GPU: {torch.cuda.get_device_name(0)} | batch {tuple(x.shape)} | "
          f"{steps_train} train + {steps_val} val steps per epoch\n")

    rows = []
    for name in MODELS:
        set_seed(cfg["seed"])
        model = build_model(name, cfg).to(dev)
        n_params = count_params(model)
        loss_fn = nn.BCEWithLogitsLoss()
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["lr"],
                                weight_decay=cfg["training"]["weight_decay"])

        model.eval()
        with torch.no_grad():
            out = model(x)
        assert out.shape == (bs, len(cfg["data"]["classes"])), f"{name}: bad output {out.shape}"
        assert torch.isfinite(out).all(), f"{name}: non-finite output"
        loss0 = loss_fn(out, y).item()

        # timed training steps (forward + backward + update), after one warm-up step
        model.train()
        torch.cuda.reset_peak_memory_stats()
        times = []
        for i in range(N_TIMED + 1):
            torch.cuda.synchronize(); t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(x), y)
            loss.backward()
            if name != "cnn":
                nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["lstm_grad_clip"])
            opt.step()
            torch.cuda.synchronize()
            if i > 0:
                times.append(time.perf_counter() - t0)
        step = float(np.median(times))

        model.eval()
        with torch.no_grad():
            torch.cuda.synchronize(); t0 = time.perf_counter()
            for _ in range(N_TIMED):
                model(x)
            torch.cuda.synchronize()
        eval_step = (time.perf_counter() - t0) / N_TIMED
        epoch_s = step * steps_train + eval_step * steps_val
        mem = torch.cuda.max_memory_allocated() / 2**20
        rows.append((name, n_params, loss0, step * 1000, epoch_s, mem))
        print(f"{name:7s} params {n_params:>9,} | start loss {loss0:.3f} | "
              f"train step {step * 1000:6.1f} ms | ~{epoch_s:5.1f} s/epoch | peak GPU {mem:6.0f} MB")
        assert 0.5 < loss0 < 0.9, f"{name}: starting loss {loss0:.3f} is far from ln 2 = 0.693"
        del model, opt
        torch.cuda.empty_cache()

    print("\nAll models passed: correct output shape, finite outputs, sensible starting loss.")
    out_path = cfg["paths"]["results_dir"] / "models.md"
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("# Models\n\nInput (batch, 1000, 12) -> 5 logits. Measured on an RTX 4060, batch 64, "
                "one real batch of processed validation ECGs. Epoch time is a rough estimate "
                f"({steps_train} training steps + {steps_val} validation steps, data loading excluded).\n\n"
                "| Model | Parameters | Starting loss | Train step (ms) | Est. epoch (s) | Peak GPU (MB) |\n"
                "|---|---|---|---|---|---|\n")
        for name, n, l0, st, ep, mem in rows:
            f.write(f"| {name} | {n:,} | {l0:.3f} | {st:.1f} | {ep:.1f} | {mem:.0f} |\n")
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
