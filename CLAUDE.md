# CLAUDE.md

LSTM vs. CNN baseline for 5-class multi-label ECG detection (NORM, MI, STTC, CD, HYP) on PTB-XL v1.0.3, 100 Hz.
Full spec: [task_euro.md](task_euro.md). Overview: [README.md](README.md).

## Environment (overrides the Colab / Google Drive notes in README and task_euro.md)
- Run everything **locally** on this Windows PC: NVIDIA RTX 4060 (8 GB), Python 3.11. No Colab, no Google Drive.
- Use the project venv: `.\.venv\Scripts\python.exe` (PyTorch with CUDA). Run `torch.cuda.is_available()` before training: it must be `True`.
- Write plain Python scripts in `src/` and settings in `configs/`, and run them yourself. `notebooks/01_data.ipynb` stays for reference.
- The only other notebook is the hand-in `notebooks/lstm_vs_cnn_full_pipeline.ipynb`: it just runs the `src/` scripts in order and shows the results (kernel "Python (lstm-vs-cnn .venv)"). Put new logic in `src/`, not in the notebook.
- Data, `.npy` caches and checkpoints go under `data/` and `checkpoints/`. All are git-ignored and must never be committed.

## Git
- Keep the user's files (README.md, task_euro.md, .gitignore, notebooks/01_data.ipynb): edit them, never delete them.
- Commit and push to `origin main` (github.com/euroSaharut/lstm-vs-cnn-ecg) after each part is finished.

## Experiment rules (never break)
- Seed 42 everywhere (python `random`, numpy, torch, CUDA, DataLoader workers/generator).
- Use only the official `strat_fold` split: train = folds 1-8, val = fold 9, test = fold 10. No random splits.
- Never tune anything on fold 10. Evaluate on it once, at the end.
- Normalization (per-lead mean/std) comes from the training set only, then is applied to val/test.
- Labels come only from scp codes with `diagnostic == 1`. Drop ECGs with no superclass. Labels are multi-hot.
- Expected counts: 21,388 ECGs; train 17,084 / val 2,146 / test 2,158. Different numbers mean a bug.

## Fixed settings (shared with the team so results compare)
- Preprocessing: Butterworth bandpass 0.5-40 Hz, order 3, `filtfilt`, fs=100.
- CNN baseline: 4x [Conv1d k=7 -> BatchNorm -> ReLU -> MaxPool(2)], channels 32->64->128->128, GAP, dropout 0.3, Linear->5. Input (B, 12, 1000).
- LSTM: input (B, 1000, 12), 2 layers, hidden 128, concat mean+max over time, dropout 0.3, Linear->5. Optional: bidirectional.
- Training: BCEWithLogitsLoss, AdamW lr 1e-3 wd 0.01, batch 64, up to 50 epochs, early stopping on val macro AUROC (patience 8). Grad clip 1.0 for the LSTM only. Log train loss, val loss, val macro AUROC and time every epoch.
- Sanity check: the CNN should reach about 0.92-0.93 val macro AUROC.
- Evaluation: per-class F1-optimal thresholds on fold 9, applied unchanged to fold 10.
- Fallbacks: LSTM too slow or unstable -> GRU. Out of memory -> batch 32.

## Working style
- The user is an undergraduate who must explain every step to their professor: explain what each part does and why, in simple terms.
- Build one part at a time (Data -> Preprocessing -> Models -> Training -> Evaluation -> Occlusion).
