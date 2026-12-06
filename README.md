# LSTM vs. CNN baseline for ECG disease detection

Detect 5 heart conditions (NORM, MI, STTC, CD, HYP) from 12-lead ECGs in the PTB-XL dataset, and compare a model that reads the ECG in time order (LSTM) against a standard 1D CNN baseline.

**Research question:** does reading the ECG in time order (LSTM) work better than scanning it for shapes (CNN)?

Part of a team comparison: Transformer vs. CNN, ResNet vs. CNN and LSTM vs. CNN all use the same data, split, CNN baseline and metrics.

## Plan
1. **Data**: PTB-XL v1.0.3, 100 Hz records (1,000 steps x 12 leads); official `strat_fold` split (train 1-8, val 9, test 10). Expected: 21,388 ECGs, 17,084 / 2,146 / 2,158.
2. **Preprocessing**: Butterworth bandpass 0.5-40 Hz; per-lead standardization from training data only.
3. **Models**: CNN baseline (4 Conv1d blocks) and a 2-layer LSTM (hidden 128); optional bidirectional LSTM.
4. **Training**: BCEWithLogitsLoss, AdamW (lr 1e-3, wd 0.01), batch 64, early stopping on val macro AUROC. Seed 42.
5. **Evaluation**: per-class F1 thresholds tuned on fold 9; single test run on fold 10.
6. **Explainability**: occlusion maps over twenty 0.5 s windows.

## Scripts (run locally)
| Part | Script | What it does |
|---|---|---|
| 1. Data | [src/download_data.py](src/download_data.py) | Download `records100/` + the two CSVs (~600 MB) to `data/raw/` |
| 1. Data | [src/prepare_data.py](src/prepare_data.py) | Labels, official folds, `.npy` cache in `data/cache/`, count checks, figures |
| 2. Preprocessing | [src/preprocess.py](src/preprocess.py) | Bandpass 0.5-40 Hz, per-lead standardisation from train only -> `data/cache/Xp_*.npy` |
| 3. Models | [src/models.py](src/models.py) | CNN baseline, LSTM, BiLSTM, GRU (all take input `(batch, 1000, 12)`) |
| 3. Models | [src/check_models.py](src/check_models.py) | Parameter counts, one real GPU batch per model, speed -> `results/models.md` |

All settings are in [configs/config.yaml](configs/config.yaml). Results tables go to `results/`, figures to `figures/`.

The original Colab notebook for Part 1 is kept for reference: [notebooks/01_data.ipynb](notebooks/01_data.ipynb).

Full task specification: [task_euro.md](task_euro.md)

## Environment
Runs locally on Windows with an NVIDIA RTX 4060 (8 GB), Python 3.11 and PyTorch 2.14.1 + CUDA 12.6. Data, cached `.npy` arrays and checkpoints stay in `data/` and `checkpoints/` and are not committed.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe src\download_data.py
.\.venv\Scripts\python.exe src\prepare_data.py
.\.venv\Scripts\python.exe src\preprocess.py
.\.venv\Scripts\python.exe src\check_models.py
```

## AI assistance notice
The code in `src/` and `configs/`, the README updates and `CLAUDE.md` were written with the help of **Claude Code** (Anthropic's AI coding assistant, model Claude Opus 5.5), working from the task specification in [task_euro.md](task_euro.md). Claude also ran the scripts locally and committed the results. Commits made with Claude end with a `Co-Authored-By: Claude` line, so `git log` shows which changes it helped with. The project design, the task specification and responsibility for the results and their interpretation remain with the student.
