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

## Notebooks
| Part | Notebook | Open |
|---|---|---|
| 1. Data | [01_data.ipynb](notebooks/01_data.ipynb) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/euroSaharut/lstm-vs-cnn-ecg/blob/main/notebooks/01_data.ipynb) |

Full task specification: [task_euro.md](task_euro.md)

## Environment
Google Colab (T4 GPU), Python, PyTorch. Data, cached `.npy` arrays and checkpoints live on Google Drive and are not committed.
