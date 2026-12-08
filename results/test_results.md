# Test results (fold 10, evaluated once)

Checkpoints chosen by val macro AUROC; per-class thresholds chosen by best F1 on fold 9 and applied unchanged to fold 10 (2,158 ECGs).

## Summary

| Model | Params | Test macro AUROC | Test macro F1 | Macro precision | Macro recall | Val macro AUROC | Train time (s) |
|---|---|---|---|---|---|---|---|
| cnn | 190,757 | **0.9245** | 0.7423 | 0.7003 | 0.7956 | 0.9298 | 41 |
| lstm | 206,085 | **0.9247** | 0.7450 | 0.7269 | 0.7648 | 0.9293 | 231 |
| bilstm | 543,237 | **0.9260** | 0.7429 | 0.7046 | 0.7886 | 0.9309 | 371 |

## Test AUROC per class

| Model | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| cnn | 0.943 | 0.912 | 0.938 | 0.924 | 0.906 |
| lstm | 0.946 | 0.926 | 0.939 | 0.922 | 0.891 |
| bilstm | 0.945 | 0.928 | 0.934 | 0.921 | 0.901 |

## Test f1 per class

| Model | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| cnn | 0.849 | 0.714 | 0.766 | 0.773 | 0.610 |
| lstm | 0.862 | 0.742 | 0.776 | 0.749 | 0.596 |
| bilstm | 0.855 | 0.752 | 0.759 | 0.745 | 0.603 |

## Test precision per class

| Model | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| cnn | 0.765 | 0.704 | 0.723 | 0.781 | 0.528 |
| lstm | 0.817 | 0.727 | 0.761 | 0.726 | 0.604 |
| bilstm | 0.794 | 0.736 | 0.687 | 0.752 | 0.554 |

## Test recall per class

| Model | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| cnn | 0.953 | 0.724 | 0.816 | 0.764 | 0.721 |
| lstm | 0.913 | 0.756 | 0.793 | 0.774 | 0.588 |
| bilstm | 0.927 | 0.769 | 0.848 | 0.738 | 0.660 |

## Thresholds (from fold 9)

| Model | NORM | MI | STTC | CD | HYP |
|---|---|---|---|---|---|
| cnn | 0.377 | 0.188 | 0.316 | 0.414 | 0.318 |
| lstm | 0.442 | 0.222 | 0.486 | 0.306 | 0.358 |
| bilstm | 0.406 | 0.308 | 0.234 | 0.409 | 0.248 |

## Is the difference real? (paired bootstrap, 1000 resamples of the test set)

AUROC of the model minus AUROC of the CNN, on the same resampled ECGs. If the 95% interval contains 0, the test set cannot tell the two models apart.

| Comparison | AUROC | Difference | 95% interval | Resamples where it is higher |
|---|---|---|---|---|
| lstm - cnn | NORM | +0.0029 | -0.0015 .. +0.0077 | 89% |
| lstm - cnn | MI | +0.0147 | +0.0072 .. +0.0224 | 100% |
| lstm - cnn | STTC | +0.0003 | -0.0052 .. +0.0054 | 53% |
| lstm - cnn | CD | -0.0025 | -0.0112 .. +0.0055 | 26% |
| lstm - cnn | HYP | -0.0147 | -0.0250 .. -0.0040 | 0% |
| lstm - cnn | **macro** | +0.0001 | -0.0037 .. +0.0040 | 52% |
| bilstm - cnn | NORM | +0.0022 | -0.0020 .. +0.0066 | 84% |
| bilstm - cnn | MI | +0.0166 | +0.0103 .. +0.0231 | 100% |
| bilstm - cnn | STTC | -0.0038 | -0.0082 .. +0.0012 | 6% |
| bilstm - cnn | CD | -0.0032 | -0.0109 .. +0.0033 | 16% |
| bilstm - cnn | HYP | -0.0045 | -0.0138 .. +0.0052 | 18% |
| bilstm - cnn | **macro** | +0.0014 | -0.0020 .. +0.0046 | 80% |
