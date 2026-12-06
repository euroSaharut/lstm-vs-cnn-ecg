# Occlusion maps (test set, fold 10)

Hiding a window = setting it to 0 (the average after standardisation) in all 12 leads. Drop = P(class | full ECG) - P(class | window hidden).

## Examples (figures/occlusion/)

| # | Kind | ECG id | True labels | Target | P CNN | P LSTM | Top 3 windows CNN | Top 3 windows LSTM | Figure |
|---|---|---|---|---|---|---|---|---|---|
| 1 | correct MI | 14647 | MI | MI | 0.81 | 0.99 | 5.5-6.0s, 2.0-2.5s, 0.0-0.5s | 0.0-0.5s, 8.5-9.0s, 1.0-1.5s | [png](../figures/occlusion/01_correct_MI_ecg14647.png) |
| 2 | correct MI | 17430 | MI | MI | 0.81 | 0.95 | 5.0-5.5s, 0.0-0.5s, 7.0-7.5s | 4.0-4.5s, 3.5-4.0s, 3.0-3.5s | [png](../figures/occlusion/02_correct_MI_ecg17430.png) |
| 3 | correct STTC | 5278 | STTC | STTC | 0.80 | 0.88 | 0.5-1.0s, 4.5-5.0s, 6.0-6.5s | 3.0-3.5s, 1.5-2.0s, 6.5-7.0s | [png](../figures/occlusion/03_correct_STTC_ecg5278.png) |
| 4 | correct STTC | 2390 | STTC | STTC | 0.80 | 0.86 | 9.0-9.5s, 1.5-2.0s, 6.0-6.5s | 3.5-4.0s, 6.0-6.5s, 2.5-3.0s | [png](../figures/occlusion/04_correct_STTC_ecg2390.png) |
| 5 | correct CD | 4220 | CD | CD | 0.90 | 0.82 | 1.5-2.0s, 6.5-7.0s, 0.5-1.0s | 1.5-2.0s, 0.5-1.0s, 6.5-7.0s | [png](../figures/occlusion/05_correct_CD_ecg4220.png) |
| 6 | correct CD | 19920 | CD | CD | 0.77 | 0.91 | 4.5-5.0s, 4.0-4.5s, 2.5-3.0s | 4.0-4.5s, 4.5-5.0s, 2.5-3.0s | [png](../figures/occlusion/06_correct_CD_ecg19920.png) |
| 7 | wrong: MI missed | 7895 | MI | MI | 0.00 | 0.00 | 6.0-6.5s, 9.0-9.5s, 7.5-8.0s | 9.0-9.5s, 7.5-8.0s, 9.5-10.0s | [png](../figures/occlusion/07_wrong_MI_missed_ecg7895.png) |
| 8 | wrong: NORM called MI | 7053 | NORM | MI | 0.63 | 0.75 | 5.5-6.0s, 0.0-0.5s, 1.5-2.0s | 3.5-4.0s, 7.5-8.0s, 4.0-4.5s | [png](../figures/occlusion/08_wrong_NORM_called_MI_ecg7053.png) |

## Beat-aligned check (figures/occlusion_beat_profile.png)

The same 0.1 s part of every heartbeat is hidden at once, for mask positions from 0.3 s before to 0.5 s after the QRS spike. Values: mean drop in the class log-odds, by part of the heartbeat (higher = the model relies on it more; negative = hiding it makes the model MORE sure). Log-odds are used instead of probability because they do not flatten out when P is close to 1.

| Class | Model | before QRS (-0.30..-0.05 s) | QRS spike (-0.05..+0.05 s) | ST segment (+0.05..+0.25 s) | T wave (+0.25..+0.50 s) |
|---|---|---|---|---|---|
| MI | cnn | -0.095 | +0.174 | -0.319 | -0.127 |
| MI | lstm | -0.033 | +0.697 | -0.132 | -0.096 |
| STTC | cnn | -0.133 | +1.461 | +0.642 | -0.208 |
| STTC | lstm | -0.046 | +1.070 | +0.602 | -0.155 |

Region boundaries are approximate (the exact ST segment depends on heart rate).
