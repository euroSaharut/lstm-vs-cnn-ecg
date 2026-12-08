# Training summary (validation = fold 9; the test fold is not used here)

| Model | Params | Best epoch | Epochs run | Best val macro AUROC | NORM | MI | STTC | CD | HYP | Train time (s) | s/epoch |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cnn | 190,757 | 11 | 19 | **0.9298** | 0.944 | 0.921 | 0.936 | 0.933 | 0.916 | 41 | 2.2 |
| lstm | 206,085 | 22 | 30 | **0.9293** | 0.946 | 0.931 | 0.935 | 0.924 | 0.909 | 231 | 7.7 |
| bilstm | 543,237 | 10 | 18 | **0.9309** | 0.949 | 0.929 | 0.939 | 0.930 | 0.908 | 371 | 20.6 |
