# Models

Input (batch, 1000, 12) -> 5 logits. Measured on an RTX 4060, batch 64, one real batch of processed validation ECGs. Epoch time is a rough estimate (267 training steps + 34 validation steps, data loading excluded).

| Model | Parameters | Starting loss | Train step (ms) | Est. epoch (s) | Peak GPU (MB) |
|---|---|---|---|---|---|
| cnn | 190,757 | 0.706 | 6.8 | 1.9 | 123 |
| lstm | 206,085 | 0.688 | 27.7 | 7.8 | 1096 |
| bilstm | 543,237 | 0.689 | 58.9 | 16.5 | 1823 |
| gru | 154,885 | 0.688 | 20.2 | 5.6 | 1098 |
