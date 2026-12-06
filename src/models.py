"""Part 3: the models. Every model takes a batch shaped (batch, 1000, 12) = (batch, time, leads)
and returns 5 logits (one raw score per class; sigmoid turns each into a probability).

  - CNNBaseline : the team's shared baseline. It slides small filters along the ECG and looks
                  for SHAPES (spikes, waves), wherever they occur in time.
  - RNNModel    : LSTM (default), bidirectional LSTM or GRU. It reads the ECG ONE TIME STEP AT
                  A TIME, in order, carrying a memory (hidden state) from step to step.
"""
import torch
import torch.nn as nn


class CNNBaseline(nn.Module):
    """4 x [Conv1d(kernel 7) -> BatchNorm -> ReLU -> MaxPool(2)], channels 32-64-128-128,
    global average pooling, dropout 0.3, Linear -> 5. Identical for the whole team."""

    def __init__(self, n_leads: int = 12, n_classes: int = 5,
                 channels=(32, 64, 128, 128), kernel_size: int = 7, dropout: float = 0.3):
        super().__init__()
        blocks, c_in = [], n_leads
        for c_out in channels:
            blocks += [nn.Conv1d(c_in, c_out, kernel_size, padding=kernel_size // 2),
                       nn.BatchNorm1d(c_out), nn.ReLU(), nn.MaxPool1d(2)]
            c_in = c_out
        self.features = nn.Sequential(*blocks)         # (B, 12, 1000) -> (B, 128, 62)
        self.pool = nn.AdaptiveAvgPool1d(1)            # average over time -> (B, 128, 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(c_in, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)                          # Conv1d wants (batch, channels=leads, time)
        x = self.pool(self.features(x)).squeeze(-1)
        return self.fc(self.dropout(x))


class RNNModel(nn.Module):
    """LSTM / BiLSTM / GRU: 2 layers, hidden 128, reads 12 values (one per lead) per time step.
    The hidden states of all 1,000 steps are summarised by their mean AND max over time
    (concatenated), then dropout 0.3 and Linear -> 5.

    Mean pooling = what is typical across the whole recording; max pooling = the strongest
    moment (e.g. one abnormal beat). Using only the last hidden state would make the model
    rely on remembering 1,000 steps back, which LSTMs find hard."""

    def __init__(self, n_leads: int = 12, n_classes: int = 5, hidden: int = 128, layers: int = 2,
                 dropout: float = 0.3, bidirectional: bool = False, cell: str = "lstm"):
        super().__init__()
        rnn_cls = {"lstm": nn.LSTM, "gru": nn.GRU}[cell]
        self.rnn = rnn_cls(n_leads, hidden, num_layers=layers, batch_first=True,
                           bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * out_dim, n_classes)    # mean + max

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.rnn(x)                             # (B, 1000, hidden[*2])
        feats = torch.cat([h.mean(dim=1), h.amax(dim=1)], dim=1)
        return self.fc(self.dropout(feats))


def build_model(name: str, cfg: dict) -> nn.Module:
    """name: one of cnn, lstm, bilstm, gru (settings from configs/config.yaml -> models)."""
    m, n_classes = cfg["models"], len(cfg["data"]["classes"])
    if name == "cnn":
        c = m["cnn"]
        return CNNBaseline(12, n_classes, tuple(c["channels"]), c["kernel_size"], c["dropout"])
    if name in ("lstm", "bilstm", "gru"):
        r = m["rnn"]
        return RNNModel(12, n_classes, r["hidden"], r["layers"], r["dropout"],
                        bidirectional=(name == "bilstm"), cell="gru" if name == "gru" else "lstm")
    raise ValueError(f"unknown model {name!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
