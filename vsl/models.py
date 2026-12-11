import torch
from torch import nn


class GRUClassifier(nn.Module):
    """Chuỗi (B, T, D) -> logits (B, n_classes). GRU 2 chiều, lấy trung bình theo thời gian."""

    def __init__(self, d_in=142, n_classes=100, hidden=128, layers=2, dropout=0.3):
        super().__init__()
        self.gru = nn.GRU(d_in, hidden, num_layers=layers, batch_first=True,
                          bidirectional=True, dropout=dropout)
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(2 * hidden, n_classes))

    def forward(self, x):
        out, _ = self.gru(x)              # (B, T, 2*hidden): mỗi frame một vector "đã đọc cả chuỗi"
        return self.head(out.mean(dim=1)) # trung bình 30 frame -> 1 vector -> 100 điểm số