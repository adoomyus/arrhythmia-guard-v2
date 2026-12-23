import torch
import torch.nn as nn


class ResBlock1D(nn.Module):
    def __init__(self, c: int, groups: int = 8):
        super().__init__()
        self.conv1 = nn.Conv1d(c, c, kernel_size=7, padding=3, bias=False)
        self.gn1 = nn.GroupNorm(groups, c)
        self.act = nn.SiLU()
        self.conv2 = nn.Conv1d(c, c, kernel_size=7, padding=3, bias=False)
        self.gn2 = nn.GroupNorm(groups, c)

    def forward(self, x):
        h = self.act(self.gn1(self.conv1(x)))
        h = self.gn2(self.conv2(h))
        return self.act(x + h)


class ShockGuardNet(nn.Module):
    def __init__(self, feat_dim: int = 5):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(1, 32, kernel_size=11, stride=2, padding=5, bias=False),
            nn.GroupNorm(8, 32),
            nn.SiLU(),
            ResBlock1D(32, groups=8),
            nn.MaxPool1d(4),
            nn.Conv1d(32, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            ResBlock1D(64, groups=8),
            nn.AvgPool1d(kernel_size=3, stride=2, ceil_mode=True),
        )
        self.lstm = nn.LSTM(64, 32, batch_first=True, bidirectional=True)
        self.feat_mlp = nn.Sequential(
            nn.Linear(feat_dim, 32),
            nn.SiLU(),
            nn.Dropout(0.2),
        )
        self.head = nn.Sequential(
            nn.Linear(64 + 32, 64),
            nn.SiLU(),
            nn.Dropout(0.3),
            nn.Linear(64, 1),
        )

    def forward(self, ecg_window, feat_metrics):
        h = self.stem(ecg_window).transpose(1, 2)
        seq_out, _ = self.lstm(h)
        pooled = seq_out.mean(dim=1)
        f = self.feat_mlp(feat_metrics)
        logits = self.head(torch.cat([pooled, f], dim=-1)).squeeze(-1)
        return logits
