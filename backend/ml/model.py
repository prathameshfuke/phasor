"""1D-ResNet + BiGRU modulation classifier."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn


def features(iq: Tensor) -> Tensor:
    """Complex frames (B, N) -> (B, 4, N): I, Q, |z|, phase step / pi. Frames are scaled to unit RMS."""
    iq = iq / iq.abs().square().mean(1, keepdim=True).sqrt().clamp_min(1e-9)
    step = torch.angle(iq[:, 1:] * iq[:, :-1].conj()) / math.pi
    step = nn.functional.pad(step, (1, 0))
    return torch.stack([iq.real, iq.imag, iq.abs(), step], 1).float()


class ResBlock(nn.Module):
    def __init__(self, cin: int, cout: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv1d(cin, cout, 5, padding=2, bias=False), nn.BatchNorm1d(cout), nn.GELU(),
            nn.Conv1d(cout, cout, 5, padding=2, bias=False), nn.BatchNorm1d(cout))
        self.skip = nn.Conv1d(cin, cout, 1, bias=False) if cin != cout else nn.Identity()
        self.out = nn.Sequential(nn.GELU(), nn.MaxPool1d(2))

    def forward(self, x: Tensor) -> Tensor:
        return self.out(self.body(x) + self.skip(x))


class AMCNet(nn.Module):
    def __init__(self, classes: int = 10, width: int = 32, hidden: int = 64) -> None:
        super().__init__()
        # Stride 2 halves the length of every later layer, which halves CPU training time.
        self.stem = nn.Sequential(nn.Conv1d(4, width, 9, stride=2, padding=4, bias=False), nn.BatchNorm1d(width), nn.GELU())
        self.blocks = nn.Sequential(ResBlock(width, 2 * width), ResBlock(2 * width, 3 * width), ResBlock(3 * width, 4 * width))
        self.gru = nn.GRU(4 * width, hidden, batch_first=True, bidirectional=True)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(4 * hidden, classes))

    def forward(self, x: Tensor) -> Tensor:
        h, _ = self.gru(self.blocks(self.stem(x)).transpose(1, 2))
        return self.head(torch.cat([h.mean(1), h.amax(1)], 1))
