"""Damp gate and the parameter-free RMSNorm shared with DCA-lite."""
from __future__ import annotations

import torch
from torch import nn

RMS_EPS = 1e-6


def rms_norm(x: torch.Tensor, eps: float = RMS_EPS) -> torch.Tensor:
    """RMSNorm over the last dim, no weight. Expects float32."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


def no_autocast(x: torch.Tensor):
    return torch.autocast(device_type=x.device.type, enabled=False)


class DampGate(nn.Module):
    """g = alpha * sigmoid(w . RMSNorm(h1) + b), one scalar per token.

    All zeros at init, so g == 0 and the second pass is ignored. Kept in float32: bf16 would
    lose the small updates.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.w = nn.Parameter(torch.zeros(d_model))
        self.b = nn.Parameter(torch.zeros(()))
        self.alpha = nn.Parameter(torch.zeros(()))

    def forward(self, h1: torch.Tensor) -> torch.Tensor:
        """h1 [..., d] -> g [...] in float32."""
        with no_autocast(h1):
            n = rms_norm(h1.float())
            return self.alpha * torch.sigmoid(n @ self.w + self.b)

    @staticmethod
    def blend(h1: torch.Tensor, h2: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        """x2 = h1 + g * (h2 - h1) in float32, rounded once. g == 0 returns h1 bit-for-bit."""
        with no_autocast(h1):
            h1f = h1.float()
            return (h1f + g.float().unsqueeze(-1) * (h2.float() - h1f)).to(h1.dtype)
