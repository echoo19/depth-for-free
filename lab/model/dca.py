"""DCA-lite input routing."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .gate import no_autocast, rms_norm


class _WeightedSum(torch.autograd.Function):
    """out = sum_j w[..., j] * states[j], accumulated in float32 and rounded once.

    Summing up to 20 bf16 terms in bf16 adds a lot of rounding noise; a plain float32 version
    would make autograd keep a float32 copy of every state. This saves only the inputs and w,
    and redoes the casts in backward.
    """

    @staticmethod
    def forward(ctx, w, *states):
        with no_autocast(w):
            acc = states[-1].float() * w[..., -1:]
            for j in range(len(states) - 1):
                acc.addcmul_(states[j].float(), w[..., j : j + 1])
            out = acc.to(states[-1].dtype)
        ctx.save_for_backward(w, *states)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        w, *states = ctx.saved_tensors
        need = ctx.needs_input_grad
        with no_autocast(w):
            g = grad_out.float()
            gw = None
            if need[0]:
                gw = torch.stack([(g * s.float()).sum(-1) for s in states], dim=-1)
            gs = [(g * w[..., j : j + 1]).to(s.dtype) if need[j + 1] else None for j, s in enumerate(states)]
        return (gw, *gs)


class DCAMix(nn.Module):
    """Routing for one middle-layer call with m >= 1 earlier history slots.

        a_j = tanh(u_j . RMSNorm(s_m) + c_j)        j < m, one scalar per token
        mix = s_m + sum_j a_j * (s_j - s_m)
            = (1 - sum_j a_j) * s_m + sum_j a_j * s_j    (form used, in float32)

    u, c zero at init, so mix == s_m bit-for-bit. Parameters and a are float32, as in the gate.
    """

    def __init__(self, d_model: int, m: int):
        super().__init__()
        assert m >= 1
        self.m = m
        self.u = nn.Parameter(torch.zeros(m, d_model))
        self.c = nn.Parameter(torch.zeros(m))

    def weights(self, s_m: torch.Tensor) -> torch.Tensor:
        """s_m [B, T, d] -> a [B, T, m] float32."""
        with no_autocast(s_m):
            return torch.tanh(F.linear(rms_norm(s_m.float()), self.u, self.c))

    def forward(self, history: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """history = [s_0, ..., s_m]. Returns (mix, a)."""
        assert len(history) == self.m + 1
        a = self.weights(history[-1])
        with no_autocast(a):
            w = torch.cat((a, 1.0 - a.sum(-1, keepdim=True)), dim=-1)
        return _WeightedSum.apply(w, *history), a
