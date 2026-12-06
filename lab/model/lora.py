"""In-repo LoRA (no peft). Wraps the base linear module; never merges into it."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class LoRALinear(nn.Module):
    """y = base(x) + (alpha / r) * B(A(x)).

    `base` is only called, so it can be swapped for a quantized linear. A and B stay float32
    and are cast at use, since bf16 would round away small updates.
    """

    def __init__(self, base: nn.Module, in_features: int, out_features: int, rank: int, alpha: float,
                 generator: torch.Generator):
        super().__init__()
        self.base = base
        self.rank = rank
        self.scale = alpha / rank
        bound = 1.0 / math.sqrt(in_features)  # same as kaiming_uniform_(a=sqrt(5)), the usual LoRA-A init
        a = (torch.rand(rank, in_features, generator=generator) * 2.0 - 1.0) * bound
        self.lora_A = nn.Parameter(a)
        self.lora_B = nn.Parameter(torch.zeros(out_features, rank))
        self._cast_cache = None

    def _cast(self, dtype: torch.dtype):
        """LoRA matrices in the activation dtype. Cached when no graph is being built (inference)."""
        if self.lora_A.dtype == dtype:
            return self.lora_A, self.lora_B
        if torch.is_grad_enabled():
            return self.lora_A.to(dtype), self.lora_B.to(dtype)
        key = (dtype, self.lora_A._version, self.lora_B._version, self.lora_A.device)
        cc = self._cast_cache
        if cc is None or cc[0] != key:
            cc = (key, self.lora_A.detach().to(dtype), self.lora_B.detach().to(dtype))
            self._cast_cache = cc
        return cc[1], cc[2]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        a, b = self._cast(x.dtype)
        return out + F.linear(F.linear(x, a), b) * self.scale

    def extra_repr(self) -> str:
        return f"rank={self.rank}, scale={self.scale}"
