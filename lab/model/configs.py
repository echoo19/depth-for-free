"""The model variants of SPEC section 5, plus the naive-loop diagnostic (section 10)."""
from __future__ import annotations

from dataclasses import dataclass

LORA_RANK = 16
LORA_ALPHA = 32.0
# Every linear projection of a decoder layer: attention q, k, v, o and the three MLP projections.
LORA_TARGETS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)


@dataclass(frozen=True)
class ModelConfig:
    config_id: str
    loop: bool      # middle block runs twice
    gate: bool      # damp gate at the block exit (5.2); loop without gate means x2 = h2
    dca: bool       # DCA-lite routing at the input of every middle-block layer (5.3 / 5.4)
    lora: bool      # LoRA on the middle block (= "trained" configs)

    @property
    def passes(self) -> int:
        return 2 if self.loop else 1


CONFIGS = {
    "A": ModelConfig("A", loop=False, gate=False, dca=False, lora=False),
    "B": ModelConfig("B", loop=False, gate=False, dca=False, lora=True),
    "C": ModelConfig("C", loop=True, gate=True, dca=False, lora=True),
    "D": ModelConfig("D", loop=False, gate=False, dca=True, lora=True),
    "E": ModelConfig("E", loop=True, gate=True, dca=True, lora=True),
    "A_naive_loop": ModelConfig("A_naive_loop", loop=True, gate=False, dca=False, lora=False),
}


def get_config(config_id: str) -> ModelConfig:
    if config_id not in CONFIGS:
        raise ValueError(f"unknown config_id {config_id!r}; expected one of {sorted(CONFIGS)}")
    return CONFIGS[config_id]
