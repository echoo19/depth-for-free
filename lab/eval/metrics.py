"""Held-out perplexity, tokens/sec, peak inference VRAM, added params, layer passes.

GPU functions; the caller holds `lab.common.gpu_lock()`.
"""
from __future__ import annotations

import inspect
import math
import time

import torch

from lab.eval.speed_prompts import SPEED_PROMPTS

SPEED_NEW_TOKENS = 256
SPEED_WARMUP_PROMPTS = 2
PERPLEXITY_N_SEQ = 64
PERPLEXITY_SEQ_LEN = 1024


def _device(model):
    dev = getattr(model, "device", None)
    return torch.device(dev) if dev is not None else next(model.parameters()).device


@torch.no_grad()
def perplexity(model, sequences: torch.Tensor | None = None, n_seq: int = PERPLEXITY_N_SEQ,
               seq_len: int = PERPLEXITY_SEQ_LEN, batch_size: int = 1) -> float:
    """exp(mean next-token cross-entropy) over held-out windows [n, T]; T-1 predictions each."""
    if sequences is None:
        from lab.data.loader import heldout_sequences

        sequences = heldout_sequences(n_seq, seq_len)
    if sequences.dim() != 2 or sequences.shape[1] < 2:
        raise ValueError("sequences must be [n, T] with T >= 2")
    dev = _device(model)
    was_training = model.training
    model.eval()
    total, count = 0.0, 0
    try:
        for i in range(0, sequences.shape[0], batch_size):
            ids = sequences[i:i + batch_size].to(dev)
            out = model.forward(ids, labels=ids)
            n = ids.shape[0] * (ids.shape[1] - 1)
            total += float(out.loss.float()) * n
            count += n
    finally:
        model.train(was_training)
    return math.exp(total / count)


def _supports_ignore_eos(model) -> bool:
    try:
        return "ignore_eos" in inspect.signature(model.generate_batch).parameters
    except (TypeError, ValueError):
        return False


@torch.no_grad()
def speed(model, prompts: list[str] | None = None, new_tokens: int = SPEED_NEW_TOKENS,
          warmup: int = SPEED_WARMUP_PROMPTS, details: bool = False):
    """Tokens/sec at batch 1, greedy, exactly `new_tokens` per prompt (ignore_eos), after warmup.

    Timed call includes encoding and prefill. Without ignore_eos support the produced tokens
    are counted and `exact` is False.
    """
    prompts = list(SPEED_PROMPTS if prompts is None else prompts)
    dev = _device(model)
    cuda = dev.type == "cuda"
    forced = _supports_ignore_eos(model)

    def one(p):
        if forced:
            return model.generate_batch([p], new_tokens, [], ignore_eos=True)[0]
        return model.generate_batch([p], new_tokens, [])[0]

    for p in prompts[:warmup]:
        one(p)
    per_prompt, n_tokens = [], []
    for p in prompts:
        if cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        text = one(p)
        if cuda:
            torch.cuda.synchronize()
        per_prompt.append(time.perf_counter() - t0)
        n_tokens.append(new_tokens if forced else
                        len(model.tokenizer(text, add_special_tokens=False)["input_ids"]))
    tps = sum(n_tokens) / sum(per_prompt)
    if details:
        return {"tokens_per_sec": tps, "exact": forced, "n_prompts": len(prompts),
                "new_tokens": new_tokens, "seconds": per_prompt, "tokens": n_tokens}
    return tps


def reset_peak_vram() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()


def peak_vram_mb() -> float:
    """Peak allocated CUDA memory since `reset_peak_vram()`, in MiB, weights included."""
    if not torch.cuda.is_available():
        return 0.0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() / (1024 * 1024)


def compute_metrics(model, n_seq: int = PERPLEXITY_N_SEQ, sequences: torch.Tensor | None = None) -> dict:
    """metrics.json payload. Peak VRAM is from the speed run only; perplexity would dominate it."""
    reset_peak_vram()
    sp = speed(model, details=True)
    vram = peak_vram_mb()
    reset_peak_vram()
    ppl = perplexity(model, sequences=sequences, n_seq=n_seq)
    vram_ppl = peak_vram_mb()
    return {
        "perplexity": ppl,
        "tokens_per_sec": sp["tokens_per_sec"],
        "peak_vram_mb": vram,
        "added_params": int(model.added_param_count()),
        "layer_passes": int(model.layer_passes_per_token),
        "details": {
            "speed_exact_256": sp["exact"],
            "speed_seconds_per_prompt": sp["seconds"],
            "perplexity_n_seq": int(n_seq if sequences is None else sequences.shape[0]),
            "perplexity_seq_len": int(PERPLEXITY_SEQ_LEN if sequences is None else sequences.shape[1]),
            "peak_vram_mb_perplexity": vram_ppl,
            "peak_vram_definition": "torch.cuda.max_memory_allocated during the batch-1 speed run",
        },
    }
