"""Deterministic access to the corpus built by lab.data.prepare.

Sequence i of a run is window perm_seed[i] of non-overlapping seq_len windows, independent of
config and micro-batch, so same-seed runs see the same data and can resume at `start_seq`.
"""
from __future__ import annotations

import lab.common as common

import json
from functools import lru_cache
from pathlib import Path
from typing import Iterator

import numpy as np
import torch


def _dir(data_dir=None) -> Path:
    return Path(data_dir) if data_dir else common.DATA_DIR


@lru_cache(maxsize=8)
def _meta(data_dir: str) -> dict:
    p = Path(data_dir) / "meta.json"
    if not p.exists():
        raise FileNotFoundError(f"{p} not found: run `python -m lab.data.prepare` first")
    return json.loads(p.read_text(encoding="utf-8"))


def load_meta(data_dir=None) -> dict:
    return _meta(str(_dir(data_dir)))


def _memmap(name: str, data_dir=None) -> np.memmap:
    d = _dir(data_dir)
    dtype = np.dtype(load_meta(d).get("dtype", "uint32"))
    return np.memmap(d / name, dtype=dtype, mode="r")


def num_train_windows(seq_len: int = 1024, data_dir=None) -> int:
    return len(_memmap("train.bin", data_dir)) // seq_len


@lru_cache(maxsize=4)
def _perm(seed: int, epoch: int, n_windows: int) -> np.ndarray:
    # later epochs (run longer than the corpus) get a fresh permutation
    return np.random.default_rng([int(seed), int(epoch)]).permutation(n_windows)


def train_window_ids(seed: int, start_seq: int, count: int, seq_len: int = 1024,
                     data_dir=None) -> np.ndarray:
    """Window indices of sequences start_seq .. start_seq+count-1 of the run with this seed."""
    n = num_train_windows(seq_len, data_dir)
    if n <= 0:
        raise ValueError("training corpus is shorter than one sequence")
    out = np.empty(count, dtype=np.int64)
    for k in range(count):
        epoch, pos = divmod(start_seq + k, n)
        out[k] = _perm(seed, epoch, n)[pos]
    return out


def train_batches(seed: int, seq_len: int = 1024, micro_batch: int = 4, start_seq: int = 0,
                  data_dir=None) -> Iterator[torch.Tensor]:
    """Endless CPU LongTensor [micro_batch, seq_len] batches, from sequence start_seq on."""
    data = _memmap("train.bin", data_dir)
    seq = int(start_seq)
    while True:
        ids = train_window_ids(seed, seq, micro_batch, seq_len, data_dir)
        buf = np.stack([np.asarray(data[i * seq_len:(i + 1) * seq_len]) for i in ids])
        yield torch.from_numpy(buf.astype(np.int64))
        seq += micro_batch


def heldout_sequences(n: int, seq_len: int = 1024, data_dir=None) -> torch.Tensor:
    """First n held-out windows, LongTensor [n, seq_len]."""
    data = _memmap("heldout.bin", data_dir)
    avail = len(data) // seq_len
    if n > avail:
        raise ValueError(f"only {avail} held-out windows of length {seq_len} exist, asked for {n}")
    buf = np.asarray(data[: n * seq_len]).astype(np.int64).reshape(n, seq_len)
    return torch.from_numpy(buf)


def heldout_snippets(n: int = 50, max_tokens: int = 200, data_dir=None) -> list[str]:
    """n fixed held-out functions (one per file) under max_tokens tokens."""
    d = _dir(data_dir)
    cands = json.loads((d / "heldout_snippets.json").read_text(encoding="utf-8"))
    out = [c["text"] for c in cands if c["n_tokens"] < max_tokens][:n]
    if len(out) < n:
        raise ValueError(f"only {len(out)} held-out snippets under {max_tokens} tokens, asked for {n}")
    return out
