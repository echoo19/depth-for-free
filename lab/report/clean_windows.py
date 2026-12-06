"""Held-out perplexity windows with no verbatim overlap with the training corpus.

The held-out split is by exact file hash, so near-duplicates sit on both sides. A window is
clean if none of its `shingle`-token spans (stride 1) occurs anywhere in train.bin. Spans are
compared by 64-bit polynomial hash; train.bin is streamed in chunks, so memory stays small.
A hash collision can only reject a clean window, never accept a dirty one.

Windows are picked round-robin over held-out files (split on EOS) to cover as many files as
possible; windows inside one file first, cross-boundary ones only to reach `n_max`.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

SCHEMA_VERSION = 1
HASH_BASE = np.uint64(0x9E3779B97F4A7C15)
HASH_NAME = "poly64 base 0x9E3779B97F4A7C15"
DEFAULT_SHINGLE = 32
DEFAULT_SEQ_LEN = 1024
DEFAULT_N_MAX = 300
CANDIDATE_STEP = 8           # candidate window starts inside a file: file start + k * 8 tokens


def shingle_hashes(tokens: np.ndarray, shingle: int = DEFAULT_SHINGLE) -> np.ndarray:
    """uint64 hash of every `shingle`-token span (stride 1).
    h = sum_j t[i+j] * B**(shingle-1-j) mod 2**64."""
    t = np.asarray(tokens).astype(np.uint64, copy=False)
    n = t.shape[0] - shingle + 1
    if n <= 0:
        return np.empty(0, dtype=np.uint64)
    h = np.zeros(n, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(shingle):
            h *= HASH_BASE
            h += t[j:j + n] + np.uint64(1)          # +1 so token id 0 still contributes
    return h


def mark_hits(heldout: np.ndarray, train: np.ndarray, shingle: int = DEFAULT_SHINGLE,
              chunk: int = 4_000_000, progress=None) -> np.ndarray:
    """Per held-out span start: True if that span occurs in `train` (read in chunks; memmap ok)."""
    hh = shingle_hashes(heldout, shingle)
    if hh.size == 0:
        return np.zeros(0, dtype=bool)
    uniq, inverse = np.unique(hh, return_inverse=True)
    found = np.zeros(uniq.shape[0], dtype=bool)
    n = int(train.shape[0])
    pos = 0
    while pos + shingle <= n:
        end = min(n, pos + chunk + shingle - 1)       # overlap so no span is lost at a boundary
        th = shingle_hashes(np.asarray(train[pos:end]), shingle)
        idx = np.searchsorted(uniq, th)
        idx[idx == uniq.shape[0]] = 0
        found[idx[uniq[idx] == th]] = True
        pos += chunk
        if progress is not None:
            progress(min(pos, n), n)
    return found[inverse]


def clean_starts(hits: np.ndarray, n_tokens: int, seq_len: int = DEFAULT_SEQ_LEN,
                 shingle: int = DEFAULT_SHINGLE) -> np.ndarray:
    """bool[n_tokens - seq_len + 1]: True where a window starting there contains no hit span."""
    n = n_tokens - seq_len + 1
    if n <= 0:
        return np.zeros(0, dtype=bool)
    spans = seq_len - shingle + 1
    c = np.concatenate(([0], np.cumsum(hits, dtype=np.int64)))
    return (c[spans:spans + n] - c[:n]) == 0


def file_bounds(heldout: np.ndarray, eos: int) -> list[tuple[int, int]]:
    """(start, end) token offsets of every file; `end` excludes the EOS that closes the file."""
    ends = np.flatnonzero(np.asarray(heldout) == eos)
    out, start = [], 0
    for e in ends.tolist():
        if e > start:
            out.append((start, e))
        start = e + 1
    if start < len(heldout):
        out.append((start, len(heldout)))
    return out


def choose_windows(clean: np.ndarray, files: list[tuple[int, int]], seq_len: int = DEFAULT_SEQ_LEN,
                   n_max: int = DEFAULT_N_MAX, step: int = CANDIDATE_STEP) -> list[dict]:
    """Greedy round-robin over files, one window per file per round, no overlaps."""
    taken = np.zeros(clean.shape[0] + seq_len, dtype=bool)
    chosen: list[dict] = []

    def free(o: int) -> bool:
        return not taken[o:o + seq_len].any()

    for inside in (True, False):
        cursor = [s for s, _ in files]
        active = list(range(len(files)))
        while active and len(chosen) < n_max:
            nxt = []
            for fi in active:
                if len(chosen) >= n_max:
                    break
                s, e = files[fi]
                last = (e - seq_len) if inside else min(e - 1, clean.shape[0] - 1)
                o = cursor[fi]
                got = False
                while o <= last and o < clean.shape[0]:
                    if clean[o] and free(o):
                        taken[o:o + seq_len] = True
                        chosen.append({"offset": int(o), "file": int(fi), "inside_file": bool(o + seq_len <= e)})
                        o += seq_len
                        got = True
                        break
                    o += step
                cursor[fi] = o
                if got:
                    nxt.append(fi)
            active = nxt
    return sorted(chosen, key=lambda w: w["offset"])


def max_nonoverlapping(clean: np.ndarray, seq_len: int = DEFAULT_SEQ_LEN) -> int:
    """How many non-overlapping clean windows fit at all (earliest-first, which is optimal)."""
    n, o, starts = 0, 0, np.flatnonzero(clean)
    i = 0
    while i < starts.shape[0]:
        o = int(starts[i])
        n += 1
        i = int(np.searchsorted(starts, o + seq_len))
    return n


def _sha1(arr: np.ndarray, limit: int | None = None) -> str:
    a = np.asarray(arr[:limit] if limit else arr)
    return hashlib.sha1(a.tobytes()).hexdigest()


def _peak_rss_mb() -> float | None:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        return round(getattr(mi, "peak_wset", mi.rss) / 2**20, 1)
    except Exception:  # noqa: BLE001
        return None


def select(heldout: np.ndarray, train: np.ndarray, eos: int, seq_len: int = DEFAULT_SEQ_LEN,
           shingle: int = DEFAULT_SHINGLE, n_max: int = DEFAULT_N_MAX, chunk: int = 4_000_000,
           progress=None) -> dict:
    """The dict saved as heldout_clean.json."""
    t0 = time.time()
    held = np.asarray(heldout)
    hits = mark_hits(held, train, shingle, chunk, progress)
    clean = clean_starts(hits, held.shape[0], seq_len, shingle)
    files = file_bounds(held, eos)
    windows = choose_windows(clean, files, seq_len, n_max)
    grid = np.arange(0, held.shape[0] - seq_len + 1, seq_len)
    inside_ok = any_ok = 0
    for s, e in files:
        a = clean[s:max(s, min(e, clean.shape[0]))]
        if a.size and a.any():
            any_ok += 1
        b = clean[s:max(s, e - seq_len + 1)]
        if b.size and b.any():
            inside_ok += 1
    stats = {
        "heldout_spans": int(hits.shape[0]),
        "heldout_spans_hit": int(hits.sum()),
        "hit_share": float(hits.mean()) if hits.size else 0.0,
        "grid_windows": int(grid.shape[0]),
        "grid_windows_clean": int(clean[grid].sum()) if grid.size else 0,
        "original_64_windows_clean": int(clean[grid[:64]].sum()) if grid.size else 0,
        "heldout_files": len(files),
        "files_with_clean_window_inside": inside_ok,
        "files_with_any_clean_window": any_ok,
        "max_nonoverlapping_clean_windows": max_nonoverlapping(clean, seq_len),
        "seconds": round(time.time() - t0, 1),
        "peak_rss_mb": _peak_rss_mb(),
    }
    return {
        "schema_version": SCHEMA_VERSION, "seq_len": int(seq_len), "shingle": int(shingle),
        "train_stride": 1, "window_stride": 1, "hash": HASH_NAME, "eos_token_id": int(eos),
        "train_tokens": int(train.shape[0]), "heldout_tokens": int(held.shape[0]),
        "train_sha1_head": _sha1(train, 1_000_000), "heldout_sha1": _sha1(held),
        "stats": stats, "n_windows": len(windows),
        "n_files": len({w["file"] for w in windows}), "windows": windows,
    }


def write_json(obj: dict, path: str | os.PathLike) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1), encoding="utf-8")
    os.replace(tmp, path)
    return path


def load_windows(path: str | os.PathLike, heldout: np.ndarray) -> tuple[np.ndarray, dict]:
    """(int64 array [n, seq_len], the selection dict). Refuses a selection made for other data."""
    sel = json.loads(Path(path).read_text(encoding="utf-8"))
    held = np.asarray(heldout)
    if sel.get("heldout_sha1") != _sha1(held):
        raise ValueError(f"{path} was made for a different heldout.bin")
    L = int(sel["seq_len"])
    out = np.stack([held[w["offset"]:w["offset"] + L] for w in sel["windows"]]).astype(np.int64)
    return out, sel


def windows_id(sel: dict) -> str:
    """Short identity of a selection, stored with every per-window loss list."""
    key = json.dumps([sel["heldout_sha1"], sel["seq_len"], [w["offset"] for w in sel["windows"]]])
    return hashlib.sha1(key.encode()).hexdigest()[:16]
