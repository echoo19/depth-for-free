"""Per-token gate / DCA trace export and token-type classification.

    python -m lab.report.traces --config C --seed 0      # -> results/traces/C_seed0{,.compact}.json
    python -m lab.report.traces --compact-from results/traces/E_seed0.json   # CPU only

Runs the model on 50 held-out snippets with `return_traces=True` and writes per-token gate
values `g` (C, E) and DCA weights `a_j` per middle-layer call (D, E), plus token strings and
types. Needs the GPU (takes `gpu_lock()`).

Full file (schema_version 1): header fields, "dca_calls" [{"pass", "layer", "m"}] in
execution order, "gate_by_type" summary, "dca_mean_abs" [call][j], and per snippet
"tokens" ("".join == text), "types", "gate" [token] and "dca" [call][token][j]. Floats are
rounded to `decimals`; gate / dca fields are null when the config has none.
`a_j` is the tanh weight on history slot j: slot 0 is the stream entering the block,
slot j >= 1 the stream after the j-th middle-layer call so far.

Compact file (compact_version 1): integers in units of 1/scale, types as indices, and DCA
reduced to "dca_abs" [token][call] (mean |a_j|) plus "dca_top" [token] -> up to top_k
[call, j, a_j], strongest first.

Token types come from the source, not the token string: each character gets a category
from `tokenize` (regex fallback if that fails), and a model token takes the category
covering most of its non-whitespace characters (ties: the earliest).
"""
from __future__ import annotations

import argparse
import io
import json
import keyword
import os
import re
import token as _token
import tokenize as _tokenize
from pathlib import Path
from typing import Sequence

TOKEN_TYPES = ["keyword", "identifier", "punctuation", "number", "whitespace", "other"]
SCHEMA_VERSION = 1
DECIMALS = 4

_KW, _ID, _PUNCT, _NUM, _WS, _OTHER = range(6)

# --------------------------------------------------------------------------- lexing

_FALLBACK_RE = re.compile(
    r"""
    (?P<comment>\#[^\n]*)
  | (?P<string>(?:[rRbBuUfF]{0,2})(?:'''(?:\\.|[^\\])*?(?:'''|\Z)|\"\"\"(?:\\.|[^\\])*?(?:\"\"\"|\Z)
        |'(?:\\.|[^\\'\n])*'?|"(?:\\.|[^\\"\n])*"?))
  | (?P<number>(?:0[xXoObB][0-9a-fA-F_]+|(?:\d[\d_]*\.?[\d_]*|\.\d[\d_]*)(?:[eE][+-]?\d+)?[jJ]?))
  | (?P<name>[^\W\d]\w*)
  | (?P<ws>\s+)
  | (?P<op>[^\w\s])
    """,
    re.VERBOSE | re.DOTALL,
)


def _regex_char_types(text: str) -> list[int]:
    cats = [_OTHER] * len(text)
    for m in _FALLBACK_RE.finditer(text):
        kind = m.lastgroup
        if kind == "name":
            c = _KW if keyword.iskeyword(m.group()) else _ID
        elif kind == "number":
            c = _NUM
        elif kind == "op":
            c = _PUNCT
        elif kind == "ws":
            c = _WS
        else:
            c = _OTHER
        for i in range(m.start(), m.end()):
            cats[i] = c
    return cats


def _tokenize_char_types(text: str) -> list[int]:
    """Category per character using Python's tokenize. Raises on lexing errors."""
    lines = text.splitlines(keepends=True)
    starts = [0]
    for ln in lines:
        starts.append(starts[-1] + len(ln))

    def off(pos: tuple[int, int]) -> int:
        row, col = pos
        if row - 1 >= len(starts):
            return len(text)
        return min(len(text), starts[row - 1] + col)

    cats = [_WS if ch.isspace() else _OTHER for ch in text]
    string_kinds = {_token.STRING}
    for name in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END",
                 "TSTRING_START", "TSTRING_MIDDLE", "TSTRING_END"):
        if hasattr(_token, name):
            string_kinds.add(getattr(_token, name))
    for tok in _tokenize.generate_tokens(io.StringIO(text).readline):
        if tok.type == _token.NAME:
            c = _KW if keyword.iskeyword(tok.string) else _ID
        elif tok.type == _token.NUMBER:
            c = _NUM
        elif tok.type == _token.OP:
            c = _PUNCT
        elif tok.type in string_kinds or tok.type == _token.COMMENT:
            c = _OTHER
        elif tok.type in (_token.NEWLINE, _token.NL, _token.INDENT, _token.DEDENT,
                          _token.ENDMARKER):
            continue
        elif tok.type == _token.ERRORTOKEN:
            raise _tokenize.TokenError("error token")
        else:
            c = _OTHER
        s, e = off(tok.start), off(tok.end)
        for i in range(s, e):
            # whitespace inside strings/comments counts as part of the string/comment
            if c == _OTHER or not text[i].isspace():
                cats[i] = c
    return cats


def char_types(text: str) -> tuple[list[int], str]:
    """Category index per character of `text`, and which lexer produced it."""
    try:
        return _tokenize_char_types(text), "tokenize"
    except (_tokenize.TokenError, IndentationError, SyntaxError, ValueError):
        return _regex_char_types(text), "regex"


def classify_token_string(tok: str) -> str:
    """Heuristic type for one token string, used only when no source offsets exist."""
    s = tok.strip()
    if s == "":
        return "whitespace"
    cats = _regex_char_types(s)
    return TOKEN_TYPES[_majority(cats, s)]


def _majority(cats: Sequence[int], chars: str) -> int:
    counts: dict[int, int] = {}
    first: dict[int, int] = {}
    for i, (c, ch) in enumerate(zip(cats, chars)):
        if c == _WS or (ch.isspace() and c != _OTHER):
            continue
        counts[c] = counts.get(c, 0) + 1
        first.setdefault(c, i)
    if not counts:
        return _WS
    return max(counts, key=lambda c: (counts[c], -first[c]))


def classify_tokens(text: str, offsets: Sequence[tuple[int, int]] | None = None,
                    tokens: Sequence[str] | None = None) -> list[str]:
    """Token type per model token. Without offsets, rebuilt from `tokens` if they tile
    `text`, else each token string is classified on its own."""
    if offsets is None:
        if tokens is None:
            raise ValueError("need offsets or tokens")
        offsets = offsets_from_tokens(text, tokens)
        if offsets is None:
            return [classify_token_string(t) for t in tokens]
    cats, _ = char_types(text)
    out = []
    for i, (s, e) in enumerate(offsets):
        s, e = max(0, int(s)), min(len(text), int(e))
        if e <= s:
            out.append(classify_token_string(tokens[i]) if tokens is not None else "other")
            continue
        out.append(TOKEN_TYPES[_majority(cats[s:e], text[s:e])])
    return out


def offsets_from_tokens(text: str, tokens: Sequence[str]) -> list[tuple[int, int]] | None:
    """Character spans if the token strings concatenate exactly to `text`, else None."""
    if "".join(tokens) != text:
        return None
    out, pos = [], 0
    for t in tokens:
        out.append((pos, pos + len(t)))
        pos += len(t)
    return out


# --------------------------------------------------------------------------- JSON building

def _round(x: float, decimals: int) -> float:
    r = round(float(x), decimals)
    return 0.0 if r == 0 else r       # no "-0.0"


def _to_list(x):
    return x.tolist() if hasattr(x, "tolist") else x


def build_snippet_record(snippet_id: int, text: str, tokens: Sequence[str],
                         offsets: Sequence[tuple[int, int]] | None, traces: dict,
                         decimals: int = DECIMALS) -> tuple[dict, list[dict] | None]:
    """(record, dca_calls) for one snippet's traces at batch size 1; dca_calls is None
    without DCA."""
    n = len(tokens)
    types = classify_tokens(text, offsets, tokens)
    gate = traces.get("gate")
    gate_out = None
    if gate is not None:
        g = _to_list(gate)
        if g and isinstance(g[0], (list, tuple)):
            g = g[0]                                   # [B=1, T] -> [T]
        if len(g) != n:
            raise ValueError(f"gate has {len(g)} values for {n} tokens")
        gate_out = [_round(v, decimals) for v in g]
    dca = traces.get("dca")
    dca_out, calls = None, None
    if dca is not None:
        dca_out, calls = [], []
        for entry in dca:
            w = entry["weights"]
            shape = tuple(getattr(w, "shape", ()))
            w = _to_list(w)
            if len(shape) == 3 or (w and isinstance(w[0], list) and w[0]
                                   and isinstance(w[0][0], list)):
                w = w[0]                               # [B=1, T, m] -> [T, m]
            if len(w) != n:
                raise ValueError(f"dca weights have {len(w)} rows for {n} tokens")
            m = len(w[0]) if n else (shape[-1] if shape else 0)
            dca_out.append([[_round(v, decimals) for v in row] for row in w])
            calls.append({"pass": int(entry["pass"]), "layer": int(entry["layer"]), "m": int(m)})
    rec = {"id": int(snippet_id), "text": text, "tokens": list(tokens), "types": types,
           "gate": gate_out, "dca": dca_out}
    return rec, calls


def summarize_gate_by_type(snippets: Sequence[dict], decimals: int = DECIMALS) -> dict | None:
    """{"type": {"n", "mean", "p25", "p50", "p75"}} over all tokens, None without a gate."""
    import numpy as np

    by: dict[str, list[float]] = {t: [] for t in TOKEN_TYPES}
    any_gate = False
    for s in snippets:
        if s.get("gate") is None:
            continue
        any_gate = True
        for t, g in zip(s["types"], s["gate"]):
            by.setdefault(t, []).append(g)
    if not any_gate:
        return None
    out = {}
    for t, vals in by.items():
        if not vals:
            out[t] = {"n": 0, "mean": None, "p25": None, "p50": None, "p75": None}
            continue
        a = np.asarray(vals, dtype=float)
        p25, p50, p75 = np.percentile(a, [25, 50, 75])
        out[t] = {"n": int(a.size), "mean": _round(a.mean(), decimals),
                  "p25": _round(p25, decimals), "p50": _round(p50, decimals),
                  "p75": _round(p75, decimals)}
    return out


def _dca_mean_abs(snippets: Sequence[dict], calls: list[dict] | None, decimals: int):
    if calls is None:
        return None
    sums = [[0.0] * c["m"] for c in calls]
    n = 0
    for s in snippets:
        if s.get("dca") is None:
            continue
        n += len(s["tokens"])
        for ci, per_tok in enumerate(s["dca"]):
            for row in per_tok:
                for j, v in enumerate(row):
                    sums[ci][j] += abs(v)
    return [[_round(v / max(1, n), decimals) for v in row] for row in sums]


def build_trace_json(config_id: str, seed: int, model_id: str | None, layer_passes: int | None,
                     items: Sequence[dict], decimals: int = DECIMALS) -> dict:
    """items: one dict per snippet with "text", "tokens", "offsets" (or None), "traces"."""
    snippets, calls = [], None
    for i, it in enumerate(items):
        rec, c = build_snippet_record(i, it["text"], it["tokens"], it.get("offsets"),
                                      it["traces"], decimals)
        if c is not None:
            if calls is None:
                calls = c
            elif c != calls:
                raise ValueError("DCA call structure differs between snippets")
        if layer_passes is None and it["traces"].get("layer_passes") is not None:
            layer_passes = int(it["traces"]["layer_passes"])
        snippets.append(rec)
    return {
        "schema_version": SCHEMA_VERSION,
        "config_id": config_id,
        "seed": int(seed),
        "model_id": model_id,
        "layer_passes": layer_passes,
        "has_gate": any(s["gate"] is not None for s in snippets),
        "has_dca": calls is not None,
        "decimals": decimals,
        "n_snippets": len(snippets),
        "n_tokens": sum(len(s["tokens"]) for s in snippets),
        "token_types": list(TOKEN_TYPES),
        "dca_calls": calls,
        "gate_by_type": summarize_gate_by_type(snippets, decimals),
        "dca_mean_abs": _dca_mean_abs(snippets, calls, decimals),
        "snippets": snippets,
    }


def write_json(obj: dict, out_path: str | os.PathLike) -> Path:
    """Compact JSON, written atomically."""
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(out_path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, separators=(",", ":"))
    os.replace(tmp, out_path)
    return out_path


# --------------------------------------------------------------------------- model side

def tokenize_snippet(tokenizer, text: str, max_tokens: int = 200):
    """(ids, tokens, offsets or None, text used). With offsets the tokens are source spans
    that tile the (possibly truncated) text; otherwise per-token decodes."""
    offsets = None
    try:
        enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        ids = list(enc["input_ids"])
        offsets = [tuple(o) for o in enc["offset_mapping"]]
    except Exception:  # noqa: BLE001 - slow tokenizer without offsets
        ids = list(tokenizer(text, add_special_tokens=False)["input_ids"])
    ids = ids[:max_tokens]
    if offsets is not None:
        offsets = offsets[:max_tokens]
        # make spans contiguous so the token strings tile the text exactly
        fixed, pos = [], 0
        for i, (s, e) in enumerate(offsets):
            e = max(e, pos)
            fixed.append((pos, e))
            pos = e
        offsets = fixed
        tokens = [text[s:e] for s, e in offsets]
        text = text[: offsets[-1][1]] if offsets else ""
    else:
        tokens = [tokenizer.decode([i]) for i in ids]
        text = "".join(tokens)
    return ids, tokens, offsets, text


# --------------------------------------------------------------------------- compact file

COMPACT_VERSION = 1
COMPACT_SCALE = 1000
COMPACT_TOP_K = 3


def compact_path(out_path: str | os.PathLike) -> Path:
    """results/traces/C_seed0.json -> results/traces/C_seed0.compact.json"""
    out_path = Path(out_path)
    return out_path.with_name(out_path.stem + ".compact.json")


def build_compact(full: dict, top_k: int = COMPACT_TOP_K, scale: int = COMPACT_SCALE) -> dict:
    """Full trace object -> compact companion, from the already-rounded values."""
    def q(v: float) -> int:
        return int(round(v * scale))

    type_idx = {t: i for i, t in enumerate(full["token_types"])}
    calls = full.get("dca_calls")
    snippets = []
    for sn in full["snippets"]:
        n = len(sn["tokens"])
        rec = {"id": sn["id"], "tokens": sn["tokens"], "types": [type_idx[t] for t in sn["types"]],
               "gate": [q(v) for v in sn["gate"]] if sn.get("gate") is not None else None,
               "dca_abs": None, "dca_top": None}
        if sn.get("dca") is not None:
            dabs, dtop = [], []
            for t in range(n):
                row, cand = [], []
                for ci, per_tok in enumerate(sn["dca"]):
                    w = per_tok[t]
                    row.append(q(sum(abs(v) for v in w) / len(w)) if w else 0)
                    cand += [(-abs(v), ci, j, v) for j, v in enumerate(w)]
                cand.sort()
                dabs.append(row)
                dtop.append([[ci, j, q(v)] for _neg, ci, j, v in cand[:top_k]])
            rec["dca_abs"], rec["dca_top"] = dabs, dtop
        snippets.append(rec)
    slot = full.get("dca_mean_abs")
    return {
        "format": "trace-compact", "compact_version": COMPACT_VERSION,
        "source_schema_version": full.get("schema_version"),
        "config_id": full["config_id"], "seed": full["seed"], "model_id": full.get("model_id"),
        "layer_passes": full.get("layer_passes"),
        "has_gate": full["has_gate"], "has_dca": full["has_dca"], "scale": scale, "top_k": top_k,
        "n_snippets": full["n_snippets"], "n_tokens": full["n_tokens"],
        "token_types": list(full["token_types"]),
        "gate_by_type": full.get("gate_by_type"),
        "dca_calls": calls,
        "dca_call_mean_abs": [q(sum(r) / len(r)) if r else 0 for r in slot] if slot is not None else None,
        "dca_slot_mean_abs": [[q(v) for v in r] for r in slot] if slot is not None else None,
        "snippets": snippets,
    }


# --------------------------------------------------------------------------- export

EXPECT_GATE = ("C", "E")
EXPECT_DCA = ("D", "E")


def collect(model, snippets: Sequence[str], config_id: str, seed: int, max_tokens: int = 200,
            decimals: int = DECIMALS) -> dict:
    """One traced forward per snippet (batch 1, no grad) -> full trace object."""
    import torch

    items = []
    was_training = bool(getattr(model, "training", False))
    model.eval()
    try:
        with torch.no_grad():
            for text in snippets:
                ids, tokens, offsets, text_used = tokenize_snippet(model.tokenizer, text, max_tokens)
                if not ids:
                    continue
                input_ids = torch.tensor([ids], dtype=torch.long, device=model.device)
                out = model.forward(input_ids, return_traces=True)
                traces = out.traces
                if traces is None:
                    raise RuntimeError("model.forward(return_traces=True) returned no traces")
                items.append({"text": text_used, "tokens": tokens, "offsets": offsets, "traces": traces})
    finally:
        if was_training:
            model.train()
    obj = build_trace_json(config_id, seed, getattr(model, "model_id", None),
                           getattr(model, "layer_passes_per_token", None), items, decimals)
    # a trace that lacks what its config must have is a broken export, not a result
    if config_id in EXPECT_GATE and not obj["has_gate"]:
        raise RuntimeError(f"config {config_id} must produce gate values but the traces have none")
    if config_id in EXPECT_DCA and not obj["has_dca"]:
        raise RuntimeError(f"config {config_id} must produce DCA weights but the traces have none")
    return obj


def _default_loader(config_id: str, seed: int, run_dir: Path):
    """Same loading path as evaluation (strict; SystemExit if trainable.pt is missing)."""
    from lab.eval.run_eval import load_model

    return load_model(config_id, seed, run_dir, None, False)


def export(config_id: str, seed: int, run_dir: str | os.PathLike | None = None,
           out_path: str | os.PathLike | None = None, n_snippets: int = 50,
           max_tokens: int = 200, decimals: int = DECIMALS, model=None, snippets: Sequence[str] | None = None,
           compact: bool = True, loader=None) -> Path:
    """Write the trace JSON (and its compact companion); returns the full file's path.

    With `model` given nothing is loaded and no GPU lock is taken (the caller holds it).
    Otherwise the model is loaded inside `gpu_lock()` and freed afterwards.
    """
    import lab.common as common  # first: pins HF caches

    if out_path is None:
        out_path = common.TRACES_DIR / f"{config_id}_seed{seed}.json"
    if snippets is None:
        from lab.data.loader import heldout_snippets

        snippets = heldout_snippets(n=n_snippets, max_tokens=max_tokens)

    if model is not None:
        obj = collect(model, snippets, config_id, seed, max_tokens, decimals)
    else:
        rd = Path(run_dir) if run_dir is not None else common.run_dir(config_id, seed)
        with common.gpu_lock():
            m = (loader or _default_loader)(config_id, seed, rd)
            try:
                obj = collect(m, snippets, config_id, seed, max_tokens, decimals)
            finally:
                del m
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except ImportError:
                    pass
    path = write_json(obj, out_path)
    if compact:
        write_json(build_compact(obj), compact_path(path))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export per-token gate / DCA traces as JSON (full + compact).")
    ap.add_argument("--config", default=None, help="C, D or E (A / B give traces without gate or DCA)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-dir", default=None, help="default: results/runs/<config>_seed<seed>")
    ap.add_argument("--out", default=None, help="default: results/traces/<config>_seed<seed>.json")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--max-tokens", type=int, default=200)
    ap.add_argument("--no-compact", action="store_true", help="do not write the .compact.json companion")
    ap.add_argument("--compact-from", default=None,
                    help="CPU only: rebuild the compact companion of an existing full trace file and exit")
    args = ap.parse_args(argv)
    if args.compact_from:
        src = Path(args.compact_from)
        full = json.loads(src.read_text(encoding="utf-8"))
        p = write_json(build_compact(full), compact_path(src))
        print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB)")
        return 0
    if not args.config:
        ap.error("--config is required (or use --compact-from)")
    p = export(args.config, args.seed, args.run_dir, args.out, args.n, args.max_tokens,
               compact=not args.no_compact)
    obj = json.loads(p.read_text(encoding="utf-8"))
    print(f"wrote {p} ({p.stat().st_size / 1e6:.2f} MB): {obj['n_snippets']} snippets, {obj['n_tokens']} tokens, "
          f"gate {obj['has_gate']}, dca {obj['has_dca']}, layer passes {obj['layer_passes']}")
    if not args.no_compact:
        c = compact_path(p)
        print(f"wrote {c} ({c.stat().st_size / 1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
