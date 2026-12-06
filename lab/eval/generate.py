"""Greedy generation and the stop / truncation rule.

Completions are cut at the first top-level (column 0) `def`, `class`, `if __name__` or `print(`.
Applied twice: as stop strings in `generate_batch` (saves GPU time) and by `truncate_completion`
on the result, so it does not depend on the wrapper's stop handling.
"""
from __future__ import annotations

import re

from lab.eval import prompts as P

# The stop strings with the leading "\n" generalised to "start of a line".
_STOP_RE = re.compile(r"^(?:def |class |if __name__|print\()", re.MULTILINE)


def truncate_completion(text: str, extra_stop: tuple[str, ...] | list[str] = ()) -> str:
    """Cut before the first top-level stop or any string in `extra_stop`. Idempotent."""
    m = _STOP_RE.search(text)
    if m:
        text = text[: m.start()]
    for s in extra_stop:
        i = text.find(s)
        if i >= 0:
            text = text[:i]
    return text


def fix_first_line_indent(text: str) -> str:
    """Indent the first line to body level if the model left it at column 0.

    After a docstring the base model often drops the first line's indent but indents the rest,
    giving an IndentationError. The prompt ends inside a function, so line 1 is always body code.
    """
    if not text or text[0].isspace():
        return text
    return P.BODY_INDENT + text


def generate_completions(model, prompts: list[str], batch_size: int = P.EVAL_BATCH_SIZE,
                         max_new_tokens: int = P.MAX_NEW_TOKENS, progress=None,
                         extra_stop: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Greedy completions in the original order. Sorted by length to cut padding; caller holds the GPU lock."""
    if not prompts:
        return []
    tok = model.tokenizer
    lengths = [len(tok(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    order = sorted(range(len(prompts)), key=lambda i: -lengths[i])
    out: list[str | None] = [None] * len(prompts)
    for start in range(0, len(order), batch_size):
        idx = order[start:start + batch_size]
        texts = model.generate_batch([prompts[i] for i in idx], max_new_tokens,
                                     list(P.STOP_SEQUENCES) + list(extra_stop))
        if len(texts) != len(idx):
            raise RuntimeError("generate_batch returned a different number of completions")
        for i, t in zip(idx, texts):
            out[i] = truncate_completion(fix_first_line_indent(t), extra_stop)
        if progress is not None:
            progress(min(start + batch_size, len(order)), len(order))
    return out  # type: ignore[return-value]
