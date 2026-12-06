"""Build the tokenized training / held-out corpus once.

    python -m lab.data.prepare [--max-train-tokens 130000000] [--force] [--out DIR]

Writes train.bin / heldout.bin (flat uint32 ids, files joined with EOS), heldout_snippets.json
and meta.json under data_cache/ (or --out). A no-op if meta.json says the same build is complete.

Contamination: a file is dropped (before the split) if it has `def name(params)` whose name and
ordered parameter names match a HumanEval or MBPP task function. Annotations and defaults are
ignored, so `def add(self, x, y)` does not match `def add(x, y)`.
"""
from __future__ import annotations

import os

os.environ.setdefault("TOKENIZERS_PARALLELISM", "true")  # rayon threads; safe here (no fork)

import lab.common as common  # noqa: E402  (must precede datasets / transformers)

import argparse  # noqa: E402
import ast  # noqa: E402
import gzip  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

PREPARE_VERSION = 1
DEFAULT_MAX_TRAIN_TOKENS = 130_000_000
MAX_FILE_CHARS = 200_000          # skip huge files (mostly data tables)
TOKEN_DTYPE = "uint32"

PERMISSIVE_LICENSES = {
    "mit", "apache-2.0", "bsd-3-clause", "bsd-2-clause", "isc", "unlicense", "cc0-1.0",
}

CODEPARROT = {
    "name": "codeparrot/codeparrot-clean",
    "n_shards": 54,
    "shard_fmt": "file-{:012d}.json.gz",
}

LICENSE_EVIDENCE = {
    "code_search_net": (
        "REJECTED. Loads fine as parquet from the official repo code-search-net/code_search_net "
        "(main branch), but the dataset card declares `license: other` and its Licensing "
        "Information section says: 'Each example in the dataset has is extracted from a GitHub "
        "repository, and each repository has its own license. Example-wise license information "
        "is not (yet) included in this dataset: you will need to find out yourself which license "
        "the code is using.' The card's collection note says only that projects were removed if "
        "they 'do not have a license or whose license does not explicitly permit the "
        "re-distribution of parts of the project', which admits copyleft (GPL) repositories. "
        "So 'permissively licensed' cannot be verified per example."
    ),
    "codeparrot/codeparrot-clean": (
        "CHOSEN. Python files from GitHub (BigQuery public dataset export), deduplicated and "
        "cleaned; the card has no dataset-level license tag, but every row carries a `license` "
        "column with the SPDX-style license of its source repository. The column includes "
        "copyleft licenses (gpl-2.0, gpl-3.0, agpl-3.0, lgpl-*, mpl-2.0, ...), so rows are "
        "filtered to permissive licenses only: " + ", ".join(sorted(PERMISSIVE_LICENSES)) + "."
    ),
}

_DEF_RE = re.compile(r"\bdef\s+([A-Za-z_]\w*)\s*\(")
_IDENT_RE = re.compile(r"[A-Za-z_]\w*")


# --------------------------------------------------------------------------- signatures

def _balanced_params(text: str, open_idx: int, limit: int = 2000) -> str | None:
    """Text inside the parenthesis opening at text[open_idx], or None."""
    depth = 0
    end = min(len(text), open_idx + limit)
    for i in range(open_idx, end):
        ch = text[i]
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
            if depth == 0:
                return text[open_idx + 1:i]
    return None


def param_names(params: str) -> tuple[str, ...]:
    """Ordered parameter names, annotations and defaults stripped."""
    parts, depth, cur = [], 0, []
    for ch in params:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    names = []
    for p in parts:
        p = p.strip().lstrip("*").strip()
        m = _IDENT_RE.match(p)
        if m:
            names.append(m.group(0))
    return tuple(names)


def iter_def_signatures(text: str):
    """Yield (name, params) per `def`. Regex, so it works on Python 2 and partial code."""
    for m in _DEF_RE.finditer(text):
        params = _balanced_params(text, m.end() - 1)
        if params is None:
            continue
        yield m.group(1), param_names(params)


def load_task_signatures() -> tuple[dict, dict]:
    """-> ({(name, params): [task ids]}, info). MBPP uses defs called in the tests, else all."""
    from datasets import load_dataset

    sigs: dict[tuple[str, tuple[str, ...]], list[str]] = {}
    info = {"humaneval_tasks": 0, "mbpp_full_tasks": 0, "mbpp_sanitized_tasks": 0,
            "tasks_without_signature": []}

    he = load_dataset("openai/openai_humaneval", split="test")
    for row in he:
        info["humaneval_tasks"] += 1
        found = False
        for name, params in iter_def_signatures(row["prompt"]):
            if name == row["entry_point"]:
                sigs.setdefault((name, params), []).append(row["task_id"])
                found = True
        if not found:
            info["tasks_without_signature"].append(row["task_id"])

    for cfg in ("full", "sanitized"):
        dd = load_dataset("google-research-datasets/mbpp", cfg)
        for split in dd:
            for row in dd[split]:
                info[f"mbpp_{cfg}_tasks"] += 1
                tid = f"MBPP/{cfg}/{row['task_id']}"
                tests = "\n".join(list(row.get("test_list") or [])
                                  + list(row.get("challenge_test_list") or []))
                defs = list(iter_def_signatures(row["code"]))
                called = [(n, p) for n, p in defs if re.search(r"\b%s\s*\(" % re.escape(n), tests)]
                use = called or defs
                if not use:
                    info["tasks_without_signature"].append(tid)
                for n, p in use:
                    sigs.setdefault((n, p), []).append(tid)
    return sigs, info


def contamination_hit(text: str, sigs: dict, names: set[str]):
    """First matching (name, params), or None."""
    if "def" not in text:
        return None
    for m in _DEF_RE.finditer(text):
        name = m.group(1)
        if name not in names:
            continue
        params = _balanced_params(text, m.end() - 1)
        if params is None:
            continue
        key = (name, param_names(params))
        if key in sigs:
            return key
    return None


# --------------------------------------------------------------------------- corpus

def is_heldout(content: str) -> tuple[bool, str]:
    h = hashlib.sha1(content.encode("utf-8", errors="surrogatepass")).hexdigest()
    return int(h, 16) % 100 == 0, h


def iter_codeparrot_shard(shard_idx: int):
    from huggingface_hub import hf_hub_download

    fname = CODEPARROT["shard_fmt"].format(shard_idx)
    path = hf_hub_download(CODEPARROT["name"], fname, repo_type="dataset")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def extract_snippets(content: str, tokenizer, min_tokens: int = 40, max_tokens: int = 400):
    """Top-level functions as (text, n_tokens)."""
    import warnings

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # SyntaxWarning noise from corpus files
            tree = ast.parse(content)
    except Exception:
        return []
    lines = content.splitlines()
    out = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            start = min([node.lineno] + [d.lineno for d in node.decorator_list]) - 1
            text = "\n".join(lines[start:node.end_lineno]) + "\n"
            n = len(tokenizer(text, add_special_tokens=False)["input_ids"])
            if min_tokens <= n < max_tokens:
                out.append((text, n))
    return out


def prepare(out_dir: Path | None = None, max_train_tokens: int = DEFAULT_MAX_TRAIN_TOKENS,
            force: bool = False, max_shards: int | None = None, log=print) -> dict:
    out_dir = Path(out_dir) if out_dir else common.DATA_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    if meta_path.exists() and not force:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (meta.get("complete") and meta.get("prepare_version") == PREPARE_VERSION
                and meta.get("tokenizer") == common.MODEL_ID
                and (out_dir / "train.bin").exists() and (out_dir / "heldout.bin").exists()):
            log(f"[prepare] already complete ({meta['train_tokens']:,} train tokens); no-op")
            return meta
    if meta_path.exists():
        meta_path.unlink()

    t0 = time.time()
    from huggingface_hub import HfApi
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(common.MODEL_ID)
    eos = tok.eos_token_id
    assert eos is not None
    tok.model_max_length = int(1e12)  # silence "sequence longer than max length" warnings

    revision = HfApi().dataset_info(CODEPARROT["name"]).sha
    sigs, sig_info = load_task_signatures()
    sig_names = {n for n, _ in sigs}
    log(f"[prepare] {len(sigs)} task signatures ({len(sig_names)} names) from "
        f"{sig_info['humaneval_tasks']} HumanEval + {sig_info['mbpp_full_tasks']} MBPP-full + "
        f"{sig_info['mbpp_sanitized_tasks']} MBPP-sanitized tasks")

    counts = {"rows_seen": 0, "dropped_license": 0, "dropped_too_large": 0, "dropped_empty": 0,
              "dropped_duplicate": 0, "dropped_contaminated": 0, "dropped_contaminated_train": 0,
              "dropped_contaminated_heldout": 0, "train_files": 0, "heldout_files": 0}
    license_seen: dict[str, int] = {}
    license_kept: dict[str, int] = {}
    contam_examples: list[dict] = []
    contam_by_sig: dict[str, int] = {}
    seen_hashes: set[str] = set()
    snippets: list[dict] = []
    n_train = n_held = 0
    shards_used = []

    tmp_train, tmp_held = out_dir / "train.bin.tmp", out_dir / "heldout.bin.tmp"
    with open(tmp_train, "wb") as f_train, open(tmp_held, "wb") as f_held:

        def flush(batch):
            nonlocal n_train, n_held
            if not batch:
                return
            enc = tok([c for _, c, _ in batch], add_special_tokens=False)["input_ids"]
            for (held, content, rec), ids in zip(batch, enc):
                arr = np.asarray(ids + [eos], dtype=TOKEN_DTYPE)
                if held:
                    arr.tofile(f_held)
                    n_held += arr.size
                    counts["heldout_files"] += 1
                    if len(snippets) < 400:
                        for text, n in extract_snippets(content, tok)[:1]:
                            snippets.append({"text": text, "n_tokens": n,
                                             "repo": rec["repo_name"], "path": rec["path"],
                                             "license": rec["license"]})
                else:
                    if n_train >= max_train_tokens:
                        counts["unused_after_cap"] = counts.get("unused_after_cap", 0) + 1
                        continue
                    arr.tofile(f_train)
                    n_train += arr.size
                    counts["train_files"] += 1
                license_kept[rec["license"]] = license_kept.get(rec["license"], 0) + 1

        for shard in range(1, CODEPARROT["n_shards"] + 1):
            if n_train >= max_train_tokens or (max_shards and shard > max_shards):
                break
            log(f"[prepare] shard {shard}: downloading / reading ... "
                f"(train tokens so far {n_train:,})")
            keep = []
            for rec in iter_codeparrot_shard(shard):
                counts["rows_seen"] += 1
                lic = (rec.get("license") or "").lower()
                license_seen[lic] = license_seen.get(lic, 0) + 1
                if lic not in PERMISSIVE_LICENSES:
                    counts["dropped_license"] += 1
                    continue
                content = rec.get("content") or ""
                if not content.strip():
                    counts["dropped_empty"] += 1
                    continue
                if len(content) > MAX_FILE_CHARS:
                    counts["dropped_too_large"] += 1
                    continue
                held, h = is_heldout(content)
                if h in seen_hashes:
                    counts["dropped_duplicate"] += 1
                    continue
                seen_hashes.add(h)
                hit = contamination_hit(content, sigs, sig_names)
                if hit is not None:
                    counts["dropped_contaminated"] += 1
                    counts["dropped_contaminated_heldout" if held
                           else "dropped_contaminated_train"] += 1
                    label = f"def {hit[0]}({', '.join(hit[1])})"
                    contam_by_sig[label] = contam_by_sig.get(label, 0) + 1
                    if len(contam_examples) < 25:
                        contam_examples.append({"repo": rec["repo_name"], "path": rec["path"],
                                                "matched": label, "tasks": sigs[hit][:5]})
                    continue
                keep.append((h, held, content,
                             {"repo_name": rec["repo_name"], "path": rec["path"], "license": lic}))
            # fixed pseudo-random order
            keep.sort(key=lambda x: x[0])
            shards_used.append(shard)
            batch = []
            for h, held, content, rec in keep:
                batch.append((held, content, rec))
                if len(batch) >= 256:
                    flush(batch)
                    batch = []
                    if n_train >= max_train_tokens:
                        break
            flush(batch)
            log(f"[prepare] shard {shard} done: train {n_train:,} tok / {counts['train_files']:,} "
                f"files, heldout {n_held:,} tok / {counts['heldout_files']:,} files, "
                f"contaminated dropped {counts['dropped_contaminated']:,}, "
                f"{time.time() - t0:.0f}s")

    os.replace(tmp_train, out_dir / "train.bin")
    os.replace(tmp_held, out_dir / "heldout.bin")
    (out_dir / "heldout_snippets.json").write_text(
        json.dumps(snippets, ensure_ascii=False, indent=1), encoding="utf-8")

    top_sigs = sorted(contam_by_sig.items(), key=lambda kv: -kv[1])[:30]
    meta = {
        "complete": True,
        "prepare_version": PREPARE_VERSION,
        "dataset": CODEPARROT["name"],
        "dataset_revision": revision,
        "dataset_shards_used": [CODEPARROT["shard_fmt"].format(s) for s in shards_used],
        "license": "per-file; filtered to permissive: " + ", ".join(sorted(PERMISSIVE_LICENSES)),
        "license_filter": sorted(PERMISSIVE_LICENSES),
        "license_evidence": LICENSE_EVIDENCE,
        "license_counts_seen": dict(sorted(license_seen.items(), key=lambda kv: -kv[1])),
        "license_counts_kept": dict(sorted(license_kept.items(), key=lambda kv: -kv[1])),
        "unit": "whole Python source files",
        "file_order": "shards in index order; within a shard files sorted by sha1(content)",
        "split_rule": "sha1(utf-8 content) as int % 100 == 0 -> held-out",
        "max_file_chars": MAX_FILE_CHARS,
        "max_train_tokens": max_train_tokens,
        "counts": counts,
        "train_files": counts["train_files"],
        "heldout_files": counts["heldout_files"],
        "train_tokens": n_train,
        "heldout_tokens": n_held,
        "contamination": {
            "rule": "file contains `def <name>(<params>)` with the same name and the same ordered "
                    "parameter names (annotations, defaults, whitespace ignored) as the entry "
                    "function of any HumanEval or MBPP (full + sanitized, all splits) task; "
                    "applied before the train/held-out split",
            "n_task_signatures": len(sigs),
            "suite_task_counts": {k: v for k, v in sig_info.items() if k.endswith("_tasks")},
            "tasks_without_signature": sig_info["tasks_without_signature"],
            "files_dropped": counts["dropped_contaminated"],
            "files_dropped_train": counts["dropped_contaminated_train"],
            "files_dropped_heldout": counts["dropped_contaminated_heldout"],
            "top_matched_signatures": top_sigs,
            "examples": contam_examples,
        },
        "tokenizer": common.MODEL_ID,
        "eos_token_id": eos,
        "dtype": TOKEN_DTYPE,
        "n_heldout_snippet_candidates": len(snippets),
        "seconds": round(time.time() - t0, 1),
        "python": sys.version.split()[0],
    }
    tmp = out_dir / "meta.json.tmp"
    tmp.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    os.replace(tmp, meta_path)
    log(f"[prepare] done in {meta['seconds']}s: {n_train:,} train tokens in "
        f"{counts['train_files']:,} files; {n_held:,} held-out tokens in "
        f"{counts['heldout_files']:,} files; {counts['dropped_contaminated']:,} contaminated "
        f"files dropped")
    return meta


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--max-train-tokens", type=int, default=DEFAULT_MAX_TRAIN_TOKENS)
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args(argv)
    prepare(Path(a.out) if a.out else None, a.max_train_tokens, a.force, a.max_shards)


if __name__ == "__main__":
    main()
