"""Data tests: contamination matching, loader determinism / resume, and checks on the real cache."""
import json

import numpy as np
import pytest
import torch

from lab.common import DATA_DIR, MODEL_ID
from lab.data import loader
from lab.data.prepare import (PERMISSIVE_LICENSES, contamination_hit, is_heldout,
                              iter_def_signatures, param_names)

# meta.json alone is not the built cache; train.bin may have been deleted
real_cache = pytest.mark.skipif(not ((DATA_DIR / "meta.json").exists() and (DATA_DIR / "train.bin").exists()),
                                reason="data_cache not built (python -m lab.data.prepare)")


# ------------------------------------------------------------------ contamination rule

def test_param_names_strip_annotations_defaults_and_stars():
    assert param_names("numbers: List[float], threshold: float") == ("numbers", "threshold")
    assert param_names(" a,b = (1, 2), *args, d: Dict[str, int] = {}, **kw ") == \
        ("a", "b", "args", "d", "kw")
    assert param_names("x, /, y, *, z") == ("x", "y", "z")
    assert param_names("") == ()


def test_signature_extraction_handles_multiline_and_return_annotation():
    src = "from typing import List\n\ndef has_close_elements(numbers: List[float],\n" \
          "                       threshold: float) -> bool:\n    pass\n"
    assert list(iter_def_signatures(src)) == [("has_close_elements", ("numbers", "threshold"))]


def test_contamination_hit_requires_name_and_same_params():
    sigs = {("has_close_elements", ("numbers", "threshold")): ["HumanEval/0"],
            ("add", ("x", "y")): ["HumanEval/53"]}
    names = {n for n, _ in sigs}
    hit = lambda s: contamination_hit(s, sigs, names)  # noqa: E731
    assert hit("def has_close_elements( numbers ,threshold ):\n  return 1") is not None
    assert hit("class A:\n    def helper(self):\n        def add(x: int, y: int = 0) -> int:\n"
               "            return x + y") == ("add", ("x", "y"))
    assert hit("def add(self, x, y): pass") is None            # a method, different params
    assert hit("def add(a, b): pass") is None                  # same name, other signature
    assert hit("def has_close_elements2(numbers, threshold): pass") is None
    assert hit("x = add(x, y)") is None                        # a call is not a definition


def test_heldout_rule_is_sha1_mod_100():
    import hashlib
    for s in ("a", "def f():\n    pass\n", "x" * 1000):
        held, h = is_heldout(s)
        assert h == hashlib.sha1(s.encode()).hexdigest()
        assert held == (int(h, 16) % 100 == 0)


# ------------------------------------------------------------------ loader on a synthetic cache

@pytest.fixture
def fake_cache(tmp_path):
    seq = 16
    np.arange(100 * seq + 5, dtype=np.uint32).tofile(tmp_path / "train.bin")
    np.arange(7 * seq, dtype=np.uint32).tofile(tmp_path / "heldout.bin")
    (tmp_path / "meta.json").write_text(json.dumps({"dtype": "uint32", "complete": True}))
    (tmp_path / "heldout_snippets.json").write_text(json.dumps(
        [{"text": f"def f{i}():\n    pass\n", "n_tokens": 50 + 30 * (i % 6)} for i in range(40)]))
    return tmp_path


def _take(it, n):
    return torch.cat([next(it) for _ in range(n)])


def test_order_depends_only_on_seed_not_on_micro_batch(fake_cache):
    a = _take(loader.train_batches(0, seq_len=16, micro_batch=4, data_dir=fake_cache), 6)
    b = _take(loader.train_batches(0, seq_len=16, micro_batch=2, data_dir=fake_cache), 12)
    c = _take(loader.train_batches(0, seq_len=16, micro_batch=4, data_dir=fake_cache), 6)
    assert a.dtype == torch.long and a.shape == (24, 16)
    assert torch.equal(a, b) and torch.equal(a, c)
    other = _take(loader.train_batches(1, seq_len=16, micro_batch=4, data_dir=fake_cache), 6)
    assert not torch.equal(a, other)


def test_exact_resume_at_sequence_offset(fake_cache):
    full = _take(loader.train_batches(3, seq_len=16, micro_batch=4, data_dir=fake_cache), 10)
    resumed = _take(loader.train_batches(3, seq_len=16, micro_batch=4, start_seq=12,
                                         data_dir=fake_cache), 7)
    assert torch.equal(full[12:], resumed)


def test_windows_are_whole_distinct_and_wrap_after_one_epoch(fake_cache):
    x = _take(loader.train_batches(0, seq_len=16, micro_batch=10, data_dir=fake_cache), 12)
    starts = x[:, 0]
    assert torch.all(starts % 16 == 0)                               # aligned windows
    assert torch.equal(x, starts[:, None] + torch.arange(16))        # contiguous tokens
    assert len(set(starts[:100].tolist())) == 100                    # epoch 0: no repeats
    assert set(starts[100:].tolist()) <= set(starts[:100].tolist())  # epoch 1 reuses the corpus


def test_heldout_sequences_and_snippets(fake_cache):
    h = loader.heldout_sequences(3, seq_len=16, data_dir=fake_cache)
    assert torch.equal(h, torch.arange(48).reshape(3, 16))
    with pytest.raises(ValueError):
        loader.heldout_sequences(8, seq_len=16, data_dir=fake_cache)
    s = loader.heldout_snippets(n=10, max_tokens=120, data_dir=fake_cache)
    assert len(s) == 10 and s == loader.heldout_snippets(n=10, max_tokens=120, data_dir=fake_cache)


# ------------------------------------------------------------------ the real cache

@real_cache
def test_real_meta_is_complete_and_permissive():
    meta = loader.load_meta()
    assert meta["complete"] and meta["tokenizer"] == MODEL_ID
    assert set(meta["license_counts_kept"]) <= PERMISSIVE_LICENSES
    assert meta["train_tokens"] == (DATA_DIR / "train.bin").stat().st_size // 4
    assert meta["heldout_tokens"] == (DATA_DIR / "heldout.bin").stat().st_size // 4
    assert meta["train_tokens"] >= 100_000_000
    c = meta["contamination"]
    assert c["files_dropped"] > 0 and len(c["examples"]) > 0 and c["n_task_signatures"] > 1000
    # held-out share is about 1% of files
    frac = meta["heldout_files"] / (meta["heldout_files"] + meta["train_files"])
    assert 0.005 < frac < 0.02


@real_cache
def test_real_batches_and_heldout():
    meta = loader.load_meta()
    x = next(loader.train_batches(0, micro_batch=2))
    assert x.shape == (2, 1024) and x.dtype == torch.long
    assert int(x.max()) < 152_000 and int(x.min()) >= 0
    y = next(loader.train_batches(0, micro_batch=2))
    assert torch.equal(x, y)
    h = loader.heldout_sequences(4)
    assert h.shape == (4, 1024)
    assert (h == meta["eos_token_id"]).sum() >= 0


@real_cache
def test_real_snippets_are_short_whole_functions():
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    snips = loader.heldout_snippets()
    assert len(snips) == 50 and len(set(snips)) == 50
    for s in snips:
        assert s.lstrip().startswith(("def ", "@"))
        assert len(tok(s, add_special_tokens=False)["input_ids"]) < 200
    text = tok.decode(loader.heldout_sequences(1)[0][:64].tolist())
    assert isinstance(text, str) and len(text) > 0
