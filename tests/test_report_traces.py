"""Token-type classification and trace JSON building, with synthetic traces."""
import json

import numpy as np
import pytest

from lab.report import traces as T

SRC = 'def add_one(x, n=10):\n    # bump\n    total = x + 3.5\n    return "ok" if total else None\n'


def _split(text, pieces):
    assert "".join(pieces) == text
    return pieces


def test_classify_subword_tokens_with_leading_spaces():
    toks = _split(SRC, ["def", " add", "_one", "(", "x", ",", " n", "=", "10", "):", "\n", "    ",
                        "# bump", "\n   ", " total", " =", " x", " +", " 3", ".5", "\n    ",
                        "return", ' "', "ok", '"', " if", " total", " else", " None", "\n"])
    types = T.classify_tokens(SRC, None, toks)
    expect = ["keyword", "identifier", "identifier", "punctuation", "identifier", "punctuation",
              "identifier", "punctuation", "number", "punctuation", "whitespace", "whitespace",
              "other", "whitespace", "identifier", "punctuation", "identifier", "punctuation",
              "number", "number", "whitespace", "keyword", "other", "other", "other", "keyword",
              "identifier", "keyword", "keyword", "whitespace"]
    assert types == expect, list(zip(toks, types))
    assert set(types) <= set(T.TOKEN_TYPES)


def test_token_spanning_several_python_tokens_takes_majority():
    text = "x = foo(1)\n"
    # "foo(" -> 3 identifier chars vs 1 punctuation; ")\n" -> punctuation (whitespace ignored)
    assert T.classify_tokens(text, None, ["x", " =", " foo(", "1", ")\n"]) == \
        ["identifier", "punctuation", "identifier", "number", "punctuation"]
    # tie -> earliest category
    assert T.classify_tokens("a+\n", None, ["a+", "\n"]) == ["identifier", "whitespace"]


def test_explicit_offsets():
    text = "while True:\n    pass\n"
    offs = [(0, 5), (5, 10), (10, 11), (11, 16), (16, 20), (20, 21)]
    assert T.classify_tokens(text, offs) == ["keyword", "keyword", "punctuation", "whitespace",
                                              "keyword", "whitespace"]


def test_multiline_string_and_keyword_inside_string_are_other():
    text = 'def f():\n    """return the\n    value for x"""\n    return 1\n'
    toks = _split(text, ["def", " f", "():", "\n    ", '"""', "return", " the", "\n    ", "value",
                         " for", " x", '"""', "\n    ", "return", " 1", "\n"])
    types = T.classify_tokens(text, None, toks)
    assert types[4:12] == ["other"] * 8        # everything inside the docstring, incl. its newline
    assert types[13] == "keyword" and types[14] == "number"


def test_invalid_python_falls_back_to_regex_lexer():
    text = "def broken(:\n    x = [1, 2\n  return 'unterminated\n"
    cats, lexer = T.char_types(text)
    assert lexer == "regex" and len(cats) == len(text)
    toks = _split(text, ["def", " broken", "(:", "\n    ", "x", " =", " [", "1", ",", " 2", "\n  ",
                         "return", " 'unterminated", "\n"])
    types = T.classify_tokens(text, None, toks)
    assert types[:3] == ["keyword", "identifier", "punctuation"]
    assert types[7] == "number" and types[11] == "keyword" and types[12] == "other"


def test_string_heuristic_when_tokens_do_not_tile_the_text():
    toks = [" return", "foo", " 42", "  ", "==", "\n", "#c"]
    types = T.classify_tokens("something else entirely", None, toks)
    assert types == ["keyword", "identifier", "number", "whitespace", "punctuation", "whitespace", "other"]
    assert T.offsets_from_tokens("ab", ["a", "c"]) is None


def _synthetic(n_tokens, with_gate=True, with_dca=True, two_pass=False, seed=0):
    rng = np.random.default_rng(seed)
    tr = {"layer_passes": 38 if two_pass else 28, "gate": None, "dca": None}
    if with_gate:
        tr["gate"] = rng.random((1, n_tokens)).astype(np.float32) * 0.5
    if with_dca:
        calls, m = [], 0
        for p in ([1, 2] if two_pass else [1]):
            for layer in range(9, 12):
                calls.append({"pass": p, "layer": layer,
                              "weights": np.tanh(rng.normal(0, 0.1, (1, n_tokens, m))).astype(np.float32)})
                m += 1
        tr["dca"] = calls
    return tr


def test_build_trace_json_schema_and_rounding(tmp_path):
    toks = ["def", " f", "(", "x", "):", "\n    ", "return", " x", " +", " 1", "\n"]
    text = "".join(toks)
    items = [{"text": text, "tokens": toks, "offsets": None,
              "traces": _synthetic(len(toks), two_pass=True, seed=s)} for s in range(3)]
    obj = T.build_trace_json("E", 0, "fake/model", None, items)
    assert obj["schema_version"] == 1 and obj["config_id"] == "E" and obj["layer_passes"] == 38
    assert obj["has_gate"] and obj["has_dca"] and obj["n_snippets"] == 3 and obj["n_tokens"] == 33
    assert obj["token_types"] == T.TOKEN_TYPES
    assert obj["dca_calls"] == [{"pass": p, "layer": l, "m": m} for m, (p, l) in
                                enumerate([(1, 9), (1, 10), (1, 11), (2, 9), (2, 10), (2, 11)])]
    s0 = obj["snippets"][0]
    assert s0["tokens"] == toks and "".join(s0["tokens"]) == s0["text"]
    assert len(s0["types"]) == len(s0["gate"]) == len(toks)
    assert len(s0["dca"]) == 6 and all(len(call) == len(toks) for call in s0["dca"])
    assert s0["dca"][0][0] == [] and len(s0["dca"][5][0]) == 5
    # values are the model's, rounded to 4 decimals
    g = items[0]["traces"]["gate"][0]
    assert s0["gate"] == pytest.approx(g.tolist(), abs=5.1e-5)
    assert all(v == round(v, 4) for v in s0["gate"])
    assert s0["dca"][3][2] == pytest.approx(items[0]["traces"]["dca"][3]["weights"][0, 2].tolist(), abs=5.1e-5)
    kw =[g for s in obj["snippets"] for t, g in zip(s["types"], s["gate"]) if t == "keyword"]
    assert obj["gate_by_type"]["keyword"]["n"] == len(kw) == 6
    assert obj["gate_by_type"]["keyword"]["mean"] == pytest.approx(np.mean(kw), abs=1e-4)
    assert obj["gate_by_type"]["other"]["n"] == 0 and obj["gate_by_type"]["other"]["mean"] is None
    assert [len(r) for r in obj["dca_mean_abs"]] == [0, 1, 2, 3, 4, 5]
    p =T.write_json(obj, tmp_path / "sub" / "E_seed0.json")
    assert json.loads(p.read_text(encoding="utf-8")) == obj


def test_build_trace_json_torch_tensors_and_configs_without_gate_or_dca():
    torch = pytest.importorskip("torch")
    toks = ["x", " =", " 1", "\n"]
    tr = {"layer_passes": 28, "gate": None,
          "dca": [{"pass": 1, "layer": 9, "weights": torch.zeros(1, 4, 0)},
                  {"pass": 1, "layer": 10, "weights": torch.full((1, 4, 1), -0.00001)}]}
    d = T.build_trace_json("D", 1, None, 28, [{"text": "".join(toks), "tokens": toks, "offsets": None,
                                               "traces": tr}])
    assert d["has_gate"] is False and d["gate_by_type"] is None and d["snippets"][0]["gate"] is None
    assert d["dca_calls"] == [{"pass": 1, "layer": 9, "m": 0}, {"pass": 1, "layer": 10, "m": 1}]
    assert d["snippets"][0]["dca"][0] == [[]] * 4
    assert d["snippets"][0]["dca"][1] == [[0.0]] * 4            # "-0.0" is normalised
    assert "-0.0" not in json.dumps(d)
    b = T.build_trace_json("B", 0, None, 28, [{"text": "".join(toks), "tokens": toks, "offsets": None,
                                               "traces": {"layer_passes": 28, "gate": None, "dca": None}}])
    assert b["has_dca"] is False and b["dca_calls"] is None and b["dca_mean_abs"] is None
    with pytest.raises(ValueError):
        T.build_snippet_record(0, "x = 1\n", toks, None, {"gate": [[0.1, 0.2]], "dca": None})


class _FakeTok:
    """Whitespace-keeping tokenizer with offsets, to test tokenize_snippet without a model."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re
        spans = [m.span() for m in re.finditer(r"\s*\S+|\s+$", text)]
        out = {"input_ids": list(range(len(spans)))}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


def test_tokenize_snippet_truncates_and_tiles_text():
    text = "def f(x):\n    return x + 1\n"
    ids, toks, offs, used = T.tokenize_snippet(_FakeTok(), text, max_tokens=4)
    assert len(ids) == len(toks) == len(offs) == 4
    assert "".join(toks) == used and text.startswith(used)
    assert T.classify_tokens(used, offs, toks)[0] == "keyword"


# --------------------------------------------------------------------------- export with a stub model
# stub forward(input_ids, return_traces=True).traces: {"layer_passes": int, "gate": Tensor[B, T] | None,
#   "dca": [{"pass", "layer", "weights": Tensor[B, T, m]}, ...] | None}, detached float32 CPU

class _StubTok:
    """Offset spans skip leading whitespace, as a real BPE mapping can."""

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        import re
        spans = [m.span() for m in re.finditer(r"\S+", text)]
        out = {"input_ids": [3 + i for i in range(len(spans))]}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


class _StubOut:
    def __init__(self, traces):
        self.logits, self.loss, self.traces = None, None, traces


def _stub_model(config_id, n_mid=3, drop=None):
    torch = pytest.importorskip("torch")

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokenizer = _StubTok()
            self.config_id, self.model_id = config_id, "stub/model"
            self.loop = config_id in ("C", "E")
            self.has_dca = config_id in ("D", "E")
            self.layer_passes_per_token = 28 + (n_mid if self.loop else 0)
            self.p = torch.nn.Parameter(torch.zeros(1))
            self.calls, self.modes = [], []

        @property
        def device(self):
            return self.p.device

        def forward(self, input_ids, labels=None, return_traces=False, attention_mask=None):
            assert input_ids.dim() == 2 and input_ids.shape[0] == 1 and input_ids.dtype == torch.long
            assert not torch.is_grad_enabled() and not self.training
            self.calls.append(input_ids.shape[1])
            if not return_traces:
                return _StubOut(None)
            T_ = input_ids.shape[1]
            pos = torch.arange(T_, dtype=torch.float32)
            gate = (0.05 + 0.01 * pos)[None] if (self.loop and drop != "gate") else None
            dca = None
            if self.has_dca and drop != "dca":
                dca, m = [], 0
                for ps in ([1, 2] if self.loop else [1]):
                    for li in range(9, 9 + n_mid):
                        w = torch.zeros(1, T_, m)
                        for j in range(m):
                            w[0, :, j] = (0.01 * (j + 1) * (1 if (j + li) % 2 else -1)) * (1 + pos / 10)
                        dca.append({"pass": ps, "layer": li, "weights": w})
                        m += 1
            return _StubOut({"layer_passes": self.layer_passes_per_token, "gate": gate, "dca": dca})

    return Stub()


SNIPS = ["def add(a, b):\n    return a + b\n", "x = [1, 2, 3]\nfor v in x:\n    print(v)\n", ""]


@pytest.mark.parametrize("cid", ["C", "D", "E"])
def test_export_with_stub_model_writes_full_and_compact(tmp_path, cid):
    m = _stub_model(cid)
    m.train()                                             # export must switch to eval and restore
    out = T.export(cid, 0, out_path=tmp_path / f"{cid}_seed0.json", model=m, snippets=SNIPS, max_tokens=8)
    assert out == tmp_path / f"{cid}_seed0.json" and m.training is True
    full = json.loads(out.read_text(encoding="utf-8"))
    assert full["config_id"] == cid and full["seed"] == 0 and full["model_id"] == "stub/model"
    assert full["n_snippets"] == 2                        # the empty snippet is skipped
    assert m.calls == [7, 8]                              # second snippet truncated to max_tokens
    assert full["has_gate"] == (cid in "CE") and full["has_dca"] == (cid in "DE")
    assert full["layer_passes"] == (31 if cid in "CE" else 28)
    s0 = full["snippets"][0]
    assert "".join(s0["tokens"]) == s0["text"] == SNIPS[0].rstrip("\n")      # spans tile the text
    assert s0["types"][0] == "keyword" and len(s0["types"]) == 7
    if cid in "CE":
        assert s0["gate"] == [0.05, 0.06, 0.07, 0.08, 0.09, 0.1, 0.11]
        assert full["gate_by_type"]["keyword"]["n"] == 4      # def, return, for, in
    if cid in "DE":
        n_calls = 6 if cid == "E" else 3
        assert [c["m"] for c in full["dca_calls"]] == list(range(n_calls))
        assert [c["pass"] for c in full["dca_calls"]] == ([1, 1, 1, 2, 2, 2] if cid == "E" else [1, 1, 1])
        assert s0["dca"][0] == [[]] * 7 and len(s0["dca"][2][0]) == 2
        assert s0["dca"][2][4] == [0.014, -0.028]            # layer 11, token 4: +0.01 * 1.4, -0.02 * 1.4
    comp =json.loads((tmp_path / f"{cid}_seed0.compact.json").read_text(encoding="utf-8"))
    assert comp["format"] == "trace-compact" and comp["compact_version"] == 1 and comp["scale"] == 1000
    assert comp["config_id"] == cid and comp["n_tokens"] == full["n_tokens"] and comp["top_k"] == 3
    c0 = comp["snippets"][0]
    assert c0["tokens"] == s0["tokens"] and "text" not in c0
    assert [comp["token_types"][i] for i in c0["types"]] == s0["types"]
    if cid in "CE":
        assert c0["gate"] == [50, 60, 70, 80, 90, 100, 110] and comp["gate_by_type"] == full["gate_by_type"]
    else:
        assert c0["gate"] is None and comp["gate_by_type"] is None
    if cid in "DE":
        n_calls = len(full["dca_calls"])
        assert comp["dca_calls"] == full["dca_calls"]
        assert len(c0["dca_abs"]) == 7 and all(len(r) == n_calls for r in c0["dca_abs"])
        for t in range(7):
            for ci in range(n_calls):
                w = s0["dca"][ci][t]
                assert c0["dca_abs"][t][ci] == (round(1000 * sum(abs(v) for v in w) / len(w)) if w else 0)
            # top-k: the largest |a_j| of this token over all calls, strongest first
            allw = sorted(((abs(v), -ci, -j, v) for ci in range(n_calls) for j, v in enumerate(s0["dca"][ci][t])),
                          reverse=True)[:3]
            assert c0["dca_top"][t] == [[-nci, -nj, round(1000 * v)] for _a, nci, nj, v in allw]
        assert comp["dca_slot_mean_abs"] == [[round(1000 * v) for v in r] for r in full["dca_mean_abs"]]
        assert comp["dca_call_mean_abs"][0] == 0 and len(comp["dca_call_mean_abs"]) == n_calls
    else:
        assert c0["dca_abs"] is None and c0["dca_top"] is None and comp["dca_calls"] is None


def test_export_loads_trained_parameters_under_the_gpu_lock(tmp_path, monkeypatch):
    import lab.common as common

    seen, lock = {}, {"held": 0, "entered": 0}
    import contextlib

    @contextlib.contextmanager
    def fake_lock(timeout=-1):
        lock["entered"] += 1
        lock["held"] += 1
        try:
            yield
        finally:
            lock["held"] -= 1

    monkeypatch.setattr(common, "gpu_lock", fake_lock)

    def loader(config_id, seed, run_dir):
        assert lock["held"] == 1                          # the model is built inside the lock
        seen.update(config=config_id, seed=seed, run_dir=run_dir)
        m = _stub_model(config_id)
        orig = m.forward
        m.forward = lambda *a, **k: (lock.__setitem__("fwd_held", lock["held"]), orig(*a, **k))[1]
        return m

    out = T.export("E", 1, run_dir=tmp_path / "runs" / "E_seed1", out_path=tmp_path / "t" / "E_seed1.json",
                   snippets=SNIPS, loader=loader)
    assert seen == {"config": "E", "seed": 1, "run_dir": tmp_path / "runs" / "E_seed1"}
    assert lock == {"held": 0, "entered": 1, "fwd_held": 1}
    assert json.loads(out.read_text(encoding="utf-8"))["seed"] == 1
    assert T.compact_path(out) == tmp_path / "t" / "E_seed1.compact.json" and T.compact_path(out).exists()
    # default run dir and default output path
    seen.clear()
    monkeypatch.setattr(common, "TRACES_DIR", tmp_path / "default_traces")
    out = T.export("C", 0, snippets=SNIPS, loader=loader, compact=False)
    assert seen["run_dir"] == common.run_dir("C", 0) and out == tmp_path / "default_traces" / "C_seed0.json"
    assert not T.compact_path(out).exists()


def test_default_loader_is_the_evaluation_loading_path(tmp_path, monkeypatch):
    """Trained configs must go through run_eval.load_model (strict trainable.pt load)."""
    from lab.eval import run_eval

    calls = []
    monkeypatch.setattr(run_eval, "load_model", lambda *a: calls.append(a) or _stub_model(a[0]))
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")
    T.export("D", 0, run_dir=tmp_path, out_path=tmp_path / "D_seed0.json", snippets=SNIPS)
    assert calls == [("D", 0, tmp_path, None, False)]
    # that path refuses a trained config without trainable.pt
    import lab.model

    monkeypatch.undo()
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")
    monkeypatch.setattr(lab.model, "build_model", lambda *a, **k: object())
    with pytest.raises(SystemExit, match="trainable.pt"):
        T.export("D", 0, run_dir=tmp_path / "empty", out_path=tmp_path / "x.json", snippets=SNIPS)
    assert not (tmp_path / "x.json").exists()


def test_export_rejects_traces_missing_what_the_config_must_have(tmp_path):
    with pytest.raises(RuntimeError, match="gate"):
        T.export("C", 0, out_path=tmp_path / "a.json", model=_stub_model("C", drop="gate"), snippets=SNIPS)
    with pytest.raises(RuntimeError, match="DCA"):
        T.export("E", 0, out_path=tmp_path / "b.json", model=_stub_model("E", drop="dca"), snippets=SNIPS)

    class NoTraces(type(_stub_model("C"))):
        def forward(self, input_ids, **k):
            return _StubOut(None)

    with pytest.raises(RuntimeError, match="no traces"):
        T.export("C", 0, out_path=tmp_path / "c.json", model=NoTraces(), snippets=SNIPS)
    assert not list(tmp_path.glob("*.json"))


def test_cli_and_compact_size_for_a_full_size_trace(tmp_path, monkeypatch, capsys):
    from lab.report import _fake

    full = _fake._fake_trace("E", 0, n_snippets=50)       # 20 layer calls, 190 weights per token
    src = T.write_json(full, tmp_path / "E_seed0.json")
    assert T.main(["--compact-from", str(src)]) == 0
    comp_p = tmp_path / "E_seed0.compact.json"
    comp = json.loads(comp_p.read_text(encoding="utf-8"))
    assert comp["n_tokens"] == full["n_tokens"] and len(comp["dca_calls"]) == 20
    assert all(len(r) == 20 for r in comp["snippets"][0]["dca_abs"]) and len(comp["snippets"][0]["dca_top"][0]) == 3
    ratio = comp_p.stat().st_size / src.stat().st_size
    assert ratio < 0.25, ratio                             # at least 4x smaller than the full file
    # CLI as the queue runs it
    from lab.eval import run_eval
    import lab.common as common

    monkeypatch.setattr(run_eval, "load_model", lambda *a: _stub_model(a[0]))
    monkeypatch.setattr(common, "TRACES_DIR", tmp_path / "traces")
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")
    import lab.data.loader as loader

    monkeypatch.setattr(loader, "heldout_snippets", lambda n=50, max_tokens=200, data_dir=None: SNIPS[:2] * (n // 2))
    assert T.main(["--config", "C", "--seed", "0", "--n", "4"]) == 0
    assert (tmp_path / "traces" / "C_seed0.json").exists() and (tmp_path / "traces" / "C_seed0.compact.json").exists()
    assert "4 snippets" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        T.main([])
