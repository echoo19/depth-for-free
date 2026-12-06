"""run_eval plumbing for quantized evaluation: the backend actually used is written into
metrics.json and every eval JSON, and backends are never mixed inside one output directory.
CPU only: the model is a scripted fake carrying the `quant_info` that quantize_model_ sets."""
import json

import pytest


class _Tok:
    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(range(len(text.split())))}


class _Model:
    config_id, seed = "A", 0
    tokenizer = _Tok()

    def __init__(self, quant_info):
        if quant_info is not None:
            self.quant_info = quant_info

    def generate_batch(self, prompts, max_new_tokens, stop):
        return ["    return None\n" for _ in prompts]


def _info(backend, bits):
    return {"backend": backend, "bits": bits, "simulated_memory": backend == "rtn", "n_modules": 196,
            "n_params": 123, "requested_backend": "auto", "fallback": backend == "rtn",
            "bnb_message": "ok", "self_test": {"message": "ok"}, "modules": ["x"] * 196}


def _run(monkeypatch, tmp_path, quant_info, extra=()):
    from lab.eval import metrics, run_eval

    monkeypatch.setattr(run_eval, "load_model", lambda *a, **k: _Model(quant_info))
    monkeypatch.setattr(metrics, "compute_metrics", lambda model: {
        "perplexity": 3.0, "tokens_per_sec": 40.0, "peak_vram_mb": 1800.0, "added_params": 0,
        "layer_passes": 28})
    monkeypatch.setenv("LAB_GPU_LOCK_HELD", "1")
    monkeypatch.setenv("LAB_QUANT_BACKEND", "auto")       # = the default; removed again at teardown
    args = ["--config", "A", "--suites", "mbpp_dev", "--modes", "single", "--limit", "2", "--metrics",
            "--out-dir", str(tmp_path), *extra]
    return run_eval.main(args)


def test_quant_fields_written_to_metrics_and_eval_files(tmp_path, monkeypatch):
    assert _run(monkeypatch, tmp_path, _info("bnb", 8), ["--quant-bits", "8"]) == 0
    m = json.loads((tmp_path / "metrics.json").read_text())
    assert m["quant_backend"] == "bnb" and m["quant_bits"] == 8 and m["simulated_memory"] is False
    assert m["perplexity"] == 3.0 and m["quant_info"]["n_modules"] == 196
    assert "modules" not in m["quant_info"]                    # the 196 names stay out of the file
    e = json.loads((tmp_path / "eval_mbpp_dev_single_limit2.json").read_text())
    assert e["quant_backend"] == "bnb" and e["quant_bits"] == 8 and e["simulated_memory"] is False


def test_fallback_backend_is_recorded_and_never_mixed_on_resume(tmp_path, monkeypatch):
    assert _run(monkeypatch, tmp_path, _info("bnb", 4), ["--quant-bits", "4"]) == 0
    (tmp_path / "eval_mbpp_dev_single_limit2.json").unlink()   # "crashed before this part"
    with pytest.raises(SystemExit, match="Refusing to mix"):   # resumed job fell back to rtn
        _run(monkeypatch, tmp_path, _info("rtn", 4), ["--quant-bits", "4"])
    assert not (tmp_path / "eval_mbpp_dev_single_limit2.json").exists()
    assert _run(monkeypatch, tmp_path, _info("bnb", 4), ["--quant-bits", "4"]) == 0
    e = json.loads((tmp_path / "eval_mbpp_dev_single_limit2.json").read_text())
    assert e["quant_backend"] == "bnb" and e["simulated_memory"] is False


def test_rtn_is_marked_simulated_and_unquantized_runs_are_unchanged(tmp_path, monkeypatch):
    q, full = tmp_path / "q", tmp_path / "full"
    assert _run(monkeypatch, q, _info("rtn", 4), ["--quant-bits", "4", "--quant-backend", "rtn"]) == 0
    import os
    assert os.environ.get("LAB_QUANT_BACKEND") == "rtn"        # how the choice reaches quantize_model_
    m = json.loads((q / "metrics.json").read_text())
    assert m["quant_backend"] == "rtn" and m["simulated_memory"] is True
    assert _run(monkeypatch, full, None) == 0
    m = json.loads((full / "metrics.json").read_text())
    assert "quant_backend" not in m and "simulated_memory" not in m
    e = json.loads((full / "eval_mbpp_dev_single_limit2.json").read_text())
    assert e["quant_bits"] is None and "quant_backend" not in e


def test_quant_bits_mismatch_or_missing_quant_info_is_an_error(tmp_path, monkeypatch):
    with pytest.raises(SystemExit, match="does not match"):
        _run(monkeypatch, tmp_path, _info("bnb", 8), ["--quant-bits", "4"])
    with pytest.raises(SystemExit, match="does not match"):
        _run(monkeypatch, tmp_path, None, ["--quant-bits", "4"])
    with pytest.raises(SystemExit, match="needs --quant-bits"):
        _run(monkeypatch, tmp_path, None, ["--quant-backend", "rtn"])
    assert not list(tmp_path.glob("*.json"))
