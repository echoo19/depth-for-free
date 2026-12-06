"""Overlap-free held-out windows and the scripts/phase5_metrics.py job with stub models.
CPU only, tiny synthetic corpora."""
import importlib.util
import json
import math

import numpy as np
import pytest

from lab import common
from lab.report import clean_windows as cw

EOS = 9999


def _load_script():
    spec = importlib.util.spec_from_file_location("phase5_metrics", common.ROOT / "scripts" / "phase5_metrics.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_shingle_hash_equals_for_equal_spans_only():
    rng = np.random.default_rng(0)
    t = rng.integers(0, 50000, 500).astype(np.uint32)
    h = cw.shingle_hashes(t, 8)
    assert h.shape == (493,) and h.dtype == np.uint64
    t2 = np.concatenate([rng.integers(0, 50000, 77).astype(np.uint32), t[100:140]])
    h2 = cw.shingle_hashes(t2, 8)
    assert np.array_equal(h2[77:77 + 33], h[100:133])              # same span, any position
    assert len(set(h.tolist())) == 493                             # no collisions on random data
    assert cw.shingle_hashes(t[:5], 8).size == 0
    z = cw.shingle_hashes(np.zeros(20, dtype=np.uint32), 8)        # token id 0 still contributes
    assert z[0] != 0 and cw.shingle_hashes(np.array([0] * 7 + [1], dtype=np.uint32), 8)[0] != z[0]


def _corpus(seed=0):
    """Held-out stream of 6 files; files 1 and 4 are copies of training files, file 2 shares a
    40-token block with training data, the rest is unique."""
    rng = np.random.default_rng(seed)
    train = rng.integers(0, 5000, 20000).astype(np.uint32)
    files = [rng.integers(5000, 9000, n).astype(np.uint32) for n in (300, 260, 400, 50, 280, 350)]
    files[1] = train[1000:1260].copy()
    files[4] = train[7000:7280].copy()
    files[2][200:240] = train[3000:3040]
    held = np.concatenate([np.concatenate([f, [EOS]]) for f in files]).astype(np.uint32)
    return train, held, files


def _brute_hits(held, train, k):
    spans = {tuple(train[i:i + k].tolist()) for i in range(len(train) - k + 1)}
    return np.array([tuple(held[i:i + k].tolist()) in spans for i in range(len(held) - k + 1)])


@pytest.mark.parametrize("chunk", [4_000_000, 777, 33])
def test_hits_match_brute_force_for_any_chunk_size(chunk):
    train, held, _ = _corpus()
    got = cw.mark_hits(held, train, shingle=16, chunk=chunk)
    assert np.array_equal(got, _brute_hits(held, train, 16))
    assert got.sum() > 400 and not got.all()


def test_selected_windows_are_clean_disjoint_and_spread_over_files():
    train, held, files = _corpus()
    sel = cw.select(held, train, EOS, seq_len=64, shingle=16, n_max=8, chunk=1000)
    assert sel["seq_len"] == 64 and sel["shingle"] == 16 and sel["n_windows"] == len(sel["windows"]) == 8
    offs = [w["offset"] for w in sel["windows"]]
    assert offs == sorted(offs) and all(b - a >= 64 for a, b in zip(offs, offs[1:]))
    spans = {tuple(train[i:i + 16].tolist()) for i in range(len(train) - 15)}
    bounds = cw.file_bounds(held, EOS)
    assert [e - s for s, e in bounds] == [len(f) for f in files]
    for w in sel["windows"]:
        win = held[w["offset"]:w["offset"] + 64]
        assert not any(tuple(win[i:i + 16].tolist()) in spans for i in range(49))
        s, e = bounds[w["file"]]
        assert s <= w["offset"] and w["inside_file"] == (w["offset"] + 64 <= e) and EOS not in win
    # copied files and the 50-token file give no window; one window per file before any second
    assert {w["file"] for w in sel["windows"]} == {0, 2, 5} and sel["n_files"] == 3
    st = sel["stats"]
    assert st["heldout_files"] == 6 and st["files_with_clean_window_inside"] == 3
    assert st["heldout_spans_hit"] == int(_brute_hits(held, train, 16).sum())
    assert st["max_nonoverlapping_clean_windows"] >= 8 and 0 < st["hit_share"] < 1
    # file 2: the shared block at 200..240 forces its windows around it
    f2 = bounds[2][0]
    assert all(not (w["offset"] < f2 + 240 and w["offset"] + 64 > f2 + 200)
               for w in sel["windows"] if w["file"] == 2)
    few = cw.select(held, train, EOS, seq_len=64, shingle=16, n_max=3)
    assert sorted(w["file"] for w in few["windows"]) == [0, 2, 5]      # as many distinct files as possible
    again = cw.select(held, train, EOS, seq_len=64, shingle=16, n_max=8)
    assert again["windows"] == sel["windows"] and cw.windows_id(again) == cw.windows_id(sel)   # deterministic


def test_cross_file_windows_only_when_inside_file_ones_run_out():
    rng = np.random.default_rng(3)
    train = rng.integers(0, 100, 2000).astype(np.uint32)
    files = [rng.integers(5000, 9000, n).astype(np.uint32) for n in (40, 50, 45, 200)]
    held = np.concatenate([np.concatenate([f, [EOS]]) for f in files]).astype(np.uint32)
    sel = cw.select(held, train, EOS, seq_len=64, shingle=16, n_max=10)
    inside = [w for w in sel["windows"] if w["inside_file"]]
    assert len(inside) == 3 and {w["file"] for w in inside} == {3}
    assert any(not w["inside_file"] for w in sel["windows"])
    offs = [w["offset"] for w in sel["windows"]]
    assert all(b - a >= 64 for a, b in zip(offs, offs[1:]))


def test_load_windows_checks_the_data_and_real_selection_file_if_present(tmp_path):
    train, held, _ = _corpus()
    sel = cw.select(held, train, EOS, seq_len=64, shingle=16, n_max=5)
    p = cw.write_json(sel, tmp_path / "heldout_clean.json")
    arr, back = cw.load_windows(p, held)
    assert arr.shape == (5, 64) and arr.dtype == np.int64 and back["windows"] == sel["windows"]
    assert np.array_equal(arr[0], held[sel["windows"][0]["offset"]:][:64])
    other = held.copy()
    other[0] += 1
    with pytest.raises(ValueError):
        cw.load_windows(p, other)
    real = common.DATA_DIR / "heldout_clean.json"
    if real.exists():                                    # the selection made for the real corpus
        r = json.loads(real.read_text(encoding="utf-8"))
        offs = [w["offset"] for w in r["windows"]]
        assert r["seq_len"] == 1024 and r["shingle"] == 32 and 1 <= r["n_windows"] <= 300
        assert offs == sorted(offs) and all(b - a >= 1024 for a, b in zip(offs, offs[1:]))
        assert r["n_files"] == len({w["file"] for w in r["windows"]})


# --------------------------------------------------------------------------- the GPU job, with stubs

class _Out:
    def __init__(self, loss):
        self.loss = loss


class _Stub:
    """Loss depends on the model and on the window, like a real model's would."""
    training = False

    def __init__(self, name, log):
        self.name, self.log = name, log
        self.bias = {"A": 1.00, "A_naive_loop": 2.5, "B": 0.95, "C": 0.90}[name.split("_seed")[0]]

    def eval(self):
        return self

    def train(self, mode=True):
        return self

    def forward(self, ids, labels=None):
        import torch

        assert ids.shape == (1, 64) and labels is ids
        return _Out(torch.tensor(self.bias + float(ids[0, 0] % 7) / 100))


def _job_env(tmp_path, P):
    train, held, _ = _corpus()
    data = tmp_path / "data"
    data.mkdir()
    train.tofile(data / "train.bin")
    held.tofile(data / "heldout.bin")
    (data / "meta.json").write_text(json.dumps({"dtype": "uint32", "eos_token_id": EOS}))
    runs = tmp_path / "runs"
    for name, trained in (("A_seed0", False), ("B_seed0", True), ("C_seed1", True), ("D_seed0", False),
                          ("B_lr0.5_seed0", True)):
        (runs / name).mkdir(parents=True)
        if trained:
            (runs / name / "trainable.pt").write_bytes(b"x")
    return data, runs


def test_phase5_job_is_interleaved_resumable_and_writes_metrics_v2(tmp_path, capsys):
    torch = pytest.importorskip("torch")
    P = _load_script()
    data, runs = _job_env(tmp_path, P)
    sel = P.select_windows(data, n_max=6, seq_len=64, shingle=16)
    assert sel["n_windows"] == 6 and (data / "heldout_clean.json").exists()
    assert P.select_windows(data, 6, 64, 16)["windows"] == sel["windows"]          # not redone
    models = P.discover_models(runs)
    # A and the naive loop always; trained runs only with a trainable.pt (D_seed0 has none)
    assert [m["name"] for m in models] == ["A_seed0", "A_naive_loop_seed0", "B_lr0.5_seed0", "B_seed0", "C_seed1"]
    assert [(m["config"], m["seed"]) for m in models] == [("A", 0), ("A_naive_loop", 0), ("B", 0), ("B", 0), ("C", 1)]
    windows, sel2 = cw.load_windows(data / "heldout_clean.json", np.fromfile(data / "heldout.bin", dtype=np.uint32))
    seqs = torch.from_numpy(windows)
    wid = cw.windows_id(sel2)
    assert P.needs(models[0], wid, 3) == {"ppl": True, "speed": [1, 2, 3]}

    log, speeds = [], iter(range(1000))

    def loader(config, seed, run_dir):
        log.append(("load", run_dir.name))
        return _Stub(run_dir.name.replace("B_lr0.5", "B"), log)

    def speed_fn(model, details=False):
        k = next(speeds)
        log.append(("speed", model.name))
        if k == 7:
            raise KeyboardInterrupt("simulated crash in round 2")
        return {"tokens_per_sec": 40.0 + k, "exact": True, "seconds": [5.0] * 20}

    with pytest.raises(KeyboardInterrupt):
        P.run_all(models, seqs, sel2, 3, loader, speed_fn)
    # round 1 finished for all five models, round 2 for two of them
    done = {m["name"]: json.loads((m["run_dir"] / "metrics_v2.json").read_text()) for m in models}
    assert [d["n_speed_rounds"] for d in done.values()] == [2, 2, 1, 1, 1]
    assert all("tokens_per_sec_median" not in d for d in done.values())            # never a median of too few rounds
    assert all(d["windows_id"] == wid and d["n_windows"] == 6 for d in done.values())
    # interleaved: every model once per round, in the same order, one load per model per round
    loads = [x[1] for x in log if x[0] == "load"]
    assert loads[:5] == [m["name"] for m in models] and loads[5:8] == [m["name"] for m in models][:3]
    # resume: continues with the missing steps only
    log.clear()
    P.run_all(models, seqs, sel2, 3, loader, speed_fn)
    loads = [x[1] for x in log if x[0] == "load"]
    assert loads == ["B_lr0.5_seed0", "B_seed0", "C_seed1"] + [m["name"] for m in models]
    for m in models:
        d = json.loads((m["run_dir"] / "metrics_v2.json").read_text())
        assert d["n_speed_rounds"] == 3 and len(d["tokens_per_sec_rounds"]) == 3
        assert d["tokens_per_sec_median"] == sorted(d["tokens_per_sec_rounds"])[1]
        assert d["tokens_per_sec_min"] <= d["tokens_per_sec_median"] <= d["tokens_per_sec_max"]
        assert [r["round"] for r in d["speed_rounds"]] == [1, 2, 3]
        assert len(d["window_losses"]) == 6 and d["config_id"] == m["config"] and d["seed"] == m["seed"]
        assert d["perplexity_clean"] == pytest.approx(math.exp(sum(d["window_losses"]) / 6))
        assert P.needs(m, wid, 3) == {"ppl": False, "speed": []}
    a = json.loads((runs / "A_seed0" / "metrics_v2.json").read_text())
    b = json.loads((runs / "B_seed0" / "metrics_v2.json").read_text())
    assert [x - y for x, y in zip(b["window_losses"], a["window_losses"])] == pytest.approx([-0.05] * 6)
    log.clear()
    P.run_all(models, seqs, sel2, 3, loader, speed_fn)
    assert log == []                                                               # complete: nothing loaded
    # a new selection invalidates the perplexity but keeps the speed rounds
    assert P.needs(models[0], "other-selection", 3) == {"ppl": True, "speed": []}


def test_phase5_dry_run_lists_work_and_touches_nothing(tmp_path, capsys):
    pytest.importorskip("torch")
    P = _load_script()
    data, runs = _job_env(tmp_path, P)
    args = ["--data-dir", str(data), "--runs-dir", str(runs), "--seq-len", "64", "--shingle", "16", "--n-windows", "6"]
    assert P.main(["--dry-run"] + args) == 0
    assert "not found: run `python scripts/phase5_metrics.py --select-only` first" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        P.main(args)                                       # the GPU job never selects by itself
    assert P.main(["--select-only"] + args) == 0
    capsys.readouterr()
    before = sorted(str(p) for p in tmp_path.rglob("*"))
    assert P.main(["--dry-run"] + args) == 0
    out = capsys.readouterr().out
    assert "5 models, 6 clean windows" in out and "dry run: 20 steps to do, nothing executed" in out
    assert "C_seed1" in out and "clean perplexity, speed round 1, speed round 2, speed round 3" in out
    assert "D_seed0" not in out and sorted(str(p) for p in tmp_path.rglob("*")) == before
    assert P.main(["--dry-run", "--only", "B_seed0", "--rounds", "1"] + args) == 0
    assert "dry run: 2 steps to do" in capsys.readouterr().out
