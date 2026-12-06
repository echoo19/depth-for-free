"""Resume and tiny-overfit checks on the real model (GPU).

Real `train()` loop, optimizer settings and learning rates; only sizes are reduced (seq 256, few steps).
"""
import json

import pytest
import torch

from lab.common import DATA_DIR, ROOT
from lab.train.train import SimulatedCrash, train

pytestmark = [
    pytest.mark.skipif(not (ROOT / "lab" / "model" / "READY").exists(),
                       reason="lab/model/READY missing (model package not finished)"),
    pytest.mark.skipif(not (DATA_DIR / "meta.json").exists(), reason="data_cache not built"),
]

SEQ = 256


def _log(d):
    return [json.loads(line) for line in (d / "train_log.jsonl").read_text().splitlines()]


@pytest.mark.parametrize("config_id", ["B", "E"])
def test_acceptance_5_resume_gives_identical_next_step_loss(gpu, tmp_path, config_id):
    """Checkpoint at 3, kill after 4, rerun: steps 4-6 must match an uninterrupted run.
    Covers data position, LR schedule, optimizer state and GPU-seconds bookkeeping."""
    kw = dict(seq_len=SEQ, eff_batch=4, micro_batch=2, warmup_steps=2)
    tokens = 6 * 4 * SEQ
    train(config_id, 0, tokens, tmp_path / "ref", **kw)
    with pytest.raises(SimulatedCrash):
        train(config_id, 0, tokens, tmp_path / "run", ckpt_every_steps=3, stop_after_steps=4, **kw)
    ck = torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=False)
    assert ck["step"] == 3 and not (tmp_path / "run" / "train_done.json").exists()
    secs_at_ckpt = ck["gpu_seconds"]
    done = train(config_id, 0, tokens, tmp_path / "run", ckpt_every_steps=3, **kw)

    ref, run = _log(tmp_path / "ref"), _log(tmp_path / "run")
    assert [r["step"] for r in run] == [1, 2, 3, 4, 5, 6]
    print(f"\n[acceptance 5] {config_id} ref losses {[round(r['loss'], 6) for r in ref]}")
    print(f"[acceptance 5] {config_id} run losses {[round(r['loss'], 6) for r in run]}")
    # the step right after the resume point, and every later one
    for a, b in zip(ref[3:], run[3:]):
        assert b["loss"] == pytest.approx(a["loss"], abs=1e-6), (a["step"], a["loss"], b["loss"])
        assert b["lr"] == a["lr"]
    assert done["steps"] == 6 and done["diverged"] is False
    assert run[3]["gpu_seconds"] > secs_at_ckpt            # GPU seconds accumulate over resume
    sa = torch.load(tmp_path / "ref" / "trainable.pt")
    sb = torch.load(tmp_path / "run" / "trainable.pt")
    assert set(sa) == set(sb)
    worst = max(float((sa[k].float() - sb[k].float()).abs().max()) for k in sa)
    assert worst <= 1e-6, worst


@pytest.mark.parametrize("config_id", ["B", "C", "D", "E"])
def test_acceptance_6_tiny_overfit(gpu, tmp_path, config_id):
    """First 60 steps of the real schedule (LR reaches 30% of peak) on 8 fixed sequences: loss must drop.
    Warmup not shortened on purpose: a 5-step warmup to full LR makes E's loss rise (1.52 -> 2.9)."""
    from lab.data.loader import train_batches

    n_steps = 60
    seqs = next(train_batches(0, seq_len=SEQ, micro_batch=8))
    done = train(config_id, 0, n_steps * 8 * SEQ, tmp_path, seq_len=SEQ, eff_batch=8,
                 micro_batch=4, sequences=seqs)
    log = _log(tmp_path)
    first, last = log[0]["loss"], sum(r["loss"] for r in log[-3:]) / 3
    print(f"\n[acceptance 6] {config_id}: loss {first:.4f} -> {last:.4f} "
          f"({[round(r['loss'], 3) for r in log[::10]]})")
    assert done["diverged"] is False and len(log) == n_steps
    assert last < first - 0.05, (first, last)
    assert all(torch.isfinite(torch.tensor(r["loss"])) for r in log)
