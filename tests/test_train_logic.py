"""Training-loop logic on CPU with a tiny stand-in model exposing the wrapper interface."""
import json
import math
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from lab.train.train import SimulatedCrash, lr_factor, train

VOCAB, D, T = 64, 16, 12


class Tiny(nn.Module):
    """Frozen embedding/head + a trainable low-rank update ("lora") + a scalar gate ("new")."""

    def __init__(self, config_id, seed):
        super().__init__()
        g = torch.Generator().manual_seed(1234)          # frozen base: same for every seed
        self.emb = nn.Parameter(torch.randn(VOCAB, D, generator=g), requires_grad=False)
        self.head = nn.Parameter(torch.randn(VOCAB, D, generator=g) * 0.3, requires_grad=False)
        gs = torch.Generator().manual_seed(seed)
        self.lora_A = nn.Parameter(torch.randn(4, D, generator=gs) * 0.3)
        self.lora_B = nn.Parameter(torch.zeros(D, 4))
        self.alpha = nn.Parameter(torch.zeros(()))
        self._stats = {}

    def forward(self, input_ids, labels=None, return_traces=False, attention_mask=None):
        h = self.emb[input_ids]
        h = h + (1.0 + self.alpha) * F.linear(F.linear(h, self.lora_A), self.lora_B)
        logits = h @ self.head.T
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), labels[:, 1:].reshape(-1))
        self._stats = {"alpha": float(self.alpha.detach())}
        return SimpleNamespace(logits=logits, loss=loss, traces=None)

    def param_groups(self):
        return {"lora": [self.lora_A, self.lora_B], "new": [self.alpha]}

    def trainable_state_dict(self):
        return {k: v.detach().cpu().clone() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, sd, strict=True):
        own = dict(self.named_parameters())
        assert not strict or set(sd) == {k for k, v in own.items() if v.requires_grad}
        with torch.no_grad():
            for k, v in sd.items():
                own[k].copy_(v)

    def set_gradient_checkpointing(self, flag):
        self.grad_ckpt = flag

    def stats(self):
        return self._stats


def _seqs(n=8):
    return torch.randint(0, VOCAB, (n, T), generator=torch.Generator().manual_seed(7))


def _kw(**over):
    kw = dict(seq_len=T, eff_batch=4, micro_batch=2, device="cpu", model_factory=Tiny,
              sequences=_seqs(), warmup_steps=3, lr_lora=1e-2, lr_new=1e-2)
    kw.update(over)
    return kw


def _log(d):
    return [json.loads(line) for line in (d / "train_log.jsonl").read_text().splitlines()]


def test_lr_schedule_warmup_then_cosine_to_ten_percent():
    total, warm = 1000, 200
    assert lr_factor(0, total, warm) == pytest.approx(1 / 200)
    assert lr_factor(199, total, warm) == pytest.approx(1.0)
    assert lr_factor(200, total, warm) == pytest.approx(1.0)
    assert lr_factor(600, total, warm) == pytest.approx(0.1 + 0.9 * 0.5)
    assert lr_factor(999, total, warm) == pytest.approx(0.1, abs=1e-3)
    vals = [lr_factor(s, total, warm) for s in range(total)]
    assert all(a <= b for a, b in zip(vals[:200], vals[1:200]))
    assert all(a >= b for a, b in zip(vals[200:], vals[201:]))
    assert min(vals[200:]) >= 0.1


def test_steps_tokens_outputs_and_noop(tmp_path):
    tokens = 10 * 4 * T + 5                      # rounds down to 10 steps
    done = train("B", 0, tokens, tmp_path, **_kw())
    assert done["steps"] == 10 and done["tokens"] == 10 * 4 * T and done["diverged"] is False
    for f in ("config.json", "train_log.jsonl", "checkpoint.pt", "trainable.pt", "train_done.json"):
        assert (tmp_path / f).exists(), f
    cfg = json.loads((tmp_path / "config.json").read_text())
    assert cfg["betas"] == [0.9, 0.95] and cfg["weight_decay"] == 0.0 and cfg["grad_clip"] == 1.0
    assert cfg["total_steps"] == 10 and cfg["accum_steps"] == 2
    log = _log(tmp_path)
    assert [r["step"] for r in log] == list(range(1, 11))
    assert {"loss", "lr", "lr_lora", "lr_new", "gpu_seconds", "tokens", "alpha"} <= set(log[0])
    assert log[-1]["loss"] < log[0]["loss"]
    assert log[2]["lr_lora"] == pytest.approx(1e-2)             # end of warmup = peak
    sd = torch.load(tmp_path / "trainable.pt")
    assert set(sd) == {"lora_A", "lora_B", "alpha"}
    before = (tmp_path / "train_log.jsonl").read_text()
    again = train("B", 0, tokens, tmp_path, **_kw())           # finished -> no-op
    assert again == done and (tmp_path / "train_log.jsonl").read_text() == before


def test_lr_groups_and_lr_scale(tmp_path):
    train("B", 0, 6 * 4 * T, tmp_path / "a", **_kw(lr_lora=1e-4, lr_new=1e-3))
    train("B", 0, 6 * 4 * T, tmp_path / "b", **_kw(lr_lora=1e-4, lr_new=1e-3, lr_scale=0.5))
    a, b = _log(tmp_path / "a"), _log(tmp_path / "b")
    assert a[2]["lr_lora"] == pytest.approx(1e-4) and a[2]["lr_new"] == pytest.approx(1e-3)
    for ra, rb in zip(a, b):
        assert rb["lr_lora"] == pytest.approx(ra["lr_lora"] / 2)
        assert rb["lr_new"] == pytest.approx(ra["lr_new"] / 2)


def test_crash_and_resume_is_bit_identical(tmp_path):
    tokens = 12 * 4 * T
    ref = train("B", 0, tokens, tmp_path / "ref", **_kw())
    with pytest.raises(SimulatedCrash):          # checkpoint at 4 and 8, "killed" after step 9
        train("B", 0, tokens, tmp_path / "run", **_kw(ckpt_every_steps=4, stop_after_steps=9))
    assert not (tmp_path / "run" / "train_done.json").exists()
    assert [r["step"] for r in _log(tmp_path / "run")] == list(range(1, 10))
    assert torch.load(tmp_path / "run" / "checkpoint.pt", weights_only=False)["step"] == 8
    done = train("B", 0, tokens, tmp_path / "run", **_kw(ckpt_every_steps=4))
    a, b = _log(tmp_path / "ref"), _log(tmp_path / "run")
    assert [r["step"] for r in b] == list(range(1, 13))        # no duplicated / missing steps
    assert [r["loss"] for r in a] == [r["loss"] for r in b]    # exact, incl. the step after resume
    assert [r["lr"] for r in a] == [r["lr"] for r in b]
    assert done["final_loss"] == ref["final_loss"]
    sa = torch.load(tmp_path / "ref" / "trainable.pt")
    sb = torch.load(tmp_path / "run" / "trainable.pt")
    assert all(torch.equal(sa[k], sb[k]) for k in sa)
    assert b[-1]["gpu_seconds"] >= b[8]["gpu_seconds"] >= b[7]["gpu_seconds"]  # cumulative


def test_resume_with_different_settings_is_refused(tmp_path):
    with pytest.raises(SimulatedCrash):
        train("B", 0, 12 * 4 * T, tmp_path, **_kw(ckpt_every_steps=2, stop_after_steps=3))
    with pytest.raises(ValueError, match="different settings"):
        train("B", 0, 12 * 4 * T, tmp_path, **_kw(lr_scale=0.5))
    with pytest.raises(ValueError, match="different settings"):
        train("B", 1, 12 * 4 * T, tmp_path, **_kw())


def test_time_based_checkpoint(tmp_path):
    with pytest.raises(SimulatedCrash):
        train("B", 0, 12 * 4 * T, tmp_path, **_kw(ckpt_minutes=0.0, stop_after_steps=5))
    assert torch.load(tmp_path / "checkpoint.pt", weights_only=False)["step"] == 5


def test_divergence_by_running_loss(tmp_path):
    done = train("B", 0, 200 * 4 * T, tmp_path,
                 **_kw(lr_lora=30.0, lr_new=30.0, grad_clip=1e9, divergence_ref_step=2,
                       divergence_window=2, warmup_steps=20))
    assert done["diverged"] is True and done["steps"] < 200
    assert "divergence_reason" in done and not (tmp_path / "trainable.pt").exists()
    assert json.loads((tmp_path / "train_done.json").read_text())["diverged"] is True


def test_divergence_on_nan(tmp_path):
    class NaNTiny(Tiny):
        def forward(self, input_ids, labels=None, **kw):
            out = super().forward(input_ids, labels=labels)
            self.calls = getattr(self, "calls", 0) + 1
            if self.calls > 2:                     # from the second optimizer step on
                out.loss = out.loss * float("nan")
            return out

    done = train("B", 0, 20 * 4 * T, tmp_path, **_kw(model_factory=NaNTiny))
    assert done["diverged"] is True and done["steps"] == 1
    assert math.isfinite(done["final_loss"])


def test_cli_exit_code_3_on_diverged_run(tmp_path, monkeypatch):
    from lab.train import train as train_mod

    monkeypatch.setattr(train_mod, "train", lambda *a, **k: {"diverged": True})
    assert train_mod.main(["--config", "B", "--seed", "0", "--tokens", "1", "--out",
                           str(tmp_path)]) == 3
    monkeypatch.setattr(train_mod, "train", lambda *a, **k: {"diverged": False})
    assert train_mod.main(["--config", "B", "--seed", "0", "--tokens", "1", "--out",
                           str(tmp_path)]) == 0
