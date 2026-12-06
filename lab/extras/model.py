"""Extra forward paths for the exploratory experiments, as one subclass of `LoopDCAModel`.
`ExtrasModel` overrides `_trunk` and is driven by an `XSpec`; the default spec reproduces the
main trunk bit for bit.

pass_sweep (C, E): h1 = block(h0), h2 = block(h1), g = gate(h1).
    1 pass: coda gets h1.  2 passes: h1 + g * (h2 - h1) (the trained model).
    3 anchored: h1 + g * (block(h2) - h1).  3 chained: x2 = h1 + g * (h2 - h1), then
    x2 + gate(x2) * (block(x2) - x2).  E's pass three: "shift" reuses pass-two routing with the
    history shifted one pass; "plain" runs without routing. Neither was trained for.

where_to_loop (A): layers s..s+L-1 run twice; the rest see h2 (naive) or h1 + f * (h2 - h1).

early_exit (C, E): skip pass two where |g| < threshold (g depends on h1 only).
    kv_passone: skipped tokens keep h1, and later tokens see their pass-one K/V in pass two
    (simulated by feeding the pass-one layer input again; tied weights give the same K/V).
    gate_zero: compute everything, zero g for skipped tokens; no saving, comparison only.

two_gate (C_two_gate): d1 = gate1(h0), x1 = h1 + d1 * (h0 - h1); g2 = gate(x1),
    x2 = x1 + g2 * (block(x1) - x1). Both zero-init, so identity at init.

dca_qkv (D_qkv): at middle layer i >= 1, separate DCA-lite mixes feed q, k, v (via pre-hooks on
    the projections); residual and MLP see the plain stream.
"""
from __future__ import annotations

import lab.common as common  # noqa: F401  (first: pins the HF cache)

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from lab.model.configs import ModelConfig, get_config
from lab.model.dca import DCAMix
from lab.model.gate import DampGate
from lab.model.wrapper import LoopDCAModel, _additive_mask, build_model


@dataclass(frozen=True)
class XSpec:
    n_passes: int | None = None            # None -> the config's own
    pass3: str = "anchored"                # "anchored" | "chained"
    pass3_dca: str = "shift"               # "shift" | "plain"
    loop_span: tuple | None = None         # (start layer, length)
    span_gate: float | None = None         # None = naive
    exit_threshold: float | None = None
    exit_mode: str = "kv_passone"          # "kv_passone" | "gate_zero"
    two_gate: bool = False
    dca_qkv: bool = False

    def to_json(self) -> dict:
        d = asdict(self)
        if d["loop_span"] is not None:
            d["loop_span"] = list(d["loop_span"])
        if d["exit_threshold"] is not None and math.isinf(d["exit_threshold"]):
            d["exit_threshold"] = "inf" if d["exit_threshold"] > 0 else "-inf"
        return d


# dca=False for D_qkv on purpose: ExtrasModel builds the q/k/v mixers itself.
EXTRA_CONFIGS: dict[str, tuple[ModelConfig, XSpec]] = {
    # no LoRA: only the gate trains
    "C_gate_only": (ModelConfig("C_gate_only", loop=True, gate=True, dca=False, lora=False), XSpec()),
    "C_two_gate": (ModelConfig("C_two_gate", loop=True, gate=True, dca=False, lora=True), XSpec(two_gate=True)),
    "D_qkv": (ModelConfig("D_qkv", loop=False, gate=False, dca=False, lora=True), XSpec(dca_qkv=True)),
}
QKV = ("q", "k", "v")


def resolve_config(config_id: str) -> tuple[ModelConfig, XSpec]:
    if config_id in EXTRA_CONFIGS:
        return EXTRA_CONFIGS[config_id]
    return get_config(config_id), XSpec()


class ExtrasModel(LoopDCAModel):
    def __init__(self, hf, tokenizer, config: ModelConfig, seed: int, model_id: str, spec: XSpec | None = None):
        super().__init__(hf, tokenizer, config, seed, model_id)
        self.gate1 = None
        self.dca_qkv = None
        self._qkv_slot = None
        self._qkv_hooks = []
        self._rec = None
        self.track_gate = False            # record g during generation
        self.collect_g = False             # keep |g| values for threshold calibration
        self.reset_exit_counts()
        self.x = XSpec()
        device = next(hf.parameters()).device
        spec = spec or XSpec()
        if spec.two_gate:
            self.gate1 = DampGate(self.d_model).to(device)
        if spec.dca_qkv:
            self.dca_qkv = nn.ModuleDict()
            for name in QKV:
                mods = nn.ModuleDict()
                for i in range(1, len(self.middle_idx)):       # layer 0 has no history
                    mods[str(i)] = DCAMix(self.d_model, i)
                self.dca_qkv[name] = mods
            self.dca_qkv.to(device)
            for li in self.middle_idx:
                attn = hf.model.layers[li].self_attn
                for name in QKV:
                    self._qkv_hooks.append(
                        getattr(attn, f"{name}_proj").register_forward_pre_hook(self._make_qkv_hook(name)))
        self.set_spec(spec)

    # ------------------------------------------------------------------ spec

    def set_spec(self, spec: XSpec) -> None:
        cfg = self.cfg
        n_layers = len(self.hf.model.layers)
        n_mid = len(self.middle_idx)
        if spec.two_gate != (self.gate1 is not None) or spec.dca_qkv != (self.dca_qkv is not None):
            raise ValueError("two_gate / dca_qkv are fixed at construction (they own parameters)")
        if spec.pass3 not in ("anchored", "chained") or spec.pass3_dca not in ("shift", "plain") \
                or spec.exit_mode not in ("kv_passone", "gate_zero"):
            raise ValueError(f"bad spec {spec}")
        passes = cfg.passes if spec.n_passes is None else int(spec.n_passes)
        if passes not in (1, 2, 3):
            raise ValueError("n_passes must be 1, 2 or 3")
        if passes > 1 and cfg.dca and not cfg.loop:
            raise ValueError("config D has routing parameters for one pass only")
        if spec.loop_span is not None:
            s, length = (int(v) for v in spec.loop_span)
            if cfg.loop or cfg.dca or cfg.lora or spec.n_passes is not None or spec.two_gate or spec.dca_qkv \
                    or spec.exit_threshold is not None:
                raise ValueError("loop_span is for the plain baseline (config A) only")
            if not (0 <= s and length >= 1 and s + length <= n_layers):
                raise ValueError(f"loop_span {spec.loop_span} outside the {n_layers}-layer model")
            self.layer_passes_per_token = n_layers + length
        else:
            if spec.span_gate is not None:
                raise ValueError("span_gate needs loop_span")
            self.layer_passes_per_token = n_layers + n_mid * (passes - 1)
        if spec.exit_threshold is not None and not (cfg.loop and cfg.gate and passes == 2 and not spec.two_gate):
            raise ValueError("early exit needs a gated 2-pass loop config (C or E)")
        if spec.two_gate and not (cfg.loop and cfg.gate and not cfg.dca and passes == 2):
            raise ValueError("two_gate is defined for the 2-pass loop config without DCA")
        if spec.dca_qkv and (cfg.loop or cfg.dca or passes != 1):
            raise ValueError("dca_qkv is defined for a single pass without DCA-lite")
        self.x = spec
        self.n_passes = passes

    def set_gradient_checkpointing(self, flag: bool):
        if flag:
            raise NotImplementedError("ExtrasModel does not implement gradient checkpointing "
                                      "(the main runs do not use it either: PLAN_LOCK)")
        self._grad_ckpt = False

    def _make_qkv_hook(self, name: str):
        def hook(_module, args):
            slot = self._qkv_slot
            if slot is None:                # outside a routed call: leave the input alone
                return None
            return (slot[name],) + tuple(args[1:])
        return hook

    # ------------------------------------------------------------------ early-exit accounting

    def reset_exit_counts(self) -> None:
        self.exit_counts = {"tokens": 0, "skipped": 0}
        self.g_values: list[torch.Tensor] = []

    def effective_layer_passes(self) -> float | None:
        """Average layer passes per processed token under the kv_passone exit rule."""
        c = self.exit_counts
        if not c["tokens"]:
            return None
        n_layers, n_mid = len(self.hf.model.layers), len(self.middle_idx)
        return n_layers + n_mid * (1.0 - c["skipped"] / c["tokens"])

    @torch.inference_mode()
    def generate_ids(self, input_ids, attention_mask=None, max_new_tokens: int = 256,
                     stop: list[str] | None = None, ignore_eos: bool = False) -> list[list[int]]:
        if not self.track_gate:
            return super().generate_ids(input_ids, attention_mask, max_new_tokens, stop, ignore_eos)
        self._rec = []
        try:
            out = super().generate_ids(input_ids, attention_mask, max_new_tokens, stop, ignore_eos)
            rec = self._rec
        finally:
            self._rec = None
        self._account(rec, out)
        return out

    def _account(self, rec: list, out: list[list[int]]) -> None:
        """Count tokens as a batch-1 run would: real prompt tokens plus fed-back generated ones.
        Steps of rows that already finished in the batch are not counted."""
        if not rec:
            return
        g0, m0 = rec[0]
        steps = torch.cat([g for g, _ in rec[1:]], dim=1) if len(rec) > 1 else g0[:, :0]
        vals = []
        for b in range(g0.shape[0]):
            vals.append(g0[b] if m0 is None else g0[b][m0[b]])
            vals.append(steps[b, : min(len(out[b]), steps.shape[1])])
        absg = torch.cat(vals).float().abs()
        self.exit_counts["tokens"] += int(absg.numel())
        if self.x.exit_threshold is not None:
            self.exit_counts["skipped"] += int((absg < self.x.exit_threshold).sum())
        if self.collect_g:
            self.g_values.append(absg.cpu())

    # ------------------------------------------------------------------ core

    def _trunk(self, input_ids, key_mask, position_ids, state, want_traces: bool, keep_stats: bool):
        cfg, sp = self.cfg, self.x
        model = self.hf.model
        x = model.embed_tokens(input_ids)
        q_len = x.shape[1]
        k_len = q_len + (state.seen if state is not None else 0)
        mask = _additive_mask(key_mask, q_len, k_len, x.dtype, x.device)
        pos_emb = model.rotary_emb(x, position_ids)
        kvs = state.kvs if state is not None else None
        n_calls = 0

        def run(li, h):
            nonlocal n_calls
            kv = kvs[n_calls] if kvs is not None else None
            n_calls += 1
            return self._call_layer(li, h, mask, pos_emb, kv)

        g = d1 = skip = None
        dca_traces = [] if want_traces and (cfg.dca or sp.dca_qkv) else None
        dca_abs = [] if keep_stats and (cfg.dca or sp.dca_qkv) else None

        if sp.loop_span is not None:
            s, length = sp.loop_span
            for li in range(0, s + length):
                x = run(li, x)
            h1 = x
            for li in range(s, s + length):
                x = run(li, x)
            if sp.span_gate is not None:
                gc = torch.full(h1.shape[:-1], float(sp.span_gate), dtype=torch.float32, device=h1.device)
                x = DampGate.blend(h1, x, gc)
            for li in range(s + length, len(model.layers)):
                x = run(li, x)
        else:
            for li in self.prelude_idx:
                x = run(li, x)
            h0 = x
            history = [x] if (cfg.dca or sp.dca_qkv) else None
            n_mid = len(self.middle_idx)

            def block_pass(x, pass_no, mixers, hist, record=None, override=None):
                """One pass through the middle block. mixers: DCA-lite ModuleDict or None."""
                for i, li in enumerate(self.middle_idx):
                    a = None
                    if sp.dca_qkv:
                        if i >= 1:
                            mixes, ws = {}, {}
                            norm = model.layers[li].input_layernorm
                            for name in QKV:
                                mix, w = self.dca_qkv[name][str(i)](hist)
                                mixes[name], ws[name] = norm(mix), w
                            self._qkv_slot = mixes
                            try:
                                x = run(li, x)       # residual + MLP see the plain stream
                            finally:
                                self._qkv_slot = None
                            if dca_abs is not None:
                                dca_abs.append(torch.stack([w.detach().abs().mean() for w in ws.values()]).mean())
                            if dca_traces is not None:
                                dca_traces.append({"pass": pass_no, "layer": li,
                                                   **{n: w.detach().float().cpu() for n, w in ws.items()}})
                        else:
                            x = run(li, x)
                        hist.append(x)
                        continue
                    inp = x
                    mixer = mixers[str(i)] if (mixers is not None and str(i) in mixers) else None
                    if mixer is not None:
                        inp, a = mixer(hist)
                    if record is not None:
                        record.append(inp)
                    if override is not None:
                        inp = torch.where(skip.unsqueeze(-1), override[i], inp)
                    x = run(li, inp)
                    if hist is not None:
                        hist.append(x)
                    if dca_abs is not None and a is not None:
                        dca_abs.append(a.detach().abs().mean())
                    if dca_traces is not None and mixers is not None:
                        w = a.detach() if a is not None else x.new_zeros((*x.shape[:2], 0))
                        dca_traces.append({"pass": pass_no, "layer": li, "weights": w.float().cpu()})
                return x

            exit_kv = sp.exit_threshold is not None and sp.exit_mode == "kv_passone"
            rec1 = [] if exit_kv else None
            x = block_pass(x, 1, self.dca["pass1"] if cfg.dca else None, history, record=rec1)
            h1 = x
            if sp.two_gate:
                d1 = self.gate1(h0)
                h1 = x = DampGate.blend(h1, h0, d1)          # x1 = h1 + d1 * (h0 - h1)

            if self.n_passes >= 2:
                if cfg.gate:
                    g = self.gate(h1)
                    if self._rec is not None and state is not None:
                        self._rec.append((g.detach(), None if key_mask is None else key_mask[:, -q_len:]))
                if sp.exit_threshold is not None:
                    skip = g.detach().abs() < sp.exit_threshold
                x = block_pass(h1, 2, self.dca["pass2"] if cfg.dca else None, history,
                               override=rec1 if exit_kv else None)
                h2 = x
                if self.n_passes == 2:
                    if g is not None:
                        x = DampGate.blend(h1, h2, g)
                    # no gate (A_naive_loop): coda gets h2 as is
                else:
                    x_in = h2 if (sp.pass3 == "anchored" or g is None) else DampGate.blend(h1, h2, g)
                    mix3 = hist3 = None
                    if cfg.dca and sp.pass3_dca == "shift":
                        mix3 = self.dca["pass2"]
                        hist3 = [history[0]] + history[1 + n_mid: 2 * n_mid] + [x_in]
                    h3 = block_pass(x_in, 3, mix3, hist3)
                    if g is None:
                        x = h3
                    elif sp.pass3 == "anchored":
                        x = DampGate.blend(h1, h3, g)
                    else:
                        x = DampGate.blend(x_in, h3, self.gate(x_in))
                if skip is not None:
                    x = torch.where(skip.unsqueeze(-1), h1, x)

            for li in self.coda_idx:
                x = run(li, x)

        if keep_stats:
            self._last = {"gate": g.detach() if g is not None else None, "dca_abs": dca_abs,
                          "gate1": d1.detach() if d1 is not None else None}
        traces = None
        if want_traces:
            traces = {
                "layer_passes": n_calls,
                "gate": g.detach().float().cpu() if g is not None else None,
                "dca": dca_traces,
                "gate1": d1.detach().float().cpu() if d1 is not None else None,
                "skip": skip.cpu() if skip is not None else None,
            }
        return x, traces

    # ------------------------------------------------------------------ logging

    @torch.no_grad()
    def stats(self) -> dict[str, float]:
        out = super().stats()
        if self.gate1 is not None:
            out["alpha1"] = float(self.gate1.alpha)
            out["gate1_w_norm"] = float(self.gate1.w.norm())
            out["gate1_b"] = float(self.gate1.b)
            d1 = self._last.get("gate1")
            if d1 is not None:
                out["damp1_mean"] = float(d1.float().mean())
        if self.dca_qkv is not None:
            for name, mods in self.dca_qkv.items():
                out[f"dca_{name}_u_norm"] = sum(float(m.u.pow(2).sum()) for m in mods.values()) ** 0.5
                out[f"dca_{name}_c_norm"] = sum(float(m.c.pow(2).sum()) for m in mods.values()) ** 0.5
            absw = self._last.get("dca_abs")
            if absw:
                out["dca_abs_weight_mean"] = float(torch.stack(absw).mean())
        return out


def build_extras(config, seed: int, spec: XSpec | None = None, model_id: str | None = None,
                 device: str = "cuda", dtype: torch.dtype = torch.bfloat16) -> ExtrasModel:
    """`config`: a main config id, an EXTRA_CONFIGS id, or a ModelConfig.
    Caller holds `lab.common.gpu_lock()` on CUDA."""
    if isinstance(config, ModelConfig):
        cfg, default = config, XSpec()
    else:
        cfg, default = resolve_config(config)
    base = build_model("A", seed, model_id=model_id, device=device, dtype=dtype)
    model = ExtrasModel(base.hf, base.tokenizer, cfg, seed, base.model_id, spec if spec is not None else default)
    model.eval()
    return model
