"""LoopDCAModel: custom forward pass around the Hugging Face Qwen2 causal LM.

Calls the HF decoder layers directly: prelude once, middle block once or twice, coda once.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lab.common as common  # noqa: F401  (must precede transformers: pins the HF cache)

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .configs import LORA_ALPHA, LORA_RANK, LORA_TARGETS, ModelConfig, get_config
from .dca import DCAMix
from .gate import DampGate
from .lora import LoRALinear


@dataclass
class ModelOutput:
    logits: torch.Tensor | None
    loss: torch.Tensor | None
    traces: dict | None


class _KV:
    """KV cache for one layer pass; duck-types `cache.update` as Qwen2Attention calls it.
    layer_idx is ignored: in looped configs the same layer runs twice, each with its own cache."""

    __slots__ = ("k", "v")

    def __init__(self):
        self.k = None
        self.v = None

    def update(self, key_states, value_states, layer_idx=None, *args, **kwargs):
        if self.k is None:
            self.k, self.v = key_states, value_states
        else:
            self.k = torch.cat((self.k, key_states), dim=2)
            self.v = torch.cat((self.v, value_states), dim=2)
        return self.k, self.v


class CacheState:
    """Decoding state: one _KV per layer pass, key padding mask, positions."""

    def __init__(self, n_passes: int):
        self.kvs = [_KV() for _ in range(n_passes)]
        self.key_mask: torch.Tensor | None = None   # bool [B, K], True = real; None = no padding yet
        self.next_pos: torch.Tensor | None = None   # long [B]
        self.seen = 0                               # K, key positions cached


def _additive_mask(key_mask, q_len: int, k_len: int, dtype, device):
    """Additive mask [B or 1, 1, Q, K], or None when SDPA's causal mask is enough. Each query
    always sees itself, so padded rows never go all-masked (NaN)."""
    if key_mask is None and (q_len == 1 or q_len == k_len):
        return None
    k_pos = torch.arange(k_len, device=device)[None, :]
    q_pos = torch.arange(k_len - q_len, k_len, device=device)[:, None]
    allowed = (k_pos <= q_pos)[None]                                   # [1, Q, K]
    if key_mask is not None:
        allowed = allowed & (key_mask[:, None, :] | (k_pos == q_pos)[None])
    mask = torch.zeros(allowed.shape, dtype=dtype, device=device)
    mask.masked_fill_(~allowed, torch.finfo(dtype).min)
    return mask[:, None]


class LoopDCAModel(nn.Module):
    def __init__(self, hf, tokenizer, config: ModelConfig, seed: int, model_id: str):
        super().__init__()
        self.hf = hf
        self.tokenizer = tokenizer
        self.cfg = config
        self.config_id = config.config_id
        self.seed = seed
        self.model_id = model_id

        n_layers = len(hf.model.layers)
        if n_layers not in common.BLOCK_SPLIT:
            raise ValueError(f"no block split defined for a {n_layers}-layer model")
        split = common.BLOCK_SPLIT[n_layers]
        self.prelude_idx = list(range(split["prelude"][0], split["prelude"][1] + 1))
        self.middle_idx = list(range(split["middle"][0], split["middle"][1] + 1))
        self.coda_idx = list(range(split["coda"][0], split["coda"][1] + 1))
        assert self.prelude_idx + self.middle_idx + self.coda_idx == list(range(n_layers))
        self.layer_passes_per_token = n_layers + (len(self.middle_idx) if config.loop else 0)
        self.d_model = hf.config.hidden_size

        for p in hf.parameters():
            p.requires_grad_(False)

        device = next(hf.parameters()).device

        # LoRA on every middle-block projection, shared by both loop passes.
        if config.lora:
            gen = torch.Generator().manual_seed(int(seed))
            for li in self.middle_idx:
                layer = hf.model.layers[li]
                for owner_name, proj_name in LORA_TARGETS:
                    owner = getattr(layer, owner_name)
                    base = getattr(owner, proj_name)
                    assert isinstance(base, nn.Linear), f"layer {li} {owner_name}.{proj_name} is not nn.Linear"
                    wrapped = LoRALinear(base, base.in_features, base.out_features, LORA_RANK, LORA_ALPHA, gen)
                    setattr(owner, proj_name, wrapped.to(device))

        # New modules are zero-initialised: identity at init.
        self.gate = DampGate(self.d_model).to(device) if config.gate else None
        if config.dca:
            # One history across passes: pass p, middle layer i sees m = p * len(middle) + i states.
            n_mid = len(self.middle_idx)
            self.dca = nn.ModuleDict()
            for p in range(config.passes):
                mods = nn.ModuleDict()
                for i in range(n_mid):
                    m = p * n_mid + i
                    if m >= 1:
                        mods[str(i)] = DCAMix(self.d_model, m)
                self.dca[f"pass{p + 1}"] = mods
            self.dca.to(device)
        else:
            self.dca = None

        self._grad_ckpt = False
        self._last: dict[str, Any] = {}

    # ------------------------------------------------------------------ basics

    @property
    def device(self) -> torch.device:
        return self.hf.model.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.hf.model.embed_tokens.weight.dtype

    def _trainable_named(self):
        return [(n, p) for n, p in self.named_parameters() if p.requires_grad]

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        return {n: p.detach().to("cpu").clone() for n, p in self._trainable_named()}

    def load_trainable_state_dict(self, sd: dict[str, torch.Tensor], strict: bool = True):
        own = dict(self._trainable_named())
        missing = [k for k in own if k not in sd]
        unexpected = [k for k in sd if k not in own]
        if strict and (missing or unexpected):
            raise RuntimeError(
                f"trainable state mismatch for config {self.config_id}: "
                f"missing={missing[:5]} ({len(missing)}), unexpected={unexpected[:5]} ({len(unexpected)})"
            )
        with torch.no_grad():
            for k, p in own.items():
                if k in sd:
                    if tuple(sd[k].shape) != tuple(p.shape):
                        raise RuntimeError(f"shape mismatch for {k}: {tuple(sd[k].shape)} vs {tuple(p.shape)}")
                    p.copy_(sd[k].to(device=p.device, dtype=p.dtype))
        return missing, unexpected

    def param_groups(self) -> dict[str, list[nn.Parameter]]:
        groups: dict[str, list[nn.Parameter]] = {"lora": [], "new": []}
        for n, p in self._trainable_named():
            groups["lora" if ".lora_" in n else "new"].append(p)
        return groups

    def added_param_count(self) -> int:
        return sum(p.numel() for _, p in self._trainable_named())

    def set_gradient_checkpointing(self, flag: bool):
        """Checkpoint middle and coda layer calls in training. The frozen prelude builds no graph."""
        self._grad_ckpt = bool(flag)

    def base_linear_slots(self):
        """Yield (owner, attr, linear) for every base projection, so a quantizer can setattr it.
        For LoRA-wrapped ones the owner is the LoRALinear and attr is "base"."""
        for layer in self.hf.model.layers:
            for owner_name, proj_name in LORA_TARGETS:
                owner = getattr(layer, owner_name)
                mod = getattr(owner, proj_name)
                if isinstance(mod, LoRALinear):
                    yield mod, "base", mod.base
                else:
                    yield owner, proj_name, mod

    # ------------------------------------------------------------------ core

    def _call_layer(self, li: int, x, mask, pos_emb, kv):
        return self.hf.model.layers[li](x, attention_mask=mask, position_embeddings=pos_emb, cache=kv)

    def _trunk(self, input_ids, key_mask, position_ids, state: CacheState | None, want_traces: bool,
               keep_stats: bool):
        """Embeds -> prelude -> middle (x1 or x2, DCA, gate) -> coda -> (pre-norm hidden, traces).
        With `state`, input_ids are only the new tokens."""
        cfg = self.cfg
        model = self.hf.model
        x = model.embed_tokens(input_ids)
        q_len = x.shape[1]
        k_len = q_len + (state.seen if state is not None else 0)
        mask = _additive_mask(key_mask, q_len, k_len, x.dtype, x.device)
        pos_emb = model.rotary_emb(x, position_ids)
        use_ckpt = self._grad_ckpt and self.training and torch.is_grad_enabled() and state is None
        kvs = state.kvs if state is not None else None
        n_calls = 0
        middle_set = set(self.middle_idx)

        def run(li, h):
            nonlocal n_calls
            kv = kvs[n_calls] if kvs is not None else None
            n_calls += 1
            # skip where no graph is built
            if use_ckpt and (h.requires_grad or (cfg.lora and li in middle_set)):
                return checkpoint(lambda t: self._call_layer(li, t, mask, pos_emb, None), h, use_reentrant=False)
            return self._call_layer(li, h, mask, pos_emb, kv)

        for li in self.prelude_idx:
            x = run(li, x)

        history = [x] if cfg.dca else None
        dca_traces = [] if (cfg.dca and want_traces) else None
        dca_abs = [] if (cfg.dca and keep_stats) else None
        h1 = None
        for p in range(cfg.passes):
            for i, li in enumerate(self.middle_idx):
                if cfg.dca:
                    mods = self.dca[f"pass{p + 1}"]
                    mixer = mods[str(i)] if str(i) in mods else None
                    a = None
                    if mixer is None:
                        x = run(li, x)          # no earlier history: mix == s_m
                    elif use_ckpt:
                        n_calls += 1

                        def step(*hist, _mixer=mixer, _li=li):
                            mix, a_ = _mixer(list(hist))
                            return self._call_layer(_li, mix, mask, pos_emb, None), a_

                        x, a = checkpoint(step, *history, use_reentrant=False)
                    else:
                        mix, a = mixer(history)
                        # HF layers return the full stream, so this is mix + Layer(mix).
                        x = run(li, mix)
                    history.append(x)
                    if dca_abs is not None and a is not None:
                        dca_abs.append(a.detach().abs().mean())
                    if dca_traces is not None:
                        w = a.detach() if a is not None else x.new_zeros((*x.shape[:2], 0))
                        dca_traces.append({"pass": p + 1, "layer": li, "weights": w.float().cpu()})
                else:
                    x = run(li, x)
            if p == 0:
                h1 = x

        g = None
        if cfg.loop and cfg.gate:
            g = self.gate(h1)
            x = DampGate.blend(h1, x, g)   # x was h2

        for li in self.coda_idx:
            x = run(li, x)

        if keep_stats:
            self._last = {"gate": g.detach() if g is not None else None, "dca_abs": dca_abs}
        traces = None
        if want_traces:
            traces = {
                "layer_passes": n_calls,
                "gate": g.detach().float().cpu() if g is not None else None,
                "dca": dca_traces,
            }
        return x, traces

    def _head(self, hidden):
        return self.hf.lm_head(self.hf.model.norm(hidden))

    @staticmethod
    def _positions(key_mask, seq_len: int, device):
        if key_mask is None:
            return torch.arange(seq_len, device=device)[None, :]
        # count real tokens only, so left padding doesn't shift positions
        return (key_mask.long().cumsum(-1) - 1).clamp_(min=0)

    def _prep_mask(self, attention_mask, input_ids):
        if attention_mask is None:
            return None
        km = attention_mask.to(device=input_ids.device).bool()
        return None if bool(km.all()) else km

    def forward(self, input_ids, labels=None, return_traces: bool = False, attention_mask=None,
                return_logits: bool = True, loss_chunk: int = 256):
        """Labels are shifted inside. `return_logits=False` computes the loss in checkpointed
        chunks to save memory and leaves `.logits` None."""
        input_ids = input_ids.to(self.device)
        key_mask = self._prep_mask(attention_mask, input_ids)
        pos = self._positions(key_mask, input_ids.shape[1], input_ids.device)
        hidden, traces = self._trunk(input_ids, key_mask, pos, None, return_traces, keep_stats=True)

        logits, loss = None, None
        if return_logits:
            logits = self._head(hidden)
            if labels is not None:
                labels = labels.to(logits.device)
                loss = F.cross_entropy(
                    logits[:, :-1].reshape(-1, logits.shape[-1]).float(),
                    labels[:, 1:].reshape(-1),
                    ignore_index=-100,
                )
        elif labels is not None:
            loss = self._chunked_loss(hidden, labels.to(hidden.device), loss_chunk)
        return ModelOutput(logits=logits, loss=loss, traces=traces)

    def _chunked_loss(self, hidden, labels, chunk: int):
        tgt = labels[:, 1:]
        n_valid = (tgt != -100).sum().clamp(min=1)
        use_ckpt = torch.is_grad_enabled() and hidden.requires_grad

        def ce_sum(h, t):
            lg = self._head(h)
            return F.cross_entropy(lg.reshape(-1, lg.shape[-1]).float(), t.reshape(-1),
                                   ignore_index=-100, reduction="sum")

        total = hidden.new_zeros((), dtype=torch.float32)
        for s in range(0, tgt.shape[1], chunk):
            h, t = hidden[:, s : s + chunk], tgt[:, s : s + chunk]
            if h.shape[1] > t.shape[1]:
                h = h[:, : t.shape[1]]
            if use_ckpt:
                total = total + checkpoint(ce_sum, h, t, use_reentrant=False)
            else:
                total = total + ce_sum(h, t)
        return total / n_valid

    # ------------------------------------------------------------------ incremental decoding

    def new_cache_state(self) -> CacheState:
        return CacheState(self.layer_passes_per_token)

    def forward_cached(self, input_ids, state: CacheState, attention_mask=None, last_only: bool = False):
        """New tokens [B, Q] on top of `state` -> logits [B, Q, V] ([B, V] with `last_only`).
        `attention_mask` covers the new tokens only."""
        input_ids = input_ids.to(self.device)
        bsz, q_len = input_ids.shape
        dev = input_ids.device
        new_mask = None if attention_mask is None else attention_mask.to(dev).bool()
        if new_mask is not None and bool(new_mask.all()):
            new_mask = None
        if state.next_pos is None:
            state.next_pos = torch.zeros(bsz, dtype=torch.long, device=dev)
        if new_mask is None and state.key_mask is None:
            key_mask = None
            pos = state.next_pos[:, None] + torch.arange(q_len, device=dev)[None, :]
            state.next_pos = state.next_pos + q_len
        else:
            old = state.key_mask
            if old is None:
                old = torch.ones(bsz, state.seen, dtype=torch.bool, device=dev)
            nm = new_mask if new_mask is not None else torch.ones(bsz, q_len, dtype=torch.bool, device=dev)
            key_mask = torch.cat((old, nm), dim=1)
            pos = (state.next_pos[:, None] + nm.long().cumsum(-1) - 1).clamp_(min=0)
            state.next_pos = state.next_pos + nm.long().sum(-1)
            state.key_mask = key_mask
        hidden, _ = self._trunk(input_ids, key_mask, pos, state, False, keep_stats=False)
        state.seen += q_len
        if last_only:
            return self._head(hidden[:, -1:])[:, 0]
        return self._head(hidden)

    @torch.inference_mode()
    def generate_ids(self, input_ids, attention_mask=None, max_new_tokens: int = 256,
                     stop: list[str] | None = None, ignore_eos: bool = False) -> list[list[int]]:
        """Greedy, KV-cached. Returns new token ids per row, EOS excluded. A row also stops once
        its text contains a stop string; `generate_batch` cuts the text."""
        input_ids = input_ids.to(self.device)
        bsz = input_ids.shape[0]
        eos = self.tokenizer.eos_token_id
        stop = [s for s in (stop or []) if s]
        state = self.new_cache_state()
        logits = self.forward_cached(input_ids, state, attention_mask=attention_mask, last_only=True)
        out: list[list[int]] = [[] for _ in range(bsz)]
        done = [False] * bsz
        ones = None if state.key_mask is None else torch.ones(bsz, 1, dtype=torch.bool, device=input_ids.device)
        for step in range(max_new_tokens):
            nxt = logits.float().argmax(-1)
            ids = nxt.tolist()
            for b in range(bsz):
                if done[b]:
                    continue
                if ids[b] == eos and not ignore_eos:
                    done[b] = True
                    continue
                out[b].append(ids[b])
                if stop:
                    text = self.tokenizer.decode(out[b], skip_special_tokens=True)
                    if any(s in text for s in stop):
                        done[b] = True
            if all(done) or step == max_new_tokens - 1:
                break
            logits = self.forward_cached(nxt[:, None], state, attention_mask=ones, last_only=True)
        return out

    def generate_batch(self, prompts: list[str], max_new_tokens: int, stop: list[str] | None = None,
                       ignore_eos: bool = False) -> list[str]:
        """Greedy; new text per prompt, cut before the first stop string. `ignore_eos` is for
        speed runs: exactly `max_new_tokens` steps."""
        if len(prompts) == 0:
            return []
        enc = self.tokenizer(list(prompts), return_tensors="pt", padding=True)
        ids = self.generate_ids(enc["input_ids"], enc["attention_mask"], max_new_tokens, stop, ignore_eos)
        texts = []
        for row in ids:
            text = self.tokenizer.decode(row, skip_special_tokens=True)
            cut = min((i for i in (text.find(s) for s in (stop or []) if s) if i >= 0), default=-1)
            texts.append(text[:cut] if cut >= 0 else text)
        return texts

    # ------------------------------------------------------------------ logging

    @torch.no_grad()
    def stats(self) -> dict[str, float]:
        """Logging floats from the last `forward`. Empty for A / B / A_naive_loop."""
        out: dict[str, float] = {}
        if self.gate is not None:
            out["alpha"] = float(self.gate.alpha)
            out["gate_w_norm"] = float(self.gate.w.norm())
            out["gate_b"] = float(self.gate.b)
            g = self._last.get("gate")
            if g is not None:
                g = g.float().flatten()
                if g.numel() > 1_000_000:
                    g = g[:: g.numel() // 1_000_000 + 1]
                qs = torch.quantile(g, torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=g.device))
                out["gate_mean"] = float(g.mean())
                for name, v in zip(("p5", "p25", "p50", "p75", "p95"), qs.tolist()):
                    out[f"gate_{name}"] = float(v)
        if self.dca is not None:
            tot_u, tot_c = 0.0, 0.0
            for pname, mods in self.dca.items():
                u2 = sum(float(m.u.pow(2).sum()) for m in mods.values())
                c2 = sum(float(m.c.pow(2).sum()) for m in mods.values())
                out[f"dca_{pname}_u_norm"] = u2 ** 0.5
                out[f"dca_{pname}_c_norm"] = c2 ** 0.5
                tot_u += u2
                tot_c += c2
            out["dca_u_norm"] = tot_u ** 0.5
            out["dca_c_norm"] = tot_c ** 0.5
            absw = self._last.get("dca_abs")
            if absw:
                out["dca_abs_weight_mean"] = float(torch.stack(absw).mean())
        return out


def build_model(config_id: str, seed: int, model_id: str | None = None, device: str = "cuda",
                quant_bits: int | None = None, dtype: torch.dtype = torch.bfloat16) -> LoopDCAModel:
    """`seed` seeds LoRA-A. Caller holds `lab.common.gpu_lock()` when on CUDA."""
    cfg = get_config(config_id)
    if quant_bits not in (None, 4, 8):
        raise ValueError(f"quant_bits must be None, 8 or 4, got {quant_bits!r}")
    model_id = model_id or common.MODEL_ID

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # use_kernels=False: Hub kernels need triton to train (none on Windows), and we want the
    # same plain PyTorch layers in training and eval.
    hf = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype, attn_implementation="sdpa",
                                              use_kernels=False)
    hf.to(device)
    hf.eval()
    model = LoopDCAModel(hf, tokenizer, cfg, seed, model_id)
    model.eval()
    if quant_bits is not None:
        try:
            from lab.quant.quantize import quantize_model_
        except ImportError as e:
            raise NotImplementedError("quantization needs lab.quant.quantize.quantize_model_") from e
        quantize_model_(model, quant_bits)
    return model
