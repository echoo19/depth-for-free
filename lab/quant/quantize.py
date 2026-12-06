"""Weight quantization of the frozen base linears in all decoder layers.

    info = quantize_model_(model, bits)        # bits 8 or 4, in place

Embeddings, lm_head, norms, biases, LoRA and the new modules are left alone.

Backends (LAB_QUANT_BACKEND, default "auto"):
    bnb   bitsandbytes 8-bit / nf4 modules swapped in (CUDA only, real memory savings)
    rtn   per-channel symmetric round-to-nearest, stored de-quantized in bf16
          (memory savings simulated)
    auto  bnb if its self-tests pass, else rtn for the whole model; never mixed

RTN, per row of W[out, in]:
    qmax  = 2**(bits-1) - 1
    scale = max(|w_row|) / qmax
    w_hat = clamp(round(w / scale), -qmax, qmax) * scale     # |w - w_hat| <= scale / 2
"""
from __future__ import annotations

import os
from typing import Iterator

import torch
import torch.nn as nn

SUPPORTED_BITS = (8, 4)


# --------------------------------------------------------------------------- RTN core

def rtn_quantize_tensor(
    w: torch.Tensor, bits: int, group_size: int | None = None
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """w [out, in] -> (w_hat float32, q int8 [out, in], scale [out, n_groups])."""
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")
    if w.dim() != 2:
        raise ValueError("expected a 2-D weight [out_features, in_features]")
    qmax = 2 ** (bits - 1) - 1
    w32 = w.detach().to(torch.float32)
    out_f, in_f = w32.shape
    if group_size is None or group_size >= in_f:
        group_size = in_f
    n_groups = -(-in_f // group_size)
    pad = n_groups * group_size - in_f
    wp = torch.nn.functional.pad(w32, (0, pad)) if pad else w32
    g = wp.reshape(out_f, n_groups, group_size)
    absmax = g.abs().amax(dim=-1, keepdim=True)
    scale = absmax / qmax
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))   # all-zero rows stay zero
    q = torch.clamp(torch.round(g / safe), -qmax, qmax)
    w_hat = (q * safe).reshape(out_f, -1)[:, :in_f].contiguous()
    w_hat = torch.where(torch.isfinite(w_hat), w_hat, w32)          # never write NaN/inf
    q = q.reshape(out_f, -1)[:, :in_f].to(torch.int8).contiguous()
    return w_hat, q, scale.squeeze(-1)


@torch.no_grad()
def quantize_linear_(linear: nn.Linear, bits: int, group_size: int | None = None) -> dict:
    """RTN in place, stored de-quantized in the original dtype."""
    w = linear.weight
    w_hat, _, scale = rtn_quantize_tensor(w.data, bits, group_size)
    err = (w_hat - w.data.to(torch.float32)).abs()
    w.data.copy_(w_hat.to(dtype=w.dtype, device=w.device))
    return {
        "max_abs_err": float(err.max()) if err.numel() else 0.0,
        "mean_abs_err": float(err.mean()) if err.numel() else 0.0,
        "max_scale": float(scale.max()) if scale.numel() else 0.0,
        "numel": int(w.numel()),
    }


# --------------------------------------------------------------------------- targets

def _hf_of(model: nn.Module) -> nn.Module:
    return getattr(model, "hf", model)


def find_decoder_layers(hf: nn.Module) -> tuple[str, nn.ModuleList]:
    """(path, layers): the usual attribute paths, else the longest nn.ModuleList."""
    for path in ("model.layers", "transformer.h", "model.decoder.layers", "layers", "h"):
        obj = hf
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, nn.ModuleList) and len(obj) > 0:
            return path, obj
    best: tuple[str, nn.ModuleList] | None = None
    for name, mod in hf.named_modules():
        if isinstance(mod, nn.ModuleList) and (best is None or len(mod) > len(best[1])):
            best = (name, mod)
    if best is None:
        raise ValueError("could not find the transformer layer stack (no nn.ModuleList)")
    return best


def iter_target_linears(model: nn.Module) -> Iterator[tuple[str, nn.Module, str, nn.Linear]]:
    """Yield (name, parent, attr, linear) for frozen non-LoRA linears in the decoder layers."""
    hf = _hf_of(model)
    prefix, layers = find_decoder_layers(hf)
    seen: set[int] = set()
    for parent_name, parent in layers.named_modules():
        for attr, child in parent.named_children():
            if not _is_plain_linear(child):
                continue
            qual = ".".join(p for p in (prefix, parent_name, attr) if p)
            if "lora" in qual.lower():
                continue
            if child.weight.requires_grad:
                continue
            if id(child) in seen:       # shared module: quantize once
                continue
            seen.add(id(child))
            yield qual, parent, attr, child


def _is_plain_linear(m: nn.Module) -> bool:
    """nn.Linear or subclass, but not an already-quantized bnb module."""
    if not isinstance(m, nn.Linear):
        return False
    return not type(m).__module__.startswith("bitsandbytes")


# --------------------------------------------------------------------------- bitsandbytes

def _make_bnb_linear(old: nn.Linear, bits: int, compute_dtype: torch.dtype) -> nn.Module:
    import bitsandbytes as bnb

    has_bias = old.bias is not None
    if bits == 8:
        new = bnb.nn.Linear8bitLt(old.in_features, old.out_features, bias=has_bias,
                                  has_fp16_weights=False, threshold=6.0)
    else:
        new = bnb.nn.Linear4bit(old.in_features, old.out_features, bias=has_bias,
                                compute_dtype=compute_dtype, quant_type="nf4",
                                compress_statistics=False)
    sd = {"weight": old.weight.data.detach().to("cpu", torch.float32)}
    if has_bias:
        sd["bias"] = old.bias.data.detach().to("cpu", torch.float32)
    new.load_state_dict(sd, strict=False)
    new.requires_grad_(False)
    return new.to(old.weight.device)      # moving to CUDA performs the quantization


@torch.no_grad()
def bnb_self_test(bits: int, device: torch.device | str, dtype: torch.dtype = torch.bfloat16,
                  tol: float | None = None) -> tuple[bool, str]:
    """Does a bnb linear run here and stay close to full precision? Returns (ok, message)."""
    device = torch.device(device)
    if device.type != "cuda":
        return False, "bitsandbytes needs CUDA"
    try:
        g = torch.Generator().manual_seed(0)
        ref = nn.Linear(64, 48, bias=True)
        ref.weight.data = torch.randn(48, 64, generator=g) * 0.05
        ref.bias.data = torch.randn(48, generator=g) * 0.01
        ref = ref.to(device=device, dtype=dtype)
        x = torch.randn(2, 5, 64, generator=g).to(device=device, dtype=dtype)
        want = ref(x).float()
        qlin = _make_bnb_linear(ref, bits, dtype)
        got = qlin(x)
        if got.shape != want.shape:
            return False, f"shape mismatch {tuple(got.shape)}"
        got = got.float()
        if not torch.isfinite(got).all():
            return False, "non-finite output"
        rel = float((got - want).norm() / want.norm().clamp_min(1e-8))
        limit = tol if tol is not None else (0.05 if bits == 8 else 0.25)
        if rel > limit:
            return False, f"relative error {rel:.3f} above {limit}"
        return True, f"ok (relative output error {rel:.4f})"
    except Exception as e:  # noqa: BLE001 - any failure means "does not work here"
        return False, f"{type(e).__name__}: {e}"


# --------------------------------------------------------------------------- entry point

BACKENDS = ("auto", "bnb", "rtn")
DEFAULT_BACKEND = "auto"
BACKEND_ENV = "LAB_QUANT_BACKEND"
SELF_TEST_TEXT = "def add(a, b):\n    return a + b\n"


def resolve_backend(backend: str | None) -> str:
    """Argument, else LAB_QUANT_BACKEND, else "auto"."""
    if backend is None:
        backend = os.environ.get(BACKEND_ENV, "").strip().lower() or DEFAULT_BACKEND
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    return backend


def _trainable_names(model: nn.Module) -> list[str]:
    return [n for n, p in model.named_parameters() if p.requires_grad]


def _self_test_ids(model: nn.Module):
    """Token ids for the model self-test, or None for plain test stand-ins."""
    tok = getattr(model, "tokenizer", None)
    if tok is None or not hasattr(model, "hf"):
        return None
    try:
        ids = tok(SELF_TEST_TEXT, add_special_tokens=False)["input_ids"]
    except Exception:  # noqa: BLE001
        return None
    return torch.tensor([list(ids)], dtype=torch.long) if len(ids) else None


def _logits(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    out = model.forward(ids)
    return getattr(out, "logits", out).detach().float().cpu()


def model_self_test(model: nn.Module, ids, ref_logits) -> tuple[bool, str, dict]:
    """One forward after the swap; fails on error, shape change or non-finite logits.
    Agreement with the reference is only recorded (4-bit is expected to move logits)."""
    if ids is None:
        return True, "skipped (model has no tokenizer/forward to test with)", {}
    try:
        got = _logits(model, ids)
    except Exception as e:  # noqa: BLE001
        return False, f"forward failed after the swap: {type(e).__name__}: {e}", {}
    if not torch.isfinite(got).all():
        return False, "non-finite logits after the swap", {}
    stats: dict = {}
    if ref_logits is not None:
        if got.shape != ref_logits.shape:
            return False, f"logit shape changed {tuple(ref_logits.shape)} -> {tuple(got.shape)}", {}
        stats = {"logit_max_abs_diff": float((got - ref_logits).abs().max()),
                 "top1_agreement": float((got.argmax(-1) == ref_logits.argmax(-1)).float().mean()),
                 "n_positions": int(got.shape[-2])}
    return True, "ok", stats


def _swap_bnb(targets, bits: int, dtype: torch.dtype) -> list:
    """Swap every target for a bnb module; returns the undo list. All or nothing."""
    undo: list = []
    try:
        for _qual, parent, attr, lin in targets:
            new = _make_bnb_linear(lin, bits, dtype)
            setattr(parent, attr, new)
            undo.append((parent, attr, lin))
    except Exception:
        _restore(undo)
        raise
    return undo


def _restore(undo: list) -> None:
    for parent, attr, old in undo:
        setattr(parent, attr, old)
    undo.clear()


@torch.no_grad()
def quantize_model_(model: nn.Module, bits: int, backend: str | None = None,
                    group_size: int | None = None) -> dict:
    """Quantize a built LoopDCAModel in place; returns the info dict, also `model.quant_info`.

    bnb counts as working only if the swap succeeds, trainable names are unchanged (so a
    trained trainable.pt still loads) and the forward gives finite logits.
    """
    if bits not in SUPPORTED_BITS:
        raise ValueError(f"bits must be one of {SUPPORTED_BITS}, got {bits!r}")
    backend = resolve_backend(backend)
    if getattr(model, "quant_info", None):
        raise RuntimeError(f"model is already quantized: {model.quant_info}")
    targets = list(iter_target_linears(model))
    if not targets:
        raise RuntimeError("found no base nn.Linear modules to quantize")
    device = targets[0][3].weight.device
    dtype = targets[0][3].weight.dtype
    names_before = _trainable_names(model)

    info: dict = {
        "bits": int(bits),
        "backend": None,
        "simulated_memory": None,
        "requested_backend": backend,
        "fallback": False,
        "scope": "base nn.Linear weights in all transformer layers; embeddings, lm_head, "
                 "norms, biases, LoRA and new modules untouched",
        "group_size": group_size,
        "bnb_message": "",
        "n_modules": len(targets),
        "n_params": int(sum(t[3].weight.numel() for t in targets)),
        "modules": [t[0] for t in targets],
        "self_test": {},
    }

    ids = ref = None
    try:                                               # full-precision reference logits
        ids = _self_test_ids(model)
        if ids is not None:
            ref = _logits(model, ids)
    except Exception:  # noqa: BLE001 - the reference is a diagnostic, never a reason to stop
        ids = ref = None
    if backend in ("bnb", "auto"):
        ok, msg = bnb_self_test(bits, device, dtype if dtype.is_floating_point else torch.bfloat16)
        odd = [q for q, _p, _a, lin in targets if type(lin) is not nn.Linear]
        if ok and odd:
            # swapping an nn.Linear subclass (e.g. a LoRA layer) would drop it; rtn only rewrites .weight
            ok, msg = False, (f"{len(odd)} target(s) are nn.Linear subclasses (e.g. {odd[0]}) "
                              "that cannot be swapped for bitsandbytes modules")
        undo: list = []
        if ok:
            try:
                undo = _swap_bnb(targets, bits, dtype)
                names_after = _trainable_names(model)
                if names_after != names_before:
                    ok, msg = False, "trainable parameter names changed after the swap"
                else:
                    ok, test_msg, stats = model_self_test(model, ids, ref)
                    if ok:
                        info["self_test"] = {"message": test_msg, **stats}
                    else:
                        msg = test_msg
            except Exception as e:  # noqa: BLE001 - any failure means "does not work here"
                ok, msg = False, f"{type(e).__name__}: {e}"
            if not ok:
                _restore(undo)                         # whole model back to full precision
        info["bnb_message"] = msg
        if ok:
            info["backend"] = "bnb"
        else:
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if backend == "bnb":
                raise RuntimeError(f"bitsandbytes backend unavailable: {msg}")
            info["fallback"] = True
            print(f"[quantize] bitsandbytes not used ({msg}); falling back to round-to-nearest "
                  "for the whole model", flush=True)
        del undo

    if info["backend"] is None:
        max_err, sum_err = 0.0, 0.0
        for _qual, _parent, _attr, lin in targets:
            st = quantize_linear_(lin, bits, group_size)
            max_err = max(max_err, st["max_abs_err"])
            sum_err += st["mean_abs_err"] * st["numel"]
        info["backend"] = "rtn"
        info["max_abs_err"] = max_err
        info["mean_abs_err"] = sum_err / max(1, info["n_params"])
        if ids is not None:
            ok, test_msg, stats = model_self_test(model, ids, ref)
            info["self_test"] = {"message": test_msg, **stats}
    info["simulated_memory"] = info["backend"] == "rtn"
    if _trainable_names(model) != names_before:
        raise RuntimeError("quantization changed the set of trainable parameters")

    del targets
    if device.type == "cuda":
        torch.cuda.empty_cache()                       # the replaced bf16 linears are now free
    try:
        model.quant_info = info
    except Exception:  # noqa: BLE001
        pass
    return info


def quant_summary(model) -> dict:
    """Quant fields for eval files; all None if not quantized."""
    qi = getattr(model, "quant_info", None) or {}
    return {"quant_backend": qi.get("backend"), "quant_bits": qi.get("bits"),
            "simulated_memory": qi.get("simulated_memory")}
