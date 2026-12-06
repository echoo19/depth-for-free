"""Private development adapter around the plain Hugging Face model.

Only used while lab/model is not READY (and by tests that want an independent reference for
config A). It exposes the subset of the LoopDCAModel interface that lab.eval needs:
`tokenizer`, `generate_batch`, `forward`, `config_id`, `seed`, `layer_passes_per_token`,
`added_param_count`. Results reported for the experiment always go through `build_model`.
"""
from __future__ import annotations

from types import SimpleNamespace

import lab.common as common  # noqa: F401  (must be first: pins the HF cache)

import torch


class HFAdapter(torch.nn.Module):
    config_id = "A"
    seed = 0

    def __init__(self, model_id: str | None = None, device: str = "cuda"):
        super().__init__()
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.model_id = model_id or common.MODEL_ID
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_id)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.hf = AutoModelForCausalLM.from_pretrained(self.model_id, dtype=torch.bfloat16).to(device)
        self.hf.eval()
        self.device = torch.device(device)
        self.layer_passes_per_token = self.hf.config.num_hidden_layers

    def added_param_count(self) -> int:
        return 0

    @torch.no_grad()
    def forward(self, input_ids, labels=None, return_traces=False, attention_mask=None):
        out = self.hf(input_ids=input_ids.to(self.device),
                      attention_mask=None if attention_mask is None else attention_mask.to(self.device),
                      labels=None if labels is None else labels.to(self.device))
        return SimpleNamespace(logits=out.logits, loss=out.loss, traces=None)

    @torch.no_grad()
    def generate_batch(self, prompts, max_new_tokens, stop=None, ignore_eos=False):
        if not prompts:
            return []
        stop = [s for s in (stop or []) if s]
        enc = self.tokenizer(list(prompts), return_tensors="pt", padding=True).to(self.device)
        kwargs = dict(max_new_tokens=max_new_tokens, do_sample=False, num_beams=1,
                      pad_token_id=self.tokenizer.pad_token_id, use_cache=True)
        if ignore_eos:
            kwargs.update(min_new_tokens=max_new_tokens, eos_token_id=None)
        elif stop:
            kwargs.update(stop_strings=stop, tokenizer=self.tokenizer)
        ids = self.hf.generate(**enc, **kwargs)
        new = ids[:, enc["input_ids"].shape[1]:]
        texts = []
        for row in new:
            text = self.tokenizer.decode(row, skip_special_tokens=True)
            cut = min((i for i in (text.find(s) for s in stop) if i >= 0), default=-1)
            texts.append(text[:cut] if cut >= 0 else text)
        return texts
