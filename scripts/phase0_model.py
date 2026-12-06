"""Phase 0: download the primary base model into the project-local HF cache and verify it."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf"))

from huggingface_hub import model_info, snapshot_download  # noqa: E402

out = {}
for mid in sys.argv[1:] or ["Qwen/Qwen2.5-Coder-1.5B"]:
    info = model_info(mid)
    path = snapshot_download(mid, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.md", "LICENSE*"])
    cfg = json.loads((Path(path) / "config.json").read_text())
    card = info.card_data.to_dict() if info.card_data else {}
    out[mid] = {
        "sha": info.sha,
        "license": card.get("license"),
        "num_hidden_layers": cfg.get("num_hidden_layers"),
        "hidden_size": cfg.get("hidden_size"),
        "num_attention_heads": cfg.get("num_attention_heads"),
        "vocab_size": cfg.get("vocab_size"),
        "torch_dtype": cfg.get("torch_dtype") or cfg.get("dtype"),
        "path": path,
        "gb": round(sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file()) / 1e9, 2),
    }
print(json.dumps(out, indent=2))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "model_verification.json").write_text(json.dumps(out, indent=2))
