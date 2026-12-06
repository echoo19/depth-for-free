import lab.common
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(lab.common.MODEL_ID)
p = 'def f(x):\n    """\n    Doc.\n    """\n'
for s in [p, p + "    return x\n", p + "    if x:\n        return 1\n"]:
    ids = tok(s)["input_ids"]
    print([tok.decode([i]) for i in ids][-8:])
