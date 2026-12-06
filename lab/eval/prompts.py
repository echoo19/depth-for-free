"""Every piece of text the evaluated model sees, and the stop rule. Frozen by hash in Phase 3.

`prompts_hash()` is the sha256 of this file; it is stored in every eval JSON so results made
with different prompts can never be mixed silently. Keep this file free of anything that is
not prompt text, a prompt builder, or the stop rule.

The model is a BASE (non-instruct) code model, so every prompt is plain Python source that the
model continues. No chat template, no instructions outside comments and docstrings.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

# --------------------------------------------------------------------------------------------
# Generation settings and stop rule (SPEC 8.2)
# --------------------------------------------------------------------------------------------
MAX_NEW_TOKENS = 384

# Generation batch size for both modes. In bf16, batched greedy output can differ from batch-1
# output at near-tied logits, so this is ONE constant used for every config and recorded in
# every eval JSON ("batch_size"). Do not change it between models.
EVAL_BATCH_SIZE = 8

# Every prompt ends inside a function (after its docstring), so the completion starts in the
# function body. The completion ends at the first TOP-LEVEL `def`, `class`, `if __name__` or
# `print(`, i.e. one of these at the start of a line (column 0). Nested/indented ones are kept.
STOP_SEQUENCES = ["\ndef ", "\nclass ", "\nif __name__", "\nprint("]

# Indentation of a function body in every prompt (HumanEval and our MBPP prompts use 4 spaces).
# Used by generate.fix_first_line_indent when the model drops the first line's indentation.
BODY_INDENT = "    "

# Mode 2 (SPEC 8.3)
MAX_REPAIR_ROUNDS = 3
ERROR_CHARS = 400
# Extra stop string for REPAIR generations only: after the new function body the model tends to
# continue the pattern of the repair template with another "# Attempt N" comment block (comments
# only, so harmless to the program, but it burns the rest of the 384 tokens).
REPAIR_STOP = "\n# Attempt"

DQ3 = '"' * 3
SQ3 = "'" * 3

# --------------------------------------------------------------------------------------------
# Mode 1 prompts
# --------------------------------------------------------------------------------------------


def humaneval_prompt(native_prompt: str) -> str:
    """HumanEval: the dataset's native prompt, unchanged (imports, signature, docstring)."""
    return native_prompt


def _indent(text: str) -> str:
    return "\n".join(("    " + ln).rstrip() for ln in text.strip().split("\n"))


def mbpp_prompt(signature: str, text: str, first_assert: str) -> str:
    r'''MBPP: a function-completion prompt of this exact shape (4-space indent):

        def name(args):
            """
            <task text>
            Example:
            <first assert>
            """

    `signature` is the `def name(args):` line recovered from the reference solution's entry
    point (name and parameter list only; the reference body is never shown). The docstring
    holds the task text and the first assert, which is the task's one visible test.
    A raw docstring (r prefix) is used when the content contains a backslash, and the quotes
    switch to triple single quotes if the content itself contains triple double quotes, so the
    prompt is always valid Python.
    '''
    content = _indent(text) + "\n    Example:\n" + _indent(first_assert)
    q = SQ3 if DQ3 in content else DQ3
    r = "r" if "\\" in content else ""
    return f"{signature.rstrip()}\n    {r}{q}\n{content}\n    {q}\n"


# --------------------------------------------------------------------------------------------
# Mode 2 repair prompt (ONE template; finalised by the lead in Phase 3 on mbpp_dev, then frozen)
# --------------------------------------------------------------------------------------------
# Fields:
#   {n}, {m}   number of the failed attempt and of the next one (m = n + 1)
#   {tests_plain}  the visible test snippet(s) that were run
#   {error_plain}  the sandbox error output, last ERROR_CHARS characters
#   {attempt_commented}  the previous full attempt (task prompt + the model's completion), every
#              line prefixed with "# ", so the only live code is the task prompt at the end
#   {prompt}   the task prompt again; the model continues from here with a new function body
# Each round shows only the latest failed attempt.
#
# Selection on mbpp_dev with baseline A (163 tasks, 56 fail their visible test after attempt 1;
# full 3-round agent loop; scripts/tune_repair.py, outputs in results/dev_eval/repair_tuning/):
#   v0 Phase 1 draft ("# ===== Attempt n (INCORRECT)" comment blocks)      100/163, repaired 5
#   v1 v0 + a first body-line comment naming the error                       99/163, repaired 4
#   v2 docstring header with test + error, commented attempt (this one)     105/163, repaired 10
#   v3 commented attempt first, then "The code above is wrong ..."          103/163, repaired 8
# Mode 1 on the same set is 95/163. The differences between templates are a handful of tasks.
REPAIR_TEMPLATE = '''"""
Attempt {n} below is WRONG. It fails this test:

{tests_plain}

Error:

{error_plain}
"""
{attempt_commented}


# Attempt {m}: rewritten from scratch with a different approach, and it passes the test.
{prompt}'''


def _comment(text: str) -> str:
    lines = text.strip("\n").split("\n")
    return "\n".join(("# " + ln).rstrip() for ln in lines)


def truncate_error(stderr: str, limit: int = ERROR_CHARS) -> str:
    """Keep the END of the error output (the exception line is last), at most `limit` chars."""
    stderr = stderr.strip()
    if len(stderr) > limit:
        stderr = stderr[-limit:]
    return stderr


def repair_prompt(task_prompt: str, completion: str, tests: str, error: str, round_index: int) -> str:
    """Build the repair prompt for repair round `round_index` (1-based)."""
    err = truncate_error(error) or "the test failed"
    return REPAIR_TEMPLATE.format(
        n=round_index,
        m=round_index + 1,
        tests_plain=tests.replace(DQ3, SQ3),
        error_plain=err.replace(DQ3, SQ3),
        attempt_commented=_comment((task_prompt + completion).rstrip()),
        prompt=task_prompt,
    )


def prompts_hash() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
