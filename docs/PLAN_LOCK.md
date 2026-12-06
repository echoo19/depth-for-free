# PLAN_LOCK

Locked 2026-12-02, before any trained model was evaluated. Nothing below changes after this point;
any later change is a DEVIATIONS.md entry. Machine-readable copy: `../PLAN_LOCK.json`.

## Model

- `Qwen/Qwen2.5-Coder-1.5B` (base), revision `df3ce67c0e24480f20468b6ef2894622d69eb73b`, 28 layers,
  d_model 1536, Apache-2.0, loaded in bf16. The fallback (0.5B) is not needed: the probe shows the
  slowest config trains inside memory and time budget.
- Block split: prelude 0-8, middle 9-18, coda 19-27. Looped configs run 38 layer passes.

## Training budget

- Probe (`results/probe_E.json`, 40 optimizer steps, sequence length 1024, effective batch 16):
  model E trains at **4,064 tokens/s** at micro-batch 1 without gradient checkpointing (peak 6.4 GB).
- `TOKENS_PER_RUN = 51,200,000` (= 3,125 optimizer steps x 16 sequences x 1,024 tokens). At E's
  measured rate that is 3.50 GPU-hours. Every trained run (B, C, D, E; seeds 0 and 1) uses exactly
  this many tokens, the same seed-determined data order, and the same memory setting
  (micro-batch 1 x 16 accumulation, no gradient checkpointing).
- Corpus: `codeparrot/codeparrot-clean`, permissive licences only, 130.0M training tokens, so no
  window repeats within a run. Held-out: 1.35M tokens. See `data_cache/meta.json`.
- Optimiser and schedule exactly as SPEC section 7. Divergence rule automated in
  `scripts/run_train.py` (halve both learning rates for that model, rerun once, log it).

## Evaluation (frozen)

- Mode 1: greedy, 384 new tokens, stops `\ndef `, `\nclass `, `\nif __name__`, `\nprint(`;
  generation batch size 8 for every model. First-line indent fix applied to every completion.
- Mode 2: up to 3 repair rounds, visible tests only for feedback, error output cut to the last 400
  characters, each round shows only the latest failed attempt, extra stop `\n# Attempt` on repair
  generations.
- Suites: HumanEval 164 tasks (27 without a visible test: one attempt, still counted),
  MBPP sanitized test 257 tasks. Dev set: MBPP sanitized train + validation, 163 tasks.
- Metrics: perplexity on 64 held-out windows of 1,024 tokens; tokens/s at batch 1, greedy, exactly
  256 new tokens, 20 fixed prompts, 2 warmup prompts; peak VRAM during the speed run.

### Frozen files (sha256)

These are hashes of the files as they were on the machine that ran the experiment. In this repository `lab/eval/prompts.py` and `lab/eval/_sandbox_bootstrap.py` are byte-identical and still match. The other files had their comments shortened for publication; their code is unchanged.

| File | sha256 |
|---|---|
| `lab/eval/prompts.py` (all prompt text; stored in every eval JSON as `prompts_hash`) | `701b8d5bbd1beced87d6209b3a952be6bb19c5f96407ae4d76046f67e58d4f92` |
| `lab/eval/suites.py` | `c188baf6967b286b10e827b3eb742c2aac91435e407617f6da758e9d4a861751` |
| `lab/eval/generate.py` | `4da5982a0c3b0d10ac68e87f8a30ba4bc2c81c72b0104a4a2cada1083483b8f6` |
| `lab/eval/agent_loop.py` | `302010b3108ed1a0bb24753570b0a1534614ecfcde3f878b849c16212bd7b888` |
| `lab/eval/sandbox.py` | `e7e2484fccc81a51cfc1bb7cd19b0604c02174a546f4071da7ad01573057be87` |
| `lab/eval/_sandbox_bootstrap.py` | `8c8cebb6cafa41f205987e5ac45c161973d9444159a617d308e1454018e3f282` |
| `lab/model/wrapper.py` | `80464c737141f6e2f2fb82b45ced8869a02114d3255ae1dcaa6f3f4f6e84c7c9` |
| `lab/model/dca.py` | `5a415e9012936aba8caae4cd71b3698ce7bfd79398ac2d868115aba7487c4de1` |
| `lab/model/gate.py` | `3827d387c29b134c0d11c8b15f8e42b46b96192492d56c7493b8dd7674be7a9f` |
| `lab/model/lora.py` | `3abd6563f749f895abd4f72e78749507b0c41e2d489377e38cd08d9dd5b5f22e` |
| `lab/train/train.py` | `88ce786b9719664e3fb85a33cad914bcc4564cd52274e1bb0ba1af792c28d8cd` |
| `lab/data/loader.py` | `40ff3cc36f18b663248694922331ef9cb5d316e5eec4fdd5d262bdc29d104def` |

### Mode 1 prompts

- HumanEval: the dataset's native prompt, unchanged.
- MBPP: signature recovered from the reference solution's entry point (name and parameters only),
  then a docstring with the task text and the first assert:

```
def first_repeated_char(str1):
    """
    Write a python function to find the first repeated character in a given string.
    Example:
    assert first_repeated_char("abcabc") == "a"
    """
```

### Mode 2 repair prompt (`prompts.REPAIR_TEMPLATE`)

```
"""
Attempt {n} below is WRONG. It fails this test:

{tests_plain}

Error:

{error_plain}
"""
{attempt_commented}


# Attempt {m}: rewritten from scratch with a different approach, and it passes the test.
{prompt}
```

`{attempt_commented}` is the failed attempt (task prompt + completion) with every line commented
out; `{prompt}` is the task prompt again, which the model continues.

Chosen on the dev set only, with baseline A (163 tasks; Mode 1 = 95/163):

| Template | Dev solve rate | Repaired / failing after attempt 1 |
|---|---|---|
| v0 Phase 1 draft (comment blocks) | 100/163 | 5/56 |
| v1 v0 + error named in a first body comment | 99/163 | 4/56 |
| **v2 docstring header (frozen)** | **105/163** (106/163 with the final stop string) | 10/56 |
| v3 attempt first, then "the code above is wrong" | 103/163 | 8/56 |

The spread between templates is a handful of tasks; the choice is not strongly supported, it is
simply the best of four on dev. In all four, repair rounds 2 and 3 fixed almost nothing.

## Baseline A (acceptance test 8)

| Suite | Mode 1 pass@1 | Mode 2 solve rate | Mean attempts |
|---|---|---|---|
| HumanEval (164) | 40.9% (67) | 50.6% (83) | 2.13 |
| MBPP sanitized test (257) | 61.1% (157) | 66.9% (172) | 1.85 |

Held-out perplexity 2.754, 45.8 tokens/s, peak VRAM 2,962 MiB.

Published HumanEval pass@1 for Qwen2.5-Coder-1.5B base is 43.9 (Qwen2.5-Coder technical report,
quoted from memory - to be double-checked before publishing). Ours is 3.0 points lower (5 tasks).
Plausible sources of the gap: bf16 instead of full precision, a 384-token cap, our stop rule, and
batch-8 left-padded decoding. This counts as "within a few points". The published MBPP number
(69.2) is on the EvalPlus MBPP task set with a different prompt format and is not comparable to
MBPP sanitized test.

## Acceptance tests (all pass)

1. Wrapper A vs plain HF logits: max diff 0.0.
2. B, C, D, E vs A at init: max diff 0.0.
3. Gradients reach every LoRA and new parameter and nothing else (after perturbing zero-init values).
4. Layer passes: 28 for A, B, D; 38 for C, E, A_naive_loop.
5. Resume gives identical loss (B and E, six decimals).
6. Tiny overfit: B 1.52 to 1.21, C to 1.21, D to 0.28, E to 0.38 in 60 steps.
7. Sandbox kills an infinite loop and blocks writes outside its temp directory (47 sandbox tests).
8. Baseline A Mode 1 within a few points of published (above).

## GPU-hour estimate

| Item | Hours |
|---|---|
| Development, tests, prompt tuning, probes (estimated, mostly not queue-tracked) | 2.2 |
| Training, per seed: B 2.2, C 3.4, D 2.6, E 3.5 = 11.7; two seeds | 23.4 |
| Evaluation of 8 trained runs (about 0.3 each) + A (0.19 measured) + naive loop | 2.8 |
| Quantization: A and winner at 8 and 4 bit | 1.2 |
| Traces | 0.1 |
| **Total** | **about 30** of the 45 cap |

Margin covers one divergence rerun per model. Cut order if needed: seed 1, quantization, diagnostics.

## Run order

Seed 0: B, C, D, E (each evaluated right after training), then the naive-loop diagnostic, then
seed 1: B, C, D, E. Quantization and traces are queued after the winner is known.
Restart command after a reboot or crash: `.venv\Scripts\python.exe -m lab.queue start`

## Addendum (2026-12-02, after the independent fairness review, before any trained model was evaluated)

Written while the queue was paused during the first training run; no trained-model result existed.
Source: `REVIEW_FAIRNESS.md` (no blockers; five major items). The frozen files above are unchanged.

- **Freeze commit.** Local git commit `b81c417` holds the whole repo as locked (no remote).
- **Primary comparison, fixed in advance.** The headline claim is the **pooled Mode 2 solve rate
  (HumanEval + MBPP test, 421 tasks, mean over seeds) of each of C, D, E against B**. Three
  comparisons, so the primary intervals are Bonferroni-corrected (98.33% paired-bootstrap
  intervals). A difference is called real only if (a) that interval excludes zero and (b) the
  difference has the same sign in seed 0 and in seed 1 separately. The 95% per-suite, per-mode
  intervals that SPEC 8.6 asks for are still reported, labelled as secondary and uncorrected.
- **Noise floor.** B seed 0 vs B seed 1 (same paired bootstrap) is reported next to every
  comparison as the size of difference that training noise alone produces.
- **Divergence control.** If any model ends up trained at halved learning rates, a B run at the
  same halved rates is added (budget permitting, after seed 1 of the non-halved models) and that
  model is compared against it as well. Seeds trained at different learning rates are never
  averaged; they are reported separately.
- **Speed.** The tokens/s in each run's `metrics.json` is a single measurement and showed about
  19% run-to-run variation on baseline A. The reported speed will come from one Phase 5 job that
  measures all models back to back, interleaved, three repeats each, median reported.
- **Perplexity.** The exact-hash 1% split leaves near-duplicate files on both sides (the reviewer
  found 43% of sampled 48-token spans of the 64 perplexity windows verbatim in the training data).
  A second perplexity will be reported on held-out windows with no verbatim overlap with the
  training corpus (several hundred windows, with a paired interval). The original 64-window number
  stays in the table, labelled as overlapping.
