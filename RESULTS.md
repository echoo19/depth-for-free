# Loop x DCA Lab: results
Generated 2026-12-03T16:00:24-05:00 by `python -m lab.report.aggregate` from `results`. Runs present: 10 of 10. Status: **complete**.

| Model | HumanEval Mode 1 | HumanEval Mode 2 | HE attempts | MBPP Mode 1 | MBPP Mode 2 | MBPP attempts | Perplexity, clean held-out | Perplexity, overlapping (original 64 windows) | Tokens/s | Peak VRAM (MB) | Added params | Layer passes/token |
| :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| A Baseline | 40.9 | 50.6 | 2.13 | 61.1 | 66.9 | 1.85 | 2.610 | 2.754 | 60.5 | 2,962 | 0 | 28 |
| A naive loop (diagnostic) | 30.5 | – | – | 47.1 | – | – | 2.907 | 3.065 | 49.4 | 2,965 | 0 | 38 |
| B Control | **37.8** (37.8 / 37.8) | **46.0** (44.5 / 47.6) | **2.23** (2.24 / 2.22) | **58.9** (59.9 / 58.0) | **65.8** (66.1 / 65.4) | **1.90** (1.88 / 1.93) | **2.583** (2.583 / 2.583) | **2.699** (2.700 / 2.698) | **59.9** (59.8 / 60.0) | 3,000 | 6,594,560 | 28 |
| C Loop | **36.6** (38.4 / 34.8) | **44.2** (43.9 / 44.5) | **2.23** (2.20 / 2.26) | **57.6** (58.0 / 57.2) | **65.4** (65.4 / 65.4) | **1.95** (1.93 / 1.97) | **2.581** (2.581 / 2.580) | **2.696** (2.697 / 2.696) | **42.1** (42.3 / 41.8) | 3,003 | 6,596,098 | 38 |
| D DCA | **38.7** (37.8 / 39.6) | **43.6** (42.1 / 45.1) | **2.29** (2.33 / 2.25) | **56.6** (56.4 / 56.8) | **63.8** (63.8 / 63.8) | **2.00** (2.01 / 1.99) | **2.609** (2.608 / 2.609) | **2.726** (2.726 / 2.727) | **51.4** (52.7 / 50.1) | 3,000 | 6,663,725 | 28 |
| E Loop + DCA | **36.0** (34.8 / 37.2) | **43.9** (42.7 / 45.1) | **2.27** (2.29 / 2.25) | **56.0** (56.0 / 56.0) | **65.4** (65.0 / 65.8) | **1.97** (1.96 / 1.97) | **2.596** (2.596 / 2.596) | **2.718** (2.718 / 2.718) | **32.8** (32.5 / 33.0) | 3,004 | 6,888,128 | 38 |
| B Control at learning rates x0.5 | **38.7** (39.0 / 38.4) | **46.0** (46.3 / 45.7) | **2.23** (2.23 / 2.24) | **58.2** (59.5 / 56.8) | **65.4** (66.5 / 64.2) | **1.93** (1.88 / 1.97) | **2.583** (2.583 / 2.582) | **2.704** (2.704 / 2.703) | **58.7** (59.2 / 58.2) | 3,000 | 6,594,560 | 28 |

## How to read this

Every score is the **percentage of a suite's tasks** whose final answer passes the full hidden tests (HumanEval 164 tasks, MBPP sanitized test 257; "pooled" counts every task of both suites once). **Mode 2 (agent loop: up to 3 repair rounds using only the visible tests) is the headline number**; Mode 1 is single-shot pass@1. A cell with two seeds shows the **mean over seeds** and then each seed in brackets (seed 0 / seed 1). Error bars in plots 1 and 2 are the **minimum and maximum over seeds**, not confidence intervals. **The one planned comparison is pooled Mode 2 of C, D and E against the control B**: its intervals are paired-bootstrap intervals over tasks (10,000 resamples) widened for three comparisons (98.33%), and a difference is called real only if that interval excludes zero and the difference has the same sign in each seed alone. All other intervals are 95%, uncorrected and secondary. Bootstrap intervals measure task-sampling uncertainty only; the noise-floor rows (seed 1 minus seed 0 of one model) show what training noise alone does. **A is evaluated once** (seed 0): it has no trained parameters and decoding is greedy, so a second seed would reproduce the same numbers (DEVIATIONS item 27). **Tokens/s of the trained models (B, C, D, E) includes the cost of un-merged LoRA** (DEVIATIONS item 12): B has A's architecture and is still slower than A, so compare the speed of C, D and E with B, not with A. Equal training tokens is not equal compute: C and E run 38 layer passes per token instead of 28. Peak VRAM is measured during the batch-1 speed run.

Task counts found in the result files: HumanEval: 164 tasks (27 without a visible test: one attempt in Mode 2, still counted); MBPP test: 257 tasks. Generation batch size: 8. Attempts = mean generations used per task in Mode 2 (1 to 4). The naive-loop diagnostic is evaluated in Mode 1 only.

**Tokens/s shown:** median of the interleaved Phase 5 measurements (`metrics_v2.json`, all models measured back to back, 3 rounds) for A, A_naive_loop, B, C, D, E, B_lr0.5. **Perplexity:** "clean" is on held-out windows in which no 32-token span occurs verbatim in the training corpus (`data_cache/heldout_clean.json`, 300 windows); "overlapping" is the original metric on the first 64 held-out windows, of which only 22 pass that test, so it partly measures text the runs may have trained on.

A gap is shown as –. Everything outside the HAND-WRITTEN blocks is regenerated on every run; edit the notes files, not this file.

## Pooled over both suites

Every task counts once (421 tasks when both suites are complete). Pooled Mode 2 is the number that picks the winner among C, D and E.

| Model | Pooled Mode 1 | Pooled Mode 2 | Pooled attempts |
| :-- | --: | --: | --: |
| A Baseline | 53.2 | 60.6 | 1.96 |
| A naive loop (diagnostic) | 40.6 | – | – |
| B Control | **50.7** (51.3 / 50.1) | **58.1** (57.7 / 58.4) | **2.03** (2.02 / 2.04) |
| C Loop | **49.4** (50.4 / 48.5) | **57.1** (57.0 / 57.2) | **2.06** (2.04 / 2.08) |
| D DCA | **49.6** (49.2 / 50.1) | **55.9** (55.3 / 56.5) | **2.11** (2.14 / 2.09) |
| E Loop + DCA | **48.2** (47.7 / 48.7) | **57.0** (56.3 / 57.7) | **2.09** (2.09 / 2.08) |
| B Control at learning rates x0.5 | **50.6** (51.5 / 49.6) | **57.8** (58.7 / 57.0) | **2.05** (2.02 / 2.08) |

## Findings

<!-- BEGIN HAND-WRITTEN: findings (source: results/notes/findings.md) -->
﻿Main plan, seeds 0 and 1, 421 tasks (HumanEval 164 + MBPP sanitized test 257). Written 2026-12-03 after Phase 5.

1. **Null result on the pre-registered comparison.** No architecture is distinguishable from the training-only control B on the pooled agent-loop solve rate: C (looped block + gate) -1.0 points [-3.0, +1.1], D (DCA-lite) -2.1 [-5.3, +1.0], E (both, at halved learning rates) -1.1 [-3.4, +1.2]. Every point estimate is negative in both seeds, and every one is the same size as the noise floor between two seeds of the same model (B seed 1 minus seed 0: +0.7 [-2.1, +3.6]).
2. **The extra training did not help task scores either.** All trained models, the control included, score below the untrained base model A (60.6%): B 58.1%, C 57.1%, E 57.0%, D 55.9%. B minus A is -2.5 points [-5.8, +0.7] (95%, uncorrected), so this too is inside the noise, but nothing points upward.
3. **Perplexity moved, scores did not.** On overlap-free held-out code, training lowered perplexity by about 1% (B vs A: 2.583 vs 2.610). C is 0.09% better than B, D is 1.0% worse and E 0.5% worse; these intervals exclude zero over window sampling, but the effects are tiny and did not carry over to solving tasks.
4. **Depth was not free.** Interleaved speed medians: A 60.5, B 59.9, D 51.4, C 42.1, E 32.8 tokens/s. C costs about 30% of the control's speed and E about 45%, for no measurable gain. Peak memory is unchanged (about 3.0 GB).
5. **What the gates learned.** In C the damp gate lets through about 12% of the second pass on average (0.10 to 0.14 by token type). In E the gate closed (below 0.0005 on every traced token), so E pays for a second pass it does not use and behaves like D with extra cost. Running the middle block twice with no gate and no training (diagnostic) costs 12.6 points single shot; training with a gate brings the loop back to parity, not above it.
6. **Learning-rate confound for E checked.** A control trained at E's halved rates (B_lr0.5) scores 57.8%, not distinguishable from B at full rates (58.1%) (-0.2 [-1.4, +1.0]). E against that matched control is -0.8 [-3.2, +1.5] with the two seeds disagreeing in sign. This comparison was planned in the plan-lock addendum (divergence control), before any trained model was evaluated; it is reported at the same level but is not one of the three comparisons the correction counts.
7. **Quantization (A and C seed 0, bitsandbytes).** 8-bit costs A 2.4 points and C nothing measurable (-0.5) on the pooled agent loop. 4-bit costs A 7.4 and C 5.5 points; MBPP single shot falls 17 to 20 points for both, mostly as wrong answers rather than broken code, and the agent loop wins back about half. C does not overtake A at any precision.
8. **One uncorrected secondary interval excludes zero:** E vs B, single shot, pooled: -2.5 [-4.8, -0.2] (and MBPP alone). It is one of 18 uncorrected intervals and is against E.
<!-- END HAND-WRITTEN: findings -->

## Paired bootstrap, primary comparison: pooled Mode 2, C, D, E against B

Fixed in `docs/PLAN_LOCK.md` (addendum) before any trained model was evaluated. Difference in percentage points of the pooled Mode 2 solve rate (model minus B, mean over the seeds both models have). Interval: paired bootstrap over tasks, 10,000 resamples, Bonferroni-corrected for 3 comparisons (98.33% percentile interval). **A difference is called real only if this interval excludes zero AND the difference has the same sign in seed 0 alone and in seed 1 alone.** Seeds trained at different learning rates are never averaged; a model trained at halved rates is also compared with the halved-rate control `B_lr0.5` when that run exists.

| Comparison | Diff (pp) | 98.33% interval (pp) | Seed 0 alone (pp) | Seed 1 alone (pp) | Same sign in every seed | Verdict | Seeds used |
| :-- | --: | --: | --: | --: | :-- | :-- | :-- |
| C vs B | -1.0 | [-3.0, +1.1] | -0.7 | -1.2 | yes | not distinguishable (interval includes zero) | 0,1 |
| D vs B | -2.1 | [-5.3, +1.0] | -2.4 | -1.9 | yes | not distinguishable (interval includes zero) | 0,1 |
| E vs B (lr x0.5 vs x1) | -1.1 | [-3.4, +1.2] | -1.4 | -0.7 | yes | not distinguishable (interval includes zero) | 0,1 |
| E vs B_lr0.5 | -0.8 | [-3.2, +1.5] | -2.4 | +0.7 | no | not distinguishable (interval includes zero, seeds disagree in sign) | 0,1 |

**Noise floor** (the same statistic between two seeds of ONE model, i.e. what training noise alone produces; compare every difference above with it):

| Pair | Diff (pp) | 98.33% interval (pp) |
| :-- | --: | --: |
| B seed 1 minus B seed 0 | +0.7 | [-2.1, +3.6] |
| C seed 1 minus C seed 0 | +0.2 | [-2.6, +3.1] |
| D seed 1 minus D seed 0 | +1.2 | [-2.6, +5.0] |
| E seed 1 minus E seed 0 | +1.4 | [-1.9, +4.8] |

The pooled score treats the 164 + 257 tasks as one pool, so MBPP carries 61% of it.

## Paired bootstrap, secondary: per suite and per mode (SPEC 8.6, uncorrected)

Difference in percentage points (model minus B). Paired bootstrap over tasks, 10,000 resamples, 95% percentile interval, RNG seed 0. Each task's value is the mean of pass (0/1) over the seeds both models have; whole tasks are resampled and the same resample is applied to both models. **These rows are secondary: 18 intervals with no correction for multiple comparisons, so one excluding zero by chance is likely.** Seed-to-seed training variation is NOT in these intervals (they describe task sampling only); the noise-floor rows show its size.

**Mode 1 (single shot)**

| Comparison | Suite | Diff (pp) | 95% interval (pp) | Interval | Tasks | Seeds (model / B) |
| :-- | :-- | --: | --: | :-- | --: | :-- |
| C vs B | HumanEval | -1.2 | [-4.0, +1.5] | interval includes zero | 164 | 0,1 / 0,1 |
| C vs B | MBPP test | -1.4 | [-3.3, +0.6] | interval includes zero | 257 | 0,1 / 0,1 |
| C vs B | Pooled | -1.3 | [-2.9, +0.2] | interval includes zero | 421 | 0,1 / 0,1 |
| D vs B | HumanEval | +0.9 | [-4.0, +5.8] | interval includes zero | 164 | 0,1 / 0,1 |
| D vs B | MBPP test | -2.3 | [-5.6, +1.0] | interval includes zero | 257 | 0,1 / 0,1 |
| D vs B | Pooled | -1.1 | [-3.8, +1.7] | interval includes zero | 421 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | HumanEval | -1.8 | [-5.8, +2.1] | interval includes zero | 164 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | MBPP test | -2.9 | [-5.8, -0.2] | interval excludes zero (task sampling only) | 257 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | Pooled | -2.5 | [-4.8, -0.2] | interval excludes zero (task sampling only) | 421 | 0,1 / 0,1 |
| noise floor: B seed 1 minus B seed 0 | HumanEval | +0.0 | [-4.3, +4.3] | interval includes zero | 164 | 1 / 0 |
| noise floor: B seed 1 minus B seed 0 | MBPP test | -1.9 | [-4.7, +0.8] | interval includes zero | 257 | 1 / 0 |
| noise floor: B seed 1 minus B seed 0 | Pooled | -1.2 | [-3.6, +1.2] | interval includes zero | 421 | 1 / 0 |

**Mode 2 (agent loop)**

| Comparison | Suite | Diff (pp) | 95% interval (pp) | Interval | Tasks | Seeds (model / B) |
| :-- | :-- | --: | --: | :-- | --: | :-- |
| C vs B | HumanEval | -1.8 | [-4.9, +1.2] | interval includes zero | 164 | 0,1 / 0,1 |
| C vs B | MBPP test | -0.4 | [-2.3, +1.6] | interval includes zero | 257 | 0,1 / 0,1 |
| C vs B | Pooled | -1.0 | [-2.6, +0.7] | interval includes zero | 421 | 0,1 / 0,1 |
| D vs B | HumanEval | -2.4 | [-7.3, +2.4] | interval includes zero | 164 | 0,1 / 0,1 |
| D vs B | MBPP test | -1.9 | [-4.9, +1.0] | interval includes zero | 257 | 0,1 / 0,1 |
| D vs B | Pooled | -2.1 | [-4.8, +0.5] | interval includes zero | 421 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | HumanEval | -2.1 | [-6.1, +1.5] | interval includes zero | 164 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | MBPP test | -0.4 | [-2.5, +1.8] | interval includes zero | 257 | 0,1 / 0,1 |
| E vs B (lr x0.5 vs x1) | Pooled | -1.1 | [-3.0, +0.8] | interval includes zero | 421 | 0,1 / 0,1 |
| noise floor: B seed 1 minus B seed 0 | HumanEval | +3.0 | [-1.8, +7.9] | interval includes zero | 164 | 1 / 0 |
| noise floor: B seed 1 minus B seed 0 | MBPP test | -0.8 | [-3.1, +1.6] | interval includes zero | 257 | 1 / 0 |
| noise floor: B seed 1 minus B seed 0 | Pooled | +0.7 | [-1.7, +3.1] | interval includes zero | 421 | 1 / 0 |

Seed 1 minus seed 0 of the other models (pooled, 95%): C Mode 1 -1.9 [-4.5, +0.5]; C Mode 2 +0.2 [-2.1, +2.6]; D Mode 1 +1.0 [-2.4, +4.3]; D Mode 2 +1.2 [-1.9, +4.3]; E Mode 1 +1.0 [-1.9, +4.0]; E Mode 2 +1.4 [-1.4, +4.3].

Context only (not part of the spec's comparison set): did the extra training itself help, what does looping without a gate do, and (if present) the halved-learning-rate control.

| Comparison | Mode | Suite | Diff (pp) | 95% interval (pp) | Interval | Seeds (model) |
| :-- | :-- | :-- | --: | --: | :-- | :-- |
| B vs A | Mode 1 (single shot) | HumanEval | -3.0 | [-8.8, +2.4] | interval includes zero | 0,1 |
| B vs A | Mode 1 (single shot) | MBPP test | -2.1 | [-6.6, +2.1] | interval includes zero | 0,1 |
| B vs A | Mode 1 (single shot) | Pooled | -2.5 | [-5.9, +0.8] | interval includes zero | 0,1 |
| B vs A | Mode 2 (agent loop) | HumanEval | -4.6 | [-10.7, +1.2] | interval includes zero | 0,1 |
| B vs A | Mode 2 (agent loop) | MBPP test | -1.2 | [-5.1, +2.7] | interval includes zero | 0,1 |
| B vs A | Mode 2 (agent loop) | Pooled | -2.5 | [-5.8, +0.7] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 1 (single shot) | HumanEval | -2.1 | [-7.3, +3.0] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 1 (single shot) | MBPP test | -2.9 | [-7.2, +1.2] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 1 (single shot) | Pooled | -2.6 | [-5.8, +0.5] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 2 (agent loop) | HumanEval | -4.6 | [-10.1, +0.6] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 2 (agent loop) | MBPP test | -1.6 | [-5.3, +1.9] | interval includes zero | 0,1 |
| B_lr0.5 vs A | Mode 2 (agent loop) | Pooled | -2.7 | [-5.8, +0.4] | interval includes zero | 0,1 |
| A_naive_loop vs A | Mode 1 (single shot) | HumanEval | -10.4 | [-17.1, -4.3] | interval excludes zero (task sampling only) | 0 |
| A_naive_loop vs A | Mode 1 (single shot) | MBPP test | -14.0 | [-19.5, -8.6] | interval excludes zero (task sampling only) | 0 |
| A_naive_loop vs A | Mode 1 (single shot) | Pooled | -12.6 | [-16.9, -8.6] | interval excludes zero (task sampling only) | 0 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 1 (single shot) | HumanEval | +0.9 | [-1.5, +3.4] | interval includes zero | 0,1 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 1 (single shot) | MBPP test | -0.8 | [-2.5, +1.0] | interval includes zero | 0,1 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 1 (single shot) | Pooled | -0.1 | [-1.4, +1.3] | interval includes zero | 0,1 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 2 (agent loop) | HumanEval | +0.0 | [-2.4, +2.4] | interval includes zero | 0,1 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 2 (agent loop) | MBPP test | -0.4 | [-1.6, +0.8] | interval includes zero | 0,1 |
| B_lr0.5 vs B (lr x0.5 vs x1) | Mode 2 (agent loop) | Pooled | -0.2 | [-1.4, +1.0] | interval includes zero | 0,1 |
| E vs B_lr0.5 | Mode 1 (single shot) | HumanEval | -2.7 | [-6.1, +0.6] | interval includes zero | 0,1 |
| E vs B_lr0.5 | Mode 1 (single shot) | MBPP test | -2.1 | [-5.3, +0.8] | interval includes zero | 0,1 |
| E vs B_lr0.5 | Mode 1 (single shot) | Pooled | -2.4 | [-4.6, -0.1] | interval excludes zero (task sampling only) | 0,1 |
| E vs B_lr0.5 | Mode 2 (agent loop) | HumanEval | -2.1 | [-5.8, +1.5] | interval includes zero | 0,1 |
| E vs B_lr0.5 | Mode 2 (agent loop) | MBPP test | +0.0 | [-2.1, +2.1] | interval includes zero | 0,1 |
| E vs B_lr0.5 | Mode 2 (agent loop) | Pooled | -0.8 | [-2.7, +1.1] | interval includes zero | 0,1 |

## Held-out perplexity on overlap-free windows

Windows of 1,024 held-out tokens in which no 32-token span occurs verbatim in the training corpus, from as many distinct held-out files as possible (`scripts/phase5_metrics.py`, selection in `data_cache/heldout_clean.json`). Difference = mean next-token loss of the model minus the baseline, in nats per token (negative = the model is better), with a 95% paired bootstrap interval over windows; the perplexity ratio is exp(difference).

| Comparison | Kind | Seeds | Perplexity (model) | Perplexity (baseline) | Loss diff (nats) | 95% interval | Perplexity ratio [95%] | Interval | Windows |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | :-- | --: |
| C vs B | vs B | 0,1 | 2.581 | 2.583 | -0.0009 | [-0.0011, -0.0007] | 0.9991 [0.9989, 0.9993] | interval excludes zero (window sampling only) | 300 |
| D vs B | vs B | 0,1 | 2.609 | 2.583 | +0.0099 | [+0.0082, +0.0119] | 1.0099 [1.0082, 1.0120] | interval excludes zero (window sampling only) | 300 |
| E vs B | vs B | 0,1 | 2.596 | 2.583 | +0.0051 | [+0.0042, +0.0063] | 1.0051 [1.0042, 1.0063] | interval excludes zero (window sampling only) | 300 |
| E vs B_lr0.5 | vs halved-LR control | 0,1 | 2.596 | 2.583 | +0.0052 | [+0.0042, +0.0066] | 1.0053 [1.0042, 1.0066] | interval excludes zero (window sampling only) | 300 |
| B vs A | context | 0,1 | 2.583 | 2.610 | -0.0102 | [-0.0109, -0.0096] | 0.9898 [0.9892, 0.9904] | interval excludes zero (window sampling only) | 300 |
| A_naive_loop vs A | context | 0 | 2.907 | 2.610 | +0.1079 | [+0.0966, +0.1208] | 1.1139 [1.1014, 1.1284] | interval excludes zero (window sampling only) | 300 |
| B vs B | noise floor (seed 1 minus seed 0) | 1 | 2.583 | 2.583 | -0.0003 | [-0.0007, +0.0001] | 0.9997 [0.9993, 1.0001] | interval includes zero | 300 |

## Quantization footnote

Winner among C, D, E by pooled Mode 2 solve rate, mean over available seeds: **C** (C 57.13% (seeds 0,1), D 55.94% (seeds 0,1), E 57.01% (seeds 0,1)). Tie-break: on an exact tie the earlier letter wins (C, then D, then E): C and D each add one mechanism, E adds both, so a tie goes to the simpler model. The winner is selected post hoc on the same test results it is then reported on; it only decides which model gets the quantization footnote.

Backend recorded by the quantized runs: bitsandbytes (8-bit: `Linear8bitLt`; 4-bit: `Linear4bit`, NF4). Only the linear weights of the transformer layers are quantized (all 28 layers); embeddings, the output head, LoRA and the new modules keep their full-precision dtype.

Drop = full precision minus quantized, in percentage points (positive = quantization hurt), for the same model and seed. Score cells: quantized score % (drop pp). Perplexity, VRAM and tokens/s cells: quantized (full precision).

| Model | Bits | Backend | HE Mode 1 | HE Mode 2 | MBPP Mode 1 | MBPP Mode 2 | Pooled Mode 1 | Pooled Mode 2 | Perplexity | Peak VRAM (MB) | Tokens/s |
| :-- | :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: | --: |
| A seed 0 | 8-bit | bnb | 38.4 (+2.4) | 47.0 (+3.7) | 58.0 (+3.1) | 65.4 (+1.6) | 50.4 (+2.9) | 58.2 (+2.4) | 2.766 (2.754) | 1,785 (2,962) | 12.5 (45.8) |
| A seed 0 | 4-bit | bnb | 38.4 (+2.4) | 44.5 (+6.1) | 41.2 (+19.8) | 58.8 (+8.2) | 40.1 (+13.1) | 53.2 (+7.4) | 2.940 (2.754) | 1,229 (2,962) | 47.0 (45.8) |
| C seed 0 | 8-bit | bnb | 38.4 (+0.0) | 45.1 (-1.2) | 56.4 (+1.6) | 65.4 (+0.0) | 49.4 (+1.0) | 57.5 (-0.5) | 2.709 (2.697) | 1,823 (3,003) | 5.3 (38.7) |
| C seed 0 | 4-bit | bnb | 36.0 (+2.4) | 43.9 (+0.0) | 41.2 (+16.7) | 56.4 (+8.9) | 39.2 (+11.2) | 51.5 (+5.5) | 2.879 (2.697) | 1,268 (3,003) | 29.8 (38.7) |

## Diagnostics

**Naive loop** (A with the middle block run twice, no gate, no training): HumanEval Mode 1 40.9% -> 30.5%; MBPP test Mode 1 61.1% -> 47.1%; perplexity 2.754 -> 3.065 (A -> naive loop).

**Traces** exported: C_seed0 (50 snippets, 4726 tokens, gate, 0.15 MB; compact companion 0.06 MB), D_seed0 (50 snippets, 4726 tokens, DCA, 1.80 MB; compact companion 0.36 MB), E_seed0 (50 snippets, 4726 tokens, gate, DCA, 6.95 MB; compact companion 0.56 MB).

Mean damp-gate value `g` by token type (token types from Python's `tokenize`, mapped to model tokens by character offsets):

| Trace | Keyword | Identifier | Punctuation | Number | Whitespace | Other |
| :-- | --: | --: | --: | --: | --: | --: |
| C_seed0 | 0.120 (n=316) | 0.109 (n=1723) | 0.125 (n=967) | 0.108 (n=77) | 0.137 (n=523) | 0.095 (n=1120) |
| E_seed0 | 0.000 (n=316) | 0.000 (n=1723) | 0.000 (n=967) | 0.000 (n=77) | 0.000 (n=523) | 0.000 (n=1120) |

## Training runs

| Run | Finished | Loss | Steps | Tokens | GPU hours | Diverged | LR scale | Steps clipped (grad norm > 1) |
| :-- | :-- | --: | --: | --: | --: | :-- | --: | --: |
| B_seed0 | yes | 0.970 | 3,125 | 51,200,000 | 2.19 | no | 1 | 0.0% (max 0.47) |
| B_lr0.5_seed0 | yes | 0.972 | 3,125 | 51,200,000 | 2.17 | no | 0.5 | 0.0% (max 0.27) |
| C_seed0 | yes | 0.969 | 3,125 | 51,200,000 | 2.97 | no | 1 | 0.0% (max 0.28) |
| D_seed0 | yes | 0.981 | 3,125 | 51,200,000 | 2.30 | no | 1 | 73.3% (max 9.16) |
| E_seed0 | yes | 0.977 | 3,125 | 51,200,000 | 3.51 | no | 0.5 | 82.1% (max 105.48) |
| B_seed1 | yes | 0.949 | 3,125 | 51,200,000 | 2.22 | no | 1 | 0.0% (max 0.22) |
| B_lr0.5_seed1 | yes | 0.951 | 3,125 | 51,200,000 | 2.18 | no | 0.5 | 0.0% (max 0.30) |
| C_seed1 | yes | 0.948 | 3,125 | 51,200,000 | 3.10 | no | 1 | 0.0% (max 0.23) |
| D_seed1 | yes | 0.960 | 3,125 | 51,200,000 | 2.43 | no | 1 | 73.6% (max 5.58) |
| E_seed1 | yes | 0.956 | 3,125 | 51,200,000 | 3.41 | no | 0.5 | 81.4% (max 473.54) |

Loss = mean training loss over the last 50 optimizer steps (for an unfinished run: the current running loss). LR scale multiplies both learning rates (1 = the spec rates). Steps clipped = share of logged optimizer steps whose global gradient norm (LoRA and new modules together) exceeded 1.0 and was scaled down, with the largest norm seen.

### Divergence, learning-rate changes and skipped runs

Diverged runs kept for inspection (not part of any score above):

| Directory | Model | Seed | LR scale | Stopped at step | GPU hours | Reason |
| :-- | :-- | --: | --: | --: | --: | :-- |
| diverged/E_seed0_lr1.0 | E | 0 | 1 | 338 | 0.36 | running loss 2.0747 > 2.0 x step-200 value 1.0341 at step 338 |

- **Model E uses lr_scale 0.5 for every seed** (SPEC 7 halve-and-rerun rule; first divergence: E_seed0, step 338: running loss 2.0747 > 2.0 x step-200 value 1.0341 at step 338). The other models keep the spec rates.

## GPU hours

| Item | GPU hours |
| :-- | --: |
| Queue-tracked jobs (gpu_budget.json) | 36.09 |
| Development, tests, prompt tuning, probes: estimate, not queue-tracked (`PLAN_LOCK.json` `dev_gpu_hours_estimate`) | 2.20 |
| **Total** | **38.29** |

**Total GPU time: 38.3 h of the 45 h cap** (36.09 h queue-tracked + 2.20 h development estimate). Queue figure last updated 2026-12-03T16:00:05.

Queue-tracked hours by kind of job: Training 27.27 h (10 jobs); Other 6.05 h (3 jobs); Evaluation 2.77 h (12 jobs).

Job queue (`lab/queue/jobs.yaml`, 44 jobs): 24 done, 1 running, 19 pending. Running: x_pass_sweep_C_seed1.

## Sandbox for generated code

<!-- BEGIN HAND-WRITTEN: sandbox (source: results/notes/sandbox.md) -->
﻿Model-generated code ran only inside `lab/eval/sandbox.py`: a separate Python process per program inside a Windows Job Object (1 process, 1,024 MB committed memory, killed when the job closes, UI restrictions), a 10 s wall-clock limit, a private temporary directory, a replaced 13-variable environment, and a Python audit hook installed before the program is compiled that refuses writes outside the temporary directory, sockets and process creation. Docker is not installed on the machine, so this is the fallback the spec allows (DEVIATIONS 1, 24).

Limits of this sandbox, stated plainly: there is no OS-level network block (network is refused by the audit hook only), and a completion that exits the process cleanly before the tests run would be scored as a pass (DEVIATIONS 31). The report counts such completions: one final completion contained an exit-like call (D seed 0) and it did not pass. Two final attempts timed out across all runs (one in A naive loop, one in D seed 0); they count as failures.
<!-- END HAND-WRITTEN: sandbox -->

## Plots

**Solve rate by model, single shot next to agent loop** ([SVG](results/plots/1_solve_rate_by_model.svg))

![Solve rate by model, single shot next to agent loop](results/plots/1_solve_rate_by_model.png)

**Solve rate against tokens per second** ([SVG](results/plots/2_solve_rate_vs_speed.svg))

![Solve rate against tokens per second](results/plots/2_solve_rate_vs_speed.png)

**Peak VRAM and added parameters by model** ([SVG](results/plots/3_vram_and_params.svg))

![Peak VRAM and added parameters by model](results/plots/3_vram_and_params.png)

**Quantization drop, baseline against the winner** ([SVG](results/plots/4_quantization_drop.svg))

![Quantization drop, baseline against the winner](results/plots/4_quantization_drop.png)

**Gate value by token type** ([SVG](results/plots/5_gate_by_token_type.svg))

![Gate value by token type](results/plots/5_gate_by_token_type.png)

**Training loss, gate and DCA-lite weights during training** ([SVG](results/plots/6_training_loss.svg))

![Training loss, gate and DCA-lite weights during training](results/plots/6_training_loss.png)

Plot 1 error bars: whiskers span the minimum and maximum over seeds and the dots are the individual seeds; with one seed there is no whisker. They are not confidence intervals; the task-sampling uncertainty is in the bootstrap table above. Plot 6 shows the running training loss (mean of the last 50 optimizer steps) against training tokens for every run that has a log, including unfinished and diverged ones.

## Evaluation health (automatic)

Counts over the final attempt of every task, summed over a run's evaluation files. Timeouts and sandbox errors are scored as task failures. "Exit-like" = the final completion contains `exit(`, `quit(`, `os._exit` or `SystemExit`; a passing one must be re-scored by hand because a clean early exit counts as a pass.

| Run | Scored attempts | Timeouts | Sandbox errors | Memory errors | Failures with no error text | Exit-like completions | Exit-like AND passing |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| quant/A_seed0_4bit | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| quant/A_seed0_8bit | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| quant/C_seed0_4bit | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| quant/C_seed0_8bit | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/A_naive_loop_seed0 | 421 | 1 | 0 | 0 | 0 | 0 | 0 |
| runs/A_seed0 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/B_lr0.5_seed0 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/B_lr0.5_seed1 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/B_seed0 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/B_seed1 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/C_seed0 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/C_seed1 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/D_seed0 | 842 | 1 | 0 | 0 | 0 | 1 | 0 |
| runs/D_seed1 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/E_seed0 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |
| runs/E_seed1 | 842 | 0 | 0 | 0 | 0 | 0 | 0 |

## Suspicious items (automatic checks)

- E vs B (seeds [0, 1]): E was trained at lr_scale 0.5, B at 1, so the difference mixes architecture with learning rate
- runs/A_naive_loop_seed0: 1 final attempt(s) timed out, 0 sandbox error(s), 0 memory error(s), 0 failure(s) with no error text, out of 421 scored attempts; these count as task failures and may come from machine load rather than from the model
- runs/D_seed0: 1 final attempt(s) timed out, 0 sandbox error(s), 0 memory error(s), 0 failure(s) with no error text, out of 842 scored attempts; these count as task failures and may come from machine load rather than from the model
- D_seed0: 73.3% of optimizer steps (2290 of 3125) had grad_norm > 1 and were clipped (max 9.16); B seed 0: 0.0%. One global norm covers LoRA and the new modules, so clipping scales the LoRA update too
- E_seed0: 82.1% of optimizer steps (2565 of 3125) had grad_norm > 1 and were clipped (max 105.48); B seed 0: 0.0%. One global norm covers LoRA and the new modules, so clipping scales the LoRA update too
- D_seed1: 73.6% of optimizer steps (2301 of 3125) had grad_norm > 1 and were clipped (max 5.58); B seed 1: 0.0%. One global norm covers LoRA and the new modules, so clipping scales the LoRA update too
- E_seed1: 81.4% of optimizer steps (2543 of 3125) had grad_norm > 1 and were clipped (max 473.54); B seed 1: 0.0%. One global norm covers LoRA and the new modules, so clipping scales the LoRA update too
- diverged/E_seed0_lr1.0: model E seed 0 DIVERGED at lr_scale 1.0 (running loss 2.0747 > 2.0 x step-200 value 1.0341 at step 338); kept for inspection
- lr_scale_E.json: every run of model E uses lr_scale 0.5 after E_seed0 diverged; the other models keep the spec rates, so E is not trained with the same learning rates as B
- runs/B_lr0.5_seed0/eval_humaneval_single.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed0/eval_humaneval_agent.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed0/eval_mbpp_test_single.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed0/eval_mbpp_test_agent.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed1/eval_humaneval_single.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed1/eval_humaneval_agent.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed1/eval_mbpp_test_single.json: file says config_id 'B', directory says 'B_lr0.5'
- runs/B_lr0.5_seed1/eval_mbpp_test_agent.json: file says config_id 'B', directory says 'B_lr0.5'
- B_lr0.5_seed0: trained with lr_scale=0.5 (halve-and-rerun rule)
- E_seed0: trained with lr_scale=0.5 (halve-and-rerun rule)
- B_lr0.5_seed1: trained with lr_scale=0.5 (halve-and-rerun rule)
- E_seed1: trained with lr_scale=0.5 (halve-and-rerun rule)

## Suspicious items (hand-written)

<!-- BEGIN HAND-WRITTEN: suspicious (source: results/notes/suspicious.md) -->
﻿- **Baseline level not checked against a published figure.** A scores 40.9% HumanEval single shot here (completion-style prompt, greedy, at most 384 new tokens, 10 s limit). A published number for this base model was quoted from memory during planning and has not been verified; do not cite one without looking it up. Different prompts and stop rules make such numbers hard to compare anyway.
- **Winner picked post hoc.** C was chosen for the quantization footnote by its test score (57.13% vs E 57.01%, a one-task margin over two seeds). It is a label for which model got quantized, not a result.
- **E vs B_lr0.5 sits in the primary table but is not one of the three corrected comparisons.** It is the divergence control planned in the plan-lock addendum (written before any trained model was evaluated). The Bonferroni correction counts three comparisons, not four.
- **Speed.** The quantization table's full-precision tokens/s (45.8 for A, 38.7 for C) are single-run figures; the headline table uses interleaved medians (60.5 and 42.1). Do not mix them. 8-bit bitsandbytes decoding is slow on this machine (12.5 and 5.3 tokens/s) and C's 8-bit HumanEval pass ran about 2.8 times slower than A's for a reason that was not found (its MBPP pass did not); quantized speeds are not a finding. In the interleaved measurement E's third round was 24 to 30% slower than its first two for both seeds; medians are unaffected.
- **C seed 1 was interrupted twice** (a user-requested pause, then a CUDA out-of-memory error six minutes after resuming, probably from other use of the GPU). It resumed from its step-2,533 checkpoint each time; its final loss and scores are in line with seed 0.
- **D and E trained against the gradient clip most of the time** (73% and 82% of steps clipped; B and C 0%). One global norm covers LoRA and the new modules, so D's and E's LoRA updates were effectively smaller than B's. This is a second way, besides E's halved rates, in which D and E were not trained like B.
- **B_lr0.5 result files say `config_id: "B"`** because the control reuses B's architecture; the directory name is the identity.
- **Stricter tests (EvalPlus) are an extra,** scored on the same completions; coverage per run is listed with the extras, and at the time of writing B seed 1 lacks MBPP+ and B_lr0.5 seed 1 lacks both.
- **HumanEval has 27 tasks with no visible test,** so the agent loop gets one attempt on them.
<!-- END HAND-WRITTEN: suspicious -->

## Missing

Nothing: every expected run, evaluation, metric, quantized evaluation and trace is present.

## Extra experiments (exploratory, added after the plan lock)

Everything above this section is the pre-registered main plan (seeds 0 and 1). The extras were specified after the plan lock, mostly run on one seed, use the test suites for analysis and carry no correction for multiple comparisons. Full tables and plots: `results/extras/EXTRAS.md`. They do not change any verdict above.

| Question | What was run | Result |
|---|---|---|
| Does a third seed change the picture? | B, C, E seed 2 | Pooled agent loop, seeds 0/1/2: B 57.7 / 58.4 / 57.0, C 57.0 / 57.2 / 57.7, E 56.3 / 57.7 / 57.5. Three-seed means 57.7, 57.3, 57.2. C and E are below B on two seeds and above on the third. |
| Is the second pass doing anything at inference? | C and E with 1, 2, 3 passes (seeds 0, 1) | C: 1 pass 58.7 / 58.2, 2 passes (trained) 57.0 / 57.2, 3 passes 55.3 / 55.6. E: 1 pass 56.5 / 57.0 vs 56.3 / 57.7. No interval excludes zero. A third pass with shifted DCA routing breaks E (0.7% and 5.0% pooled). |
| Can tokens skip the second pass? | Gate-threshold early exit, C and E seed 0 | C: 25 / 50 / 75% of tokens skipping gives 56.5 / 57.0 / 58.2 (57.0 with none skipping). E: gate is closed, test is uninformative. |
| Is the loop the cause of the loss against the untrained model? | C with only the gate trained (1,538 parameters), seed 0 | 61.3 pooled agent loop: +0.7 [-1.0, +2.4] against untrained A, +4.3 [+1.2, +7.6] against C with LoRA. The loss of B, C, D, E against A comes with the LoRA training on this corpus, not with the loop. |
| Is there a better block to loop? | 813 start/length cells on untrained A | No cell lowers overlap-free perplexity below the unlooped 2.6342 (best gated 2.6388). On 60 dev tasks the best gated cell solves 4 more tasks than unlooped, within noise. |
| Does a smaller model behave differently? | Qwen2.5-Coder-0.5B: untrained, B, C (seed 0) | 41.8, 40.6, 41.3 pooled agent loop. C minus B +0.7 [-1.2, +2.6]. Same null result. |
| Are the new architectures more fragile under quantization? | All five at 8 and 4 bits (seed 0, bitsandbytes) | 8-bit: A 58.2, B 57.0, C 57.5, D 55.3, E 55.1. 4-bit: A 53.2, B 51.5, C 51.5, D 52.0, E 51.1. No. |
| Do stricter tests reorder the models? | HumanEval+ / MBPP+ rescoring of every run | Every run drops 5 to 8 points; order on the common tasks is A, then B and B_lr0.5, then C, E, D, on both test sets. |

Cut at the user's request before they started (DEVIATIONS 38): doubled training budget (B and C), full query/key/value DCA, two-gate loop.
