# Extra experiments

Exploratory analyses queued after the main five-model comparison was locked. They run on the test suites after the fact, one run (seed 0) unless stated, with no correction for the number of comparisons: treat differences of a few points as noise unless an interval says otherwise (intervals are 95% paired bootstrap over the 421 pooled tasks, task sampling only). Nothing here changes the main results. Tuning data, where needed, is `mbpp_dev`.

Winner / top two of C, D, E as resolved at run time (2026-12-04T06:59:00): winner **C**, top two ['C', 'E'] (pooled Mode 2, mean over main seeds: C 57.13%, D 55.94%, E 57.01%).

Prompt hash of every extras evaluation: matches PLAN_LOCK.

## 1. Pass count at inference (`pass_sweep`)

Trained loop models run with 1, 2 or 3 passes of the middle block at inference. 2 passes is the trained model (scores from the main run). `anchored`: coda gets `h1 + g*(h3 - h1)`; `chained`: the 2-pass step applied twice (`x3 = x2 + g'*(block(x2) - x2)`). For E, `shift` reuses the pass-two routing parameters for pass three with the history shifted by one pass, `plain` runs pass three without routing. Secondary variants have Mode 1 only.

| run | variant | passes | clean ppl | M1 HumanEval | M1 MBPP | M2 HumanEval | M2 MBPP | M1 pooled | M2 pooled | M2 pooled vs 2 passes (pp, 95%) |
|---|---|---|---|---|---|---|---|---|---|---|
| C_seed0 | k1 | 1 | 2.5849 | 39.6% | 59.5% | 46.3% | 66.5% | 51.8% | 58.7% | +1.7 [-0.7, +4.0] |
| C_seed0 | k2 (main run) | 2 | 2.5810 | 38.4% | 58.0% | 43.9% | 65.4% | 50.4% | 57.0% | 0 |
| C_seed0 | k3_anchored | 3 | 2.5842 | 36.6% | 56.8% | 42.1% | 63.8% | 48.9% | 55.3% | -1.7 [-3.3, +0.0] |
| C_seed0 | k3_chained | 3 | 2.5844 | 38.4% | 57.2% | – | – | 49.9% | – | – |
| C_seed1 | k1 | 1 | 2.5841 | 38.4% | 56.8% | 47.6% | 65.0% | 49.6% | 58.2% | +1.0 [-1.2, +3.1] |
| C_seed1 | k2 (main run) | 2 | 2.5802 | 34.8% | 57.2% | 44.5% | 65.4% | 48.5% | 57.2% | 0 |
| C_seed1 | k3_anchored | 3 | 2.5833 | 33.5% | 56.4% | 43.9% | 63.0% | 47.5% | 55.6% | -1.7 [-3.8, +0.2] |
| C_seed1 | k3_chained | 3 | 2.5837 | 36.6% | 57.6% | – | – | 49.4% | – | – |
| E_seed0 | k1 | 1 | 2.5963 | 36.0% | 56.0% | 45.1% | 63.8% | 48.2% | 56.5% | +0.2 [-1.2, +1.7] |
| E_seed0 | k2 (main run) | 2 | 2.5964 | 34.8% | 56.0% | 42.7% | 65.0% | 47.7% | 56.3% | 0 |
| E_seed0 | k3_anchored_plain | 3 | 2.5962 | 34.8% | 56.4% | – | – | 48.0% | – | – |
| E_seed0 | k3_anchored_shift | 3 | 67.3798 | 0.6% | 0.0% | 1.8% | 0.0% | 0.2% | 0.7% | -55.6 [-60.3, -50.8] |
| E_seed0 | k3_chained_shift | 3 | 8.6410 | 4.3% | 2.3% | – | – | 3.1% | – | – |
| E_seed1 | k1 | 1 | 2.5959 | 36.6% | 56.8% | 43.3% | 65.8% | 48.9% | 57.0% | -0.7 [-1.9, +0.5] |
| E_seed1 | k2 (main run) | 2 | 2.5957 | 37.2% | 56.0% | 45.1% | 65.8% | 48.7% | 57.7% | 0 |
| E_seed1 | k3_anchored_plain | 3 | 2.5957 | 37.8% | 56.0% | – | – | 48.9% | – | – |
| E_seed1 | k3_anchored_shift | 3 | 24.3657 | 2.4% | 3.5% | 3.0% | 6.2% | 3.1% | 5.0% | -52.7 [-57.5, -47.7] |
| E_seed1 | k3_chained_shift | 3 | 5.4202 | 11.0% | 20.2% | – | – | 16.6% | – | – |

Self-checks: C_seed0: 2-pass self-check 16/16 completions identical to the main run; C_seed1: 2-pass self-check 16/16 completions identical to the main run; E_seed0: 2-pass self-check 16/16 completions identical to the main run; E_seed1: 2-pass self-check 16/16 completions identical to the main run.

![Solve rate against the number of middle-block passes at inference](plots/x1_pass_count.png)

## 2. Where to loop (`where_to_loop`)

Baseline A (28 layers) with layers `start .. start+length-1` run twice. `naive`: the rest of the model receives the second-pass output; `gated`: it receives `h1 + 0.25*(h2 - h1)`. Perplexity on 32 overlap-free held-out windows; Mode 1 on the first 60 `mbpp_dev` tasks (not a test suite). Unlooped baseline: perplexity 2.6342, Mode 1 56.7%. The experiment's own block is start 9, length 10.

**naive: lowest perplexity cells** (406 cells with finite perplexity)

| start | length | layers | perplexity | vs baseline | Mode 1 (dev) |
|---|---|---|---|---|---|
| 12 | 1 | 12-12 | 2.7678 | 1.051x | 51.7% |
| 15 | 1 | 15-15 | 2.7908 | 1.059x | 43.3% |
| 17 | 1 | 17-17 | 2.7925 | 1.060x | 55.0% |
| 12 | 2 | 12-13 | 2.7967 | 1.062x | 46.7% |
| 13 | 1 | 13-13 | 2.7972 | 1.062x | 48.3% |
| 12 | 3 | 12-14 | 2.7982 | 1.062x | – |
| 16 | 1 | 16-16 | 2.7988 | 1.062x | 41.7% |
| 13 | 2 | 13-14 | 2.8056 | 1.065x | 50.0% |

**naive: best Mode 1 cells** (117 cells generated for)

| start | length | perplexity | Mode 1 (dev) |
|---|---|---|---|
| 6 | 1 | 2.8576 | 58.3% |
| 24 | 1 | 2.8648 | 58.3% |
| 26 | 1 | 2.9152 | 58.3% |
| 19 | 4 | 3.0570 | 56.7% |
| 19 | 6 | 3.1544 | 56.7% |
| 7 | 1 | 2.9481 | 55.0% |
| 17 | 1 | 2.7925 | 55.0% |
| 21 | 1 | 2.9338 | 55.0% |

**gated: lowest perplexity cells** (406 cells with finite perplexity)

| start | length | layers | perplexity | vs baseline | Mode 1 (dev) |
|---|---|---|---|---|---|
| 12 | 5 | 12-16 | 2.6388 | 1.002x | – |
| 12 | 4 | 12-15 | 2.6390 | 1.002x | 56.7% |
| 12 | 3 | 12-14 | 2.6397 | 1.002x | – |
| 12 | 2 | 12-13 | 2.6401 | 1.002x | 53.3% |
| 15 | 1 | 15-15 | 2.6411 | 1.003x | 58.3% |
| 17 | 1 | 17-17 | 2.6414 | 1.003x | 56.7% |
| 13 | 1 | 13-13 | 2.6418 | 1.003x | 58.3% |
| 13 | 3 | 13-15 | 2.6419 | 1.003x | – |

**gated: best Mode 1 cells** (115 cells generated for)

| start | length | perplexity | Mode 1 (dev) |
|---|---|---|---|
| 11 | 6 | 2.6423 | 63.3% |
| 3 | 2 | 2.6519 | 61.7% |
| 8 | 4 | 2.6486 | 61.7% |
| 8 | 10 | 2.6542 | 61.7% |
| 3 | 1 | 2.6569 | 60.0% |
| 4 | 1 | 2.6459 | 60.0% |
| 18 | 1 | 2.6452 | 60.0% |
| 7 | 4 | 2.6560 | 60.0% |

What was cut: Mode 1 only for lengths [10, 4, 1, 2, 6, 14]; 37 Mode 1 cells and 0 perplexity cells not run for the 2.4 h budget; 5 cells not generated for because their perplexity was above 8.0x the baseline (shown hatched, not as a score). GPU time used: 2.41 h.

![Where to loop: perplexity and Mode 1 by block start and length (baseline A)](plots/x2_where_to_loop.png)

## 3. Quantization, all five models (`quant_all`)

Pooled solve rate (HumanEval + MBPP test), seed 0; in brackets the change from full precision in percentage points. Outputs live in the standard `results/quant/` layout.

| model | full M1 | full M2 | 8-bit M1 | 8-bit M2 | 8-bit backend | 4-bit M1 | 4-bit M2 | 4-bit backend |
|---|---|---|---|---|---|---|---|---|
| A Baseline | 53.2% | 60.6% | 50.4% (-2.9) | 58.2% (-2.4) | bnb | 40.1% (-13.1) | 53.2% (-7.4) | bnb |
| B Control | 51.3% | 57.7% | 49.2% (-2.1) | 57.0% (-0.7) | bnb | 37.5% (-13.8) | 51.5% (-6.2) | bnb |
| C Loop | 50.4% | 57.0% | 49.4% (-1.0) | 57.5% (+0.5) | bnb | 39.2% (-11.2) | 51.5% (-5.5) | bnb |
| D DCA | 49.2% | 55.3% | 49.6% (+0.5) | 55.3% (+0.0) | bnb | 42.5% (-6.7) | 52.0% (-3.3) | bnb |
| E Loop + DCA | 47.7% | 56.3% | 47.3% (-0.5) | 55.1% (-1.2) | bnb | 37.1% (-10.7) | 51.1% (-5.2) | bnb |

![Quantization drop for all five models](plots/x3_quant_all.png)

## 4. EvalPlus rescoring (`plus_tests`)

Saved final completions of every run rescored with the EvalPlus tests (HumanEval+, MBPP+: base + many more tests per task), in the same sandbox with a longer timeout. `common` = tasks that map onto the plus dataset and whose canonical solution passes its own plus tests in our harness.

| run | suite | mode | tasks (base) | tasks (common) | base, all tasks | base, common | plus, common | change (pp) | excluded |
|---|---|---|---|---|---|---|---|---|---|
| A_naive_loop_seed0 | humaneval | single | 164 | 163 | 30.5% | 30.7% | 25.8% | -4.9 | 1 |
| A_naive_loop_seed0 | mbpp_test | single | 257 | 223 | 47.1% | 51.6% | 45.7% | -5.8 | 34 |
| A_seed0 | humaneval | agent | 164 | 163 | 50.6% | 50.9% | 44.2% | -6.7 | 1 |
| A_seed0 | humaneval | single | 164 | 163 | 40.9% | 41.1% | 36.8% | -4.3 | 1 |
| A_seed0 | mbpp_test | agent | 257 | 223 | 66.9% | 71.3% | 63.2% | -8.1 | 34 |
| A_seed0 | mbpp_test | single | 257 | 223 | 61.1% | 65.0% | 58.3% | -6.7 | 34 |
| B_lr0.5_seed0 | humaneval | agent | 164 | 163 | 46.3% | 46.6% | 39.9% | -6.7 | 1 |
| B_lr0.5_seed0 | humaneval | single | 164 | 163 | 39.0% | 39.3% | 33.1% | -6.1 | 1 |
| B_lr0.5_seed0 | mbpp_test | agent | 257 | 223 | 66.5% | 71.7% | 64.6% | -7.2 | 34 |
| B_lr0.5_seed0 | mbpp_test | single | 257 | 223 | 59.5% | 65.0% | 58.3% | -6.7 | 34 |
| B_lr0.5_seed1 | humaneval | agent | 164 | 163 | 45.7% | 46.0% | 38.7% | -7.4 | 1 |
| B_lr0.5_seed1 | humaneval | single | 164 | 163 | 38.4% | 38.7% | 31.9% | -6.7 | 1 |
| B_lr0.5_seed1 | mbpp_test | agent | 257 | 223 | 64.2% | 70.0% | 63.2% | -6.7 | 34 |
| B_lr0.5_seed1 | mbpp_test | single | 257 | 223 | 56.8% | 62.8% | 57.0% | -5.8 | 34 |
| B_seed0 | humaneval | agent | 164 | 163 | 44.5% | 44.8% | 38.7% | -6.1 | 1 |
| B_seed0 | humaneval | single | 164 | 163 | 37.8% | 38.0% | 31.9% | -6.1 | 1 |
| B_seed0 | mbpp_test | agent | 257 | 223 | 66.1% | 71.3% | 64.6% | -6.7 | 34 |
| B_seed0 | mbpp_test | single | 257 | 223 | 59.9% | 65.0% | 58.7% | -6.3 | 34 |
| B_seed1 | humaneval | agent | 164 | 163 | 47.6% | 47.9% | 41.1% | -6.7 | 1 |
| B_seed1 | humaneval | single | 164 | 163 | 37.8% | 38.0% | 32.5% | -5.5 | 1 |
| B_seed1 | mbpp_test | agent | 257 | 223 | 65.4% | 70.9% | 65.5% | -5.4 | 34 |
| B_seed1 | mbpp_test | single | 257 | 223 | 58.0% | 63.7% | 58.7% | -4.9 | 34 |
| B_seed2 | humaneval | agent | 164 | 163 | 43.3% | 43.6% | 37.4% | -6.1 | 1 |
| B_seed2 | humaneval | single | 164 | 163 | 37.2% | 37.4% | 31.9% | -5.5 | 1 |
| B_seed2 | mbpp_test | agent | 257 | 223 | 65.8% | 70.9% | 64.1% | -6.7 | 34 |
| B_seed2 | mbpp_test | single | 257 | 223 | 58.4% | 63.7% | 58.3% | -5.4 | 34 |
| C_seed0 | humaneval | agent | 164 | 163 | 43.9% | 44.2% | 36.8% | -7.4 | 1 |
| C_seed0 | humaneval | single | 164 | 163 | 38.4% | 38.7% | 31.9% | -6.7 | 1 |
| C_seed0 | mbpp_test | agent | 257 | 223 | 65.4% | 70.4% | 64.1% | -6.3 | 34 |
| C_seed0 | mbpp_test | single | 257 | 223 | 58.0% | 63.7% | 57.8% | -5.8 | 34 |
| C_seed1 | humaneval | agent | 164 | 163 | 44.5% | 44.8% | 39.3% | -5.5 | 1 |
| C_seed1 | humaneval | single | 164 | 163 | 34.8% | 35.0% | 30.7% | -4.3 | 1 |
| C_seed1 | mbpp_test | agent | 257 | 223 | 65.4% | 70.4% | 64.6% | -5.8 | 34 |
| C_seed1 | mbpp_test | single | 257 | 223 | 57.2% | 62.8% | 58.3% | -4.5 | 34 |
| C_seed2 | humaneval | agent | 164 | 163 | 45.1% | 45.4% | 38.0% | -7.4 | 1 |
| C_seed2 | humaneval | single | 164 | 163 | 37.2% | 37.4% | 31.9% | -5.5 | 1 |
| C_seed2 | mbpp_test | agent | 257 | 223 | 65.8% | 71.3% | 63.7% | -7.6 | 34 |
| C_seed2 | mbpp_test | single | 257 | 223 | 57.6% | 63.2% | 57.0% | -6.3 | 34 |
| D_seed0 | humaneval | agent | 164 | 163 | 42.1% | 42.3% | 36.8% | -5.5 | 1 |
| D_seed0 | humaneval | single | 164 | 163 | 37.8% | 38.0% | 32.5% | -5.5 | 1 |
| D_seed0 | mbpp_test | agent | 257 | 223 | 63.8% | 69.1% | 62.3% | -6.7 | 34 |
| D_seed0 | mbpp_test | single | 257 | 223 | 56.4% | 61.0% | 56.1% | -4.9 | 34 |
| D_seed1 | humaneval | agent | 164 | 163 | 45.1% | 45.4% | 38.7% | -6.7 | 1 |
| D_seed1 | humaneval | single | 164 | 163 | 39.6% | 39.9% | 34.4% | -5.5 | 1 |
| D_seed1 | mbpp_test | agent | 257 | 223 | 63.8% | 68.6% | 62.3% | -6.3 | 34 |
| D_seed1 | mbpp_test | single | 257 | 223 | 56.8% | 60.5% | 56.1% | -4.5 | 34 |
| E_seed0 | humaneval | agent | 164 | 163 | 42.7% | 42.9% | 36.2% | -6.7 | 1 |
| E_seed0 | humaneval | single | 164 | 163 | 34.8% | 35.0% | 29.4% | -5.5 | 1 |
| E_seed0 | mbpp_test | agent | 257 | 223 | 65.0% | 70.0% | 64.1% | -5.8 | 34 |
| E_seed0 | mbpp_test | single | 257 | 223 | 56.0% | 60.5% | 54.7% | -5.8 | 34 |
| E_seed1 | humaneval | agent | 164 | 163 | 45.1% | 45.4% | 38.7% | -6.7 | 1 |
| E_seed1 | humaneval | single | 164 | 163 | 37.2% | 37.4% | 31.9% | -5.5 | 1 |
| E_seed1 | mbpp_test | agent | 257 | 223 | 65.8% | 71.3% | 65.0% | -6.3 | 34 |
| E_seed1 | mbpp_test | single | 257 | 223 | 56.0% | 60.5% | 57.0% | -3.6 | 34 |
| E_seed2 | humaneval | agent | 164 | 163 | 45.7% | 46.0% | 38.0% | -8.0 | 1 |
| E_seed2 | humaneval | single | 164 | 163 | 39.6% | 39.9% | 33.1% | -6.7 | 1 |
| E_seed2 | mbpp_test | agent | 257 | 223 | 65.0% | 70.4% | 63.7% | -6.7 | 34 |
| E_seed2 | mbpp_test | single | 257 | 223 | 58.0% | 62.8% | 56.5% | -6.3 | 34 |

**Ranking, pooled Mode 2 over the common tasks, mean over seeds**

| model | seeds | base tests | rank (base) | plus tests | rank (plus) |
|---|---|---|---|---|---|
| A | 1 | 62.7% | 1 | 55.2% | 1 |
| B_lr0.5 | 2 | 60.5% | 2 | 53.5% | 3 |
| B | 3 | 60.2% | 3 | 53.9% | 2 |
| C | 3 | 59.8% | 4 | 53.1% | 4 |
| E | 3 | 59.7% | 5 | 53.0% | 5 |
| D | 2 | 58.3% | 6 | 51.9% | 6 |

Validation `humaneval`: experiment = plus_tests, suite = humaneval, plus_dataset = evalplus/humanevalplus, fingerprint = 95a82691d5e323df, timeout_s = 60.0, n_ours = 164, n_plus = 164, n_id_overlap = 164, n_ours_not_in_plus = 0, n_plus_not_in_ours = 0, n_unmappable = 0, n_validated = 164.

Validation `mbpp_test`: experiment = plus_tests, suite = mbpp_test, plus_dataset = evalplus/mbppplus, fingerprint = f714ef8a2ef367aa, timeout_s = 60.0, n_ours = 257, n_plus = 378, n_id_overlap = 224, n_ours_not_in_plus = 33, n_plus_not_in_ours = 154, n_unmappable = 0, n_validated = 224.

![Base tests against EvalPlus tests](plots/x4_plus_tests.png)

## 5. Early exit on the gate (`early_exit`)

A token whose gate magnitude |g| is below the threshold skips pass two: the coda gets its pass-one state and later tokens see its pass-one key/values in the pass-two attention (what a real implementation would have; simulated exactly, so nothing is actually faster here). Thresholds are quantiles of |g| on `mbpp_dev` generations. Average layer passes = one-pass count + middle-block layers x share of tokens that ran pass two, over prompt and generated tokens. `gate_zero` is the no-saving variant (everything computed, g set to 0).

**C_seed0** (alpha 0.1943; |g| on mbpp_dev: median 0.0891, 5th-95th percentile 0.0088-0.1736, 17297 tokens)

| variant | threshold on abs(g) | target skip | actual skip (Mode 1) | avg layer passes / token | M1 HumanEval | M1 MBPP | M2 HumanEval | M2 MBPP | M1 pooled | M2 pooled |
|---|---|---|---|---|---|---|---|---|---|---|
| no exit (main run) | – | 0% | 0.0% | 38 | 38.4% | 58.0% | 43.9% | 65.4% | 50.4% | 57.0% |
| q10 | 0.01560 | 10% | 13.7% | 36.63 | 37.8% | 58.0% | – | – | 50.1% | – |
| q25 | 0.04008 | 25% | 29.8% | 35.02 | 37.2% | 57.6% | 42.7% | 65.4% | 49.6% | 56.5% |
| q50 | 0.08914 | 50% | 53.7% | 32.63 | 36.6% | 56.8% | 43.3% | 65.8% | 48.9% | 57.0% |
| q75 | 0.13731 | 75% | 75.6% | 30.44 | 38.4% | 57.6% | 45.1% | 66.5% | 50.1% | 58.2% |
| q90 | 0.16457 | 90% | 89.8% | 29.02 | 37.2% | 58.0% | – | – | 49.9% | – |
| q50_gate_zero | 0.08914 | 50% | 53.6% | 38.00 | 37.8% | 57.6% | – | – | 49.9% | – |
| all skipped (= 1 pass, pass_sweep) | – | 100% | 100.0% | 28 | 39.6% | 59.5% | 46.3% | 66.5% | 51.8% | 58.7% |

**E_seed0** (alpha 0.0006; |g| on mbpp_dev: median 0.0000, 5th-95th percentile 0.0000-0.0000, 17010 tokens)

| variant | threshold on abs(g) | target skip | actual skip (Mode 1) | avg layer passes / token | M1 HumanEval | M1 MBPP | M2 HumanEval | M2 MBPP | M1 pooled | M2 pooled |
|---|---|---|---|---|---|---|---|---|---|---|
| no exit (main run) | – | 0% | 0.0% | 38 | 34.8% | 56.0% | 42.7% | 65.0% | 47.7% | 56.3% |
| q10 | 0.00000 | 10% | 13.8% | 36.62 | 35.4% | 56.0% | – | – | 48.0% | – |
| q25 | 0.00000 | 25% | 30.1% | 34.99 | 35.4% | 56.0% | 43.3% | 64.2% | 48.0% | 56.1% |
| q50 | 0.00000 | 50% | 54.4% | 32.56 | 34.8% | 55.6% | 42.7% | 64.2% | 47.5% | 55.8% |
| q75 | 0.00000 | 75% | 77.4% | 30.26 | 34.8% | 55.3% | 43.3% | 63.0% | 47.3% | 55.3% |
| q90 | 0.00000 | 90% | 91.3% | 28.87 | 35.4% | 56.0% | – | – | 48.0% | – |
| q50_gate_zero | 0.00000 | 50% | 54.1% | 38.00 | 35.4% | 55.3% | – | – | 47.5% | – |
| all skipped (= 1 pass, pass_sweep) | – | 100% | 100.0% | 28 | 36.0% | 56.0% | 45.1% | 63.8% | 48.2% | 56.5% |

![Early exit: solve rate against average layer passes per token](plots/x5_early_exit.png)

## 6. Third seed (`seed2`)

Seed 2 replicates use the main trainer and layout (`results/runs/<config>_seed2`), so the main report also picks them up. Pooled Mode 2 solve rate per seed.

| model | seed 0 | seed 1 | seed 2 | mean seeds 0-1 | mean all seeds | range (pp) |
|---|---|---|---|---|---|---|
| B Control | 57.7% | 58.4% | 57.0% | 58.1% | 57.7% | 1.4 |
| C Loop | 57.0% | 57.2% | 57.7% | 57.1% | 57.3% | 0.7 |
| D DCA | 55.3% | 56.5% | – | 55.9% | 55.9% | 1.2 |
| E Loop + DCA | 56.3% | 57.7% | 57.5% | 57.0% | 57.2% | 1.4 |

- `control`: config B, run `results/runs/B_seed2`, lr_scale 1.0.
- `top1`: config C, run `results/runs/C_seed2`, lr_scale 1.0.
- `top2`: config E, run `results/runs/E_seed2`, lr_scale 0.5.

![Pooled Mode 2 solve rate per seed, with the third seed](plots/x6_seed2.png)

## 7. Smaller model (`size_0p5b`)

Control and winner retrained on Qwen2.5-Coder-0.5B (24 layers; prelude 0-7, block 8-15, coda 16-23), same token budget, seed 0, plus the untrained 0.5B baseline.

| model | size | clean ppl | M1 HumanEval | M1 MBPP | M2 HumanEval | M2 MBPP | M1 pooled | M2 pooled | M2 pooled vs B same size (pp, 95%) |
|---|---|---|---|---|---|---|---|---|---|
| A Baseline | 1.5B (main, seed 0) | 2.6095 | 40.9% | 61.1% | 50.6% | 66.9% | 53.2% | 60.6% | +2.9 [-0.5, +6.4] |
| A Baseline | 0.5B | 3.2434 | 28.7% | 48.2% | 29.3% | 49.8% | 40.6% | 41.8% | +1.2 [-1.9, +4.5] |
| B Control | 1.5B (main, seed 0) | 2.5833 | 37.8% | 59.9% | 44.5% | 66.1% | 51.3% | 57.7% | 0 |
| B Control | 0.5B | 3.2071 | 26.2% | 45.9% | 28.0% | 48.6% | 38.2% | 40.6% | 0 |
| C Loop | 1.5B (main, seed 0) | 2.5810 | 38.4% | 58.0% | 43.9% | 65.4% | 50.4% | 57.0% | -0.7 [-3.1, +1.7] |
| C Loop | 0.5B | 3.2056 | 26.8% | 45.5% | 29.3% | 49.0% | 38.2% | 41.3% | +0.7 [-1.2, +2.6] |

![Model size: 1.5B against 0.5B](plots/x7_size.png)

## 8. Gate only (`gate_only`)

Loop model C trained with no LoRA modules at all, so only the gate (`w`, `b`, `alpha`) learns. This is the same function as C with LoRA frozen at its zero init. It separates "a second pass through unchanged layers helps" from "the layers adapted to being looped".

| model | trained | added params | clean ppl | M1 HumanEval | M1 MBPP | M2 HumanEval | M2 MBPP | M1 pooled | M2 pooled | M2 pooled vs A (pp, 95%) | M2 pooled vs C |
|---|---|---|---|---|---|---|---|---|---|---|---|
| A Baseline | nothing | 0 | 2.6095 | 40.9% | 61.1% | 50.6% | 66.9% | 53.2% | 60.6% | 0 | +3.6 [+0.2, +6.9] |
| C gate only | gate only | 1538 | 2.6088 | 42.7% | 59.9% | 51.8% | 67.3% | 53.2% | 61.3% | +0.7 [-1.0, +2.4] | +4.3 [+1.2, +7.6] |
| B Control (seed 0) | LoRA | 6594560 | 2.5833 | 37.8% | 59.9% | 44.5% | 66.1% | 51.3% | 57.7% | -2.9 [-6.4, +0.5] | +0.7 [-1.7, +3.1] |
| C Loop (seed 0) | LoRA + gate | 6596098 | 2.5810 | 38.4% | 58.0% | 43.9% | 65.4% | 50.4% | 57.0% | -3.6 [-6.9, -0.2] | 0 |

![Extra trained models next to the main five (seed 0)](plots/x8_extra_models.png)

## 9. Double budget (`double_budget`)

Fresh runs with 2 x TOKENS_PER_RUN (102.4M tokens; the corpus has 130M, so nothing repeats). The cosine schedule depends on the total, so the halfway checkpoint of the 2x run has seen the same data as the 1x run but at higher learning rates; it is not a reproduction of the 1x run.

_Not run: cut from the queue at the user's request on 2026-12-04 (DEVIATIONS 38)._

## 10-11. Sixth and seventh model (`dca_qkv`, `two_gate`)

Sixth model `D_qkv`: three separate DCA-lite mixes feed the attention's query, key and value projections; residual and MLP path use the plain stream. Seventh model `C_two_gate`: one gate per pass, `x1 = h0 + (1 - d1)*(block(h0) - h0)`, `x2 = x1 + g2*(block(x1) - x1)`. Seed 0 each, same budget.

_Not run: cut from the queue at the user's request on 2026-12-04 (DEVIATIONS 38)._

