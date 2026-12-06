# Loop x DCA Lab: Experiment Spec

## 1. Goal

Answer one question with real code tests:

> On one small open code model, upgraded by continued training on a single consumer GPU, which architecture codes best: a looped middle block, DCA-style cross-layer routing, or both together?

The output feeds a blog post. It needs clean numbers, a few charts, and per-token traces for an interactive figure.

## 2. Non-goals

- No pretraining from scratch.
- No MoE, no new benchmarks, no hyperparameter search beyond what this spec lists.
- No cloud GPUs, no paid APIs. Everything runs on the local GPU.

## 3. Environment and guardrails

- **Hardware:** one CUDA GPU with at least 12 GB VRAM (target: RTX 4070 Ti). Phase 0 verifies this. If there is no such GPU, write `BLOCKED.md` explaining what is missing and stop. Do not fall back to CPU or MPS.
- **Scope:** work only inside this repo directory. Do not push to any remote. Do not delete anything outside the repo.
- **Network:** Hugging Face and package downloads are allowed. Nothing else is needed.
- **Untrusted code:** model-generated code runs only inside the sandbox in section 8.4. Never `exec` it in the main process.
- **One GPU, one job:** all GPU work goes through the job queue (section 12). Never start two GPU jobs at once.
- **Disk:** save only trainable parameters (LoRA plus new modules), never full model copies. Keep total checkpoints under 30 GB.
- **GPU time cap:** 45 GPU-hours total. If the plan will exceed it, cut in this order: seed 1 runs, then quantization, then diagnostics. Never cut the control run.

## 4. Base model

- **Primary:** `Qwen/Qwen2.5-Coder-1.5B` (base, not Instruct). 28 layers, Apache 2.0.
- **Fallback:** `Qwen/Qwen2.5-Coder-0.5B` (base). 24 layers, Apache 2.0.
- Verify the model card, layer count and license at the start. Use the fallback only if the Phase 3 probe shows the primary cannot fit a training run in memory or in the time budget.
- Load in bf16.

**Block split** (0-indexed layers, N = layer count):

| Part | 28-layer model | 24-layer model | Runs |
|---|---|---|---|
| Prelude | 0 to 8 | 0 to 7 | once |
| Middle block | 9 to 18 | 8 to 15 | once, or twice when looped |
| Coda | 19 to 27 | 16 to 23 | once |

Looping the 28-layer model gives 38 layer passes per token, about 36% more compute.

## 5. The five models

| ID | Name | Loop | Residual in middle block | Trained |
|---|---|---|---|---|
| A | Baseline | no | plain | no |
| B | Control | no | plain | yes |
| C | Loop | yes | plain + damp gate | yes |
| D | DCA | no | DCA-lite routing | yes |
| E | Loop + DCA | yes | DCA-lite routing + damp gate | yes |

B exists so that every gain is measured against "the same extra training with no architecture change."

### 5.1 Rules shared by B, C, D, E

- **Trainable parameters:** LoRA rank 16 (alpha 32, no dropout) on every linear projection (attention q, k, v, o and all MLP projections) of the middle-block layers, plus all new modules (gate, DCA-lite). Everything else is frozen.
- **Weight tying:** in looped models the same layers and the same LoRA weights are used on both passes.
- **Same everything else:** same data, same data order, same token budget, same optimizer and schedule, seeds 0 and 1.
- **Identity at init:** at step 0 every trained model must produce the same logits as A (max absolute logit difference under 1e-2 in bf16 on a fixed batch). This is a required test.

### 5.2 Loop with damp gate (C)

Let `h1` be the stream after the first pass through the middle block, and `h2` the stream after running the block again on `h1`.

```
g  = alpha * sigmoid(w . RMSNorm(h1) + b)      # one scalar per token
x2 = h1 + g * (h2 - h1)                        # coda receives x2
```

- `w` is a vector of size d_model, init zeros. `b` init 0. `alpha` is a single learned scalar, init 0.
- With `alpha = 0` the second pass is ignored, which gives exact identity at init.
- This is a simplified form of Z.ai's gate (one gate on the second pass instead of one per pass). Note this in `DEVIATIONS.md` wording for the blog.

### 5.3 DCA-lite (D)

Applied at the input of every middle-block layer. Keep a history list `S = [s_0, ..., s_m]`, where `s_0` is the stream entering the block and `s_m` is the current stream.

```
a_j     = tanh(u_j . RMSNorm(s_m) + c_j)       # one scalar per token, for each j < m
mix     = s_m + sum_j a_j * (s_j - s_m)
s_{m+1} = mix + Layer(mix)                     # Layer returns its residual update
```

- `u_j` (size d_model) and `c_j` (scalar) are per layer and per history slot, all init 0, so `mix = s_m` at init.
- `c_j` is the static learned weight and `u_j` is the input-dependent part. This is the core of DeepCrossAttention's dynamic layer routing.
- It is a simplification: full DCA builds separate mixes for query, key and value. That split is stretch goal S1 only.

### 5.4 Loop + DCA (E)

C and D together, with one history that runs across both passes. During pass two, a layer's history contains `s_0`, every pass-one state, and the pass-two states so far. So pass two can read specific pass-one layers directly.

- DCA-lite parameters are separate for pass one and pass two (they are tiny). LoRA stays tied.
- The damp gate from 5.2 is still applied at the block exit.

## 6. Data

- **Training corpus:** permissively licensed Python source. Verify availability and license, then pick the first that works: `code_search_net` (python), `codeparrot/codeparrot-clean`, `bigcode/the-stack-smol` (python, gated). Record the choice.
- **Held-out split:** 1% of the corpus, fixed by hash, used only for perplexity and traces.
- **Contamination filter:** drop any training file that contains a function name plus signature from any HumanEval or MBPP task. Log how many were dropped.
- Tokenize once and cache to disk.

## 7. Training

- Objective: next-token cross-entropy.
- AdamW, betas (0.9, 0.95), weight decay 0.0. LR 1e-4 for LoRA, 1e-3 for gate and DCA-lite parameters. 200 warmup steps, cosine decay to 10%.
- Sequence length 1024, effective batch 16 sequences via gradient accumulation, bf16 autocast, gradient clipping 1.0. Use gradient checkpointing if memory requires it.
- **Token budget:** set once in Phase 3. Measure training throughput for model E (the slowest) and choose `TOKENS_PER_RUN` so E finishes in about 3.5 GPU-hours. Every trained run uses exactly that many tokens.
- Save trainable parameters every 30 minutes and at the end. Runs must resume from the last save.
- Log loss, gate statistics (mean and percentiles of `g`), and DCA weight norms.
- **Run order:** seed 0 for B, C, D, E, then seed 1 for B, C, D, E. Evaluate each run right after it finishes, so partial results exist early.

No tuning. If a run diverges, halve both learning rates for that model, rerun once, and record it in `DEVIATIONS.md`.

## 8. Evaluation

### 8.1 Suites

- **HumanEval:** 164 Python tasks with hidden unit tests.
- **MBPP (sanitized), test split:** verify the task count on load.
- **Dev set:** MBPP train and validation splits. All prompt design happens here. Never look at test-suite results while designing prompts.

### 8.2 Mode 1: single shot

- Greedy decoding, max 384 new tokens, stop at the first top-level `def`, `class`, `if __name__`, or `print(` after the function body.
- Metric: pass@1 on the full hidden tests.

### 8.3 Mode 2: agent loop (headline metric)

A small test-and-repair agent, the same for every model:

1. Generate a solution (same as Mode 1).
2. Run it against the **visible tests only** (docstring examples for HumanEval, the first assert for MBPP).
3. If it fails, build a repair prompt containing the task, the failed attempt, and the error output (truncated to 400 characters), then generate again.
4. Stop after a pass or after 3 repair rounds.
5. Score the final attempt on the **full hidden tests**.

- The repair prompt is completion-style, since this is a base model. Design it on the dev set, then freeze it in `PLAN_LOCK.md` before any trained model is evaluated.
- Metric: solve rate, plus mean attempts used.
- Tasks with no visible test get one attempt and are still counted.

### 8.4 Sandbox for generated code

- Run each attempt in a separate subprocess with a 10 second timeout, a temporary working directory, and a memory limit.
- Prefer a Docker container with no network if Docker is available. Otherwise use a restricted subprocess and say so in `RESULTS.md`.
- Execution runs on CPU and can be parallel across tasks.

### 8.5 Other metrics, per model

- Held-out perplexity.
- Tokens per second (batch 1, greedy, 256 new tokens, 20 fixed prompts, after warmup).
- Peak inference VRAM.
- Added parameter count and layer passes per token.

### 8.6 Statistics

- Save per-task pass or fail for every model, seed and mode.
- Report the mean over seeds.
- For each of C, D, E against B: paired bootstrap over tasks, 10,000 resamples, 95% interval on the difference. Flag a difference as real only if the interval excludes zero.

## 9. Quantization footnote

- Take A and the best of C, D, E by Mode 2 solve rate.
- Quantize weights to 8-bit and 4-bit. Use bitsandbytes if it works with the custom forward pass, otherwise implement per-channel round-to-nearest in torch. New modules stay in bf16.
- Run Mode 1 and Mode 2. Report the drop from full precision for each model.

## 10. Diagnostics (no training)

- **Naive loop:** model A with the middle block run twice and no gate. Evaluate Mode 1 and perplexity. This shows why the gate is needed.
- **Traces:** for 50 held-out code snippets (under 200 tokens each), save per-token gate values `g` for C and E, and DCA-lite weights for D and E, as JSON in `results/traces/`. Include the token strings.

## 11. Outputs

- `results/runs/<model>_seed<k>/`: config, training log, trainable parameters, per-task eval JSON.
- `results/summary.json` and `RESULTS.md`: one table with every model and metric, the bootstrap comparisons, and the quantization table.
- `results/plots/` as SVG and PNG:
  1. Solve rate by model, single shot next to agent loop, with error bars.
  2. Solve rate against tokens per second, one point per model.
  3. Peak VRAM and added parameters by model.
  4. Quantization drop, baseline against the winner.
  5. Gate value by token type (keywords, identifiers, punctuation, numbers, whitespace).
- `STATUS.md`: short running log, one line per milestone.
- `DEVIATIONS.md`: every place the work departed from this spec, and why.

## 12. Repo layout and interfaces

```
lab/
  model/      wrapper.py (LoopDCAModel), gate.py, dca.py, configs.py
  data/       prepare.py, loader.py
  train/      train.py, probe.py
  eval/       suites.py, generate.py, agent_loop.py, sandbox.py, metrics.py
  quant/      quantize.py
  report/     aggregate.py, stats.py, plots.py, traces.py
  queue/      queue.py (file-locked GPU job queue), jobs.yaml
tests/
results/
```

Fixed interfaces, so parallel work fits together:

- `build_model(config_id: str, seed: int) -> LoopDCAModel` for `config_id` in A, B, C, D, E, plus `A_naive_loop`.
- `LoopDCAModel.forward(input_ids, labels=None, return_traces=False)` returns logits, loss, and optional traces.
- `LoopDCAModel.generate_batch(prompts: list[str], max_new_tokens: int, stop: list[str]) -> list[str]`.
- `train(config_id, seed, tokens_per_run, out_dir)`: resumable.
- `evaluate(model, mode: "single" | "agent", suite) -> dict` with per-task results.
- `python -m lab.queue run` executes every pending job in `jobs.yaml` one at a time and marks each done.

`LoopDCAModel` wraps the Hugging Face model and calls its layers directly in a custom forward pass. Do not copy or reimplement the layers.

## 13. Phases

**Phase 0: environment (lead).** Check GPU, disk, Python, CUDA. Create the venv and repo skeleton. Download the model.

**Phase 1: parallel build (four subagents, disjoint directories).**

| Subagent | Owns | Done when |
|---|---|---|
| Model | `lab/model/` | Acceptance tests 1 to 4 pass |
| Data and training | `lab/data/`, `lab/train/`, `lab/queue/` | A 200-step run on B trains, saves, resumes |
| Evaluation | `lab/eval/` | Baseline A scores on a 20-task smoke set in both modes, sandbox works |
| Reporting | `lab/report/`, `lab/quant/` | Plots and tables render from fake results |

**Phase 2: integration (lead).** Merge, run all acceptance tests. No GPU training before they pass.

**Phase 3: pilot and lock (lead).** Evaluate A fully in both modes. Finalize the repair prompt on the dev set. Run the throughput probe. Write `PLAN_LOCK.md` with model choice, `TOKENS_PER_RUN`, frozen prompts, and the estimated total GPU-hours.

**Phase 4: main runs.** Start the queue in the background. While the GPU trains, subagents finish quantization code, the trace exporter, and plots. One fresh subagent reviews the code for eval leakage and unfair comparisons and reports findings before seed 1 starts.

**Phase 5: quantization and diagnostics.**

**Phase 6: report.** Build `RESULTS.md`, plots and traces. List the three most important findings and anything that looks suspicious.

## 14. Acceptance tests

1. Wrapper with config A matches the plain Hugging Face model's logits.
2. B, C, D, E match A's logits at init (section 5.1).
3. Gradients reach every new parameter and every LoRA parameter, and nothing else.
4. C and E run 38 layer passes (or 32 on the fallback), and A, B, D run 28 (or 24).
5. Training resumes from a checkpoint with identical loss on the next step.
6. A tiny overfit test: each trained config drives loss down on 8 sequences.
7. The sandbox kills an infinite loop and blocks a write outside its temp directory.
8. Baseline A's Mode 1 score is within a few points of published numbers for this model, or the gap is explained.

## 15. Stretch goals (only if under budget)

- S1: full DCA with separate query, key and value mixes, as a sixth model.
- S2: a third seed for the top two models.
- S3: Z.ai's two-gate form for C.

## 16. Working rules

- Do not stop to ask questions. Make the reasonable choice, record it in `DEVIATIONS.md`, and continue.
- Stop only for: no usable GPU, a required download that is impossible, or a result that suggests a bug in the comparison itself.
- If a step fails three times, record it, skip it, and continue with the rest.
- Never tune anything on HumanEval or MBPP test results.
- Report negative and null results exactly as they are. A clean "no difference" is a valid outcome.
