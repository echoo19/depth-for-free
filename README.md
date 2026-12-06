# Depth for Free

I bolted Z.ai's looped transformer and Google's DeepCrossAttention onto a small coding model, on one consumer GPU, to see if it would get better at writing code. It didn't.

This is the code and every result behind my blog post, **[Depth for Free](https://www.jakekang.dev/blog/depth-for-free)**.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/leaderboard-dark.png">
  <img src="docs/leaderboard-light.png" alt="Leaderboard of the six models: share of 421 coding tasks solved, difference from the control, and speed">
</picture>

## Results

421 Python problems from HumanEval and MBPP, each solved with a write, test and fix loop.

| Model | Solved | vs control | Tokens/s | Weights |
|---|---|---|---|---|
| Baseline, untrained | 60.6% | | 60.5 | [Qwen2.5-Coder-1.5B](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) |
| Control, same training with no new parts | 58.1% | | 59.9 | [control](https://huggingface.co/jke-kang/depth-for-free-B-control-seed0) |
| Loop | 57.1% | −1.0 [−3.0, +1.1] | 42.1 | [loop](https://huggingface.co/jke-kang/depth-for-free-C-loop-seed0) |
| DCA-lite | 55.9% | −2.1 [−5.3, +1.0] | 51.4 | [dca-lite](https://huggingface.co/jke-kang/depth-for-free-D-dca-lite-seed0) |
| Loop + DCA | 57.0% | −1.1 [−3.4, +1.2] | 32.8 | [loop-dca](https://huggingface.co/jke-kang/depth-for-free-E-loop-dca-seed0) |

Every interval includes zero, so nothing beat the control. The control didn't beat the untrained model either. Full tables are in [RESULTS.md](RESULTS.md).

The weights aren't regular LoRA adapters, so each one comes with its own loader file.

## What's in it

- **`lab/model`:** the five models. A looped middle block with a gate, DCA-lite routing, and both together.
- **`lab/data` and `lab/train`:** the training corpus and the training loop. Same data, same order and 51.2M tokens for every run.
- **`lab/eval`:** HumanEval and MBPP, single shot and test-and-repair, with a sandbox for the generated code.
- **`results/`:** every answer each model wrote, the training logs, per-token gate values and the plots.
- **`interactive/`:** the leaderboard at the top of the post.
- **`docs/`:** the spec, the plan I locked before scoring any trained model, and every change after that.

## By the numbers

- 1 RTX 4070 Ti (12 GB), 67.5 GPU-hours and about 10 kWh
- 17 training runs (1 diverged) and 824.7M training tokens
- 61,874 generations and 78,422 sandbox runs

Developed by Jake Kang with the assistance of Claude Code (Fable 5.2) and Codex (GPT 6.2 Astra).

## Run it

I ran it on Windows 11 with Python 3.12 and a 12 GB CUDA GPU.

```sh
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python -m lab.data.prepare                                  # build the training corpus
python scripts/run_train.py --config C --seed 0             # train one model, about 3 hours
python -m lab.eval.run_eval --config C --seed 0 --metrics   # both suites, both modes
python -m lab.report.aggregate                              # tables and plots
```

Configs are `A` baseline, `B` control, `C` loop, `D` DCA-lite and `E` loop + DCA. My results are checked in, so move `results/` aside to start clean.

## Links

- [Blog post](https://www.jakekang.dev/blog/depth-for-free)
- [The 4 trained models on Hugging Face](https://huggingface.co/jke-kang)
- [Base model](https://huggingface.co/Qwen/Qwen2.5-Coder-1.5B) and [training data](https://huggingface.co/datasets/codeparrot/codeparrot-clean)
- [Z.ai's GLM-5.4 post](https://z.ai/blog/glm-5.4) and [Google's DeepCrossAttention post](https://research.google/blog/supercharging-transformer-residual-connections/)

## License

Apache 2.0, same as the base model.
