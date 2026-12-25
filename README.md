# How Dio 3.5 was made

The code, the kernels and the raw results behind [Dio 3.5 Unleashed](https://huggingface.co/rmb707/Dio-3.5-Unleashed), a 30B model for game work that runs on one 12 GB graphics card. The same story with pictures is on [norfbay.ai](https://norfbay.ai/results/making).

## The short version

1. **Measure what squeezing costs.** `training/unsqueeze_base.py` turns a 2-bit file back into weights a trainer can load. In the most squeezed layers the error was 33 to 39% of the size of the weights. The distance to the full model was seven times larger on 3D and game work than on general text.
2. **Repair it.** `training/train.py`, stage 1: the squeezed model learns to give the same next-token probabilities as the full one. The gap closed by 25% (KL divergence from 0.0719 to 0.0539 on held-out text).
3. **Practice.** Stage 2 of the same script: 20 steps with 8 tries each. `training/verify_sandbox.py` checks every try: 3D scenes in headless Chrome, Python against tests, shaders and Godot, Roblox and Blender scripts against rules, Rust with its compiler where one was installed, math against the answer. The full model then reads the exact error and teaches him token by token (SDPO). Overlong answers are penalized (DAPO).
4. **Keep only the skill.** `training/keep_the_skill.py`: a better squeezed base came out (GSQ-RCO), and the repair fit only the old one. So we subtract the adapter before practice from the adapter after it. The difference is about 6% of its size. The strongest directions of each matrix, 15 or 16 of them, hold 85% of that. The uncensored adapter takes the 16th place where it has a site.
5. **Make the card faster.** `engine/llama-cpp-rtx30.patch`: six CUDA kernels for 1 to 3-bit weights in small batches, which is what a draft model produces.

In the scripts, "v3" is Dio before step 4, and 3.5 is Dio after it.

## The files

| Folder | What is in it |
|---|---|
| `training/` | In order: `build_corpus.py`, `build_tasks.py`, `unsqueeze_base.py`, `train.py`, `export_adapter.py`, `keep_the_skill.py`, `name_the_file.py` |
| `engine/` | The patch for llama.cpp |
| `benchmarks/` | The scripts for the long texts, the contests and the cost of the adapter |
| `receipts/` | One line for each problem, with the full answer. `before` is the same squeezed model without our training. |

The training text itself is not here, so the first two scripts show what we did but can't be run as they are. `keep_the_skill.py` can: from the same three files it gives the released adapter again, up to 8-bit rounding (0.04% apart).

## The kernels

For NVIDIA cards of the RTX 30 series (`sm_86`). The patch applies to llama.cpp `1e448e4` and to `b13707`. [GitHub builds it](https://github.com/rmb707/dio/actions/workflows/engine.yml) for Windows and Linux with CUDA 13.5, with and without our kernels, and you can download the results there when you are signed in. We use it on Windows. The Linux build compiles, but we have not run it on a card yet.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 1e448e4
git apply ../engine/llama-cpp-rtx30.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build --config Release
```

Dio 3.5 on one RTX 3080 Ti, both engines from that workflow, in tokens a second:

| | Stock | Our kernels | |
|---|---|---|---|
| Short question | 42 | 45 | +8% |
| After 7,000 tokens of code | 40 | 41 | +4% |
| Short question, with the draft model | 44 | 49 | +13% |
| After 7,000 tokens of code, with the draft model | 48 | 57 | +17% |

These are medians. The first two rows are the ones to trust: six runs each, with the engines taking turns. With the draft model there are three runs each, the text differs from run to run, and so does the number of good guesses, so a part of that gain is luck. The runs are in `receipts/speed/kernels.json`, and the [model page](https://huggingface.co/rmb707/Dio-3.5-Unleashed#how-fast-he-writes) has the settings.

**Corrected on December 24, 2026:** this page used to say 22% and 25%. In that test the two engines had written different texts, and the draft model guessed better in ours. For each pass of the big model, our engine was 4% faster in one text and 5% slower in the other.

## Honest limits

- Every score is one run. Four more contest problems out of 60 is not proof of a gain (p = 0.29).
- The contest run stopped at 25 tests a problem. We then ran all 2,430. One problem fell for both models because it needs more than 6 seconds. The receipts show the full result.
- 40 HumanEval and 160 MBPP problems were in the bank the practice drew from, so we report neither.
- Some tries in practice were checked by reading the code, not by running it: Godot, Roblox, Blender and most shaders. Our logs do not say whether the Rust compiler was there.

## Thanks

Muse Glimmer 1.5 by Meta, GSQ-RCO by ISTA's DASLab, the uncensored adapter by AtomicChat, Magnitude for the base he was trained on, and llama.cpp.
