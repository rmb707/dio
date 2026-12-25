# Dio 3.5 Unleashed

<img src="dio.jpg" alt="Dio, a steel king with a gold crown, gold teeth and a gold chain, laughing" width="380">

Training code, custom `llama.cpp` CUDA kernels, and raw benchmark receipts for **[Dio 3.5 Unleashed](https://huggingface.co/rmb707/Dio-3.5-Unleashed)** — a 30B model for game development that runs on a single 12 GB graphics card.

- **Weights:** [huggingface.co/rmb707/Dio-3.5-Unleashed](https://huggingface.co/rmb707/Dio-3.5-Unleashed)
- **Web:** [norfbay.ai/dio](https://norfbay.ai/dio) · [Full benchmark results](https://norfbay.ai/results/dio) · [How he was made](https://norfbay.ai/results/making)

## Benchmark results

Every benchmark ran once on one RTX 3080 Ti (12 GB). **Before** is the exact same quantized base model (`GSQ-RCO IQ2_XS`) with identical settings and without our training. Raw per-problem outputs are in [`receipts/`](receipts/).

| Benchmark | Dio 3.5 | Before | Change |
|---|---:|---:|---:|
| **MATH-500** (Levels 4–5, 60 problems) | **59 / 60** (78,738 tok) | 59 / 60 (106,524 tok) | **-26.1% tokens** |
| **LiveCodeBench 2025** (60 problems) | **52 / 60** (145,236 tok) | 48 / 60 (169,026 tok) | **+4 solved, -14.1% tok** |
| — Easy (20 problems) | 20 / 20 | 20 / 20 | Same |
| — Medium (20 problems) | 17 / 20 | 18 / 20 | -1 |
| — Hard (20 problems) | **15 / 20** | 10 / 20 | **+5 solved** |
| **Game dev tasks** (12 tasks, all checks) | 10 / 12 (96.7% avg) | 10 / 12 (96.9% avg) | Same |

- **MATH-500:** 26.1% fewer tokens overall (18% fewer excluding the single longest problem). Strict string comparison accepts 51 of 60 from both; manual inspection of the other 9 confirmed 8 equivalent answers on both.
- **LiveCodeBench 2025:** +4 solved in a single run is not statistical proof on its own (exact McNemar test, `p = 0.29`).

## Long-context needle recall (12 GB GPU)

Three synthetic facts planted near the start, middle, and end of long prompts on one RTX 3080 Ti (`receipts/context/`):

| Prompt length | Context window | Needles found | Prefill speed | Prefill time | Decode speed | Draft model |
|---:|---:|---:|---:|---:|---:|---|
| 92,337 tok | 96K | **3 / 3** | 1,036.5 tok/s | 1m 29s | 121.4 tok/s | On |
| 242,697 tok | 256K | **3 / 3** | 822.2 tok/s | 4m 55s | 20.9 tok/s | Off |
| 378,537 tok | 384K | **3 / 3** | 685.7 tok/s | 9m 12s | 16.1 tok/s | Off |

At 378,537 tokens, free VRAM stayed at 1,125 MiB minimum.

## GPU footprint

| Component | On 12 GB GPU | Notes |
|---|---:|---|
| Base model (`GSQ-RCO IQ2_XS`, ~2.5 bpw) | 8.30 GB | Down from 53.02 GB full BF16; embeddings stay in system RAM |
| Dio 3.5 LoRA (`r=16`, `Q8_0`) | 0.15 GB | 148 MB file |
| Optional DFlash draft model (`Q3_K_S`) | 1.21 GB | Squeezed from 1,884 MB to 1,205 MB |

## The kernels

`engine/llama-cpp-rtx30.patch` adds six CUDA kernels for 1- to 3-bit weights in small batches (the workload produced by speculative decoding) targeting NVIDIA RTX 30-series GPUs (`sm_86`). The patch applies to `llama.cpp` `1e448e4` and `b13707`. [GitHub Actions builds it](https://github.com/rmb707/dio/actions/workflows/engine.yml) for Windows and Linux with CUDA 13.5, with and without our kernels. We run it on Windows; the Linux build compiles cleanly, though we have not yet benchmarked it on a Linux GPU.

```bash
git clone https://github.com/ggml-org/llama.cpp && cd llama.cpp && git checkout 1e448e4
git apply ../engine/llama-cpp-rtx30.patch
cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 && cmake --build build --config Release
```

Median decode speed on one RTX 3080 Ti (December 24, 2026), both binaries built from the same workflow:

| Workload | Stock `llama.cpp` | Our kernels | Kernel gain | Total vs stock alone | Runs |
|---|---:|---:|---:|---:|---:|
| Short question | 42.2 tok/s | **45.5 tok/s** | **+7.8%** | +7.8% | 6 |
| After 7,000 tokens of code | 39.6 tok/s | **41.4 tok/s** | **+4.5%** | +4.5% | 6 |
| Short question + draft model (`p-min 0.5`) | 43.6 tok/s | **49.5 tok/s** | **+13.3%** | **+17.2%** | 3 |
| After 7,000 tokens + draft model (`p-min 0.5`) | 48.2 tok/s | **56.6 tok/s** | **+17.5%** | **+42.8%** | 3 |

The first two rows are the cleanest comparison: six alternating runs each. With the draft model there are three runs each, output text varies across runs, and draft acceptance varies with it, so part of that margin is variance. Raw runs are in [`receipts/speed/kernels.json`](receipts/speed/kernels.json), and the [Hugging Face model card](https://huggingface.co/rmb707/Dio-3.5-Unleashed#how-fast-he-writes) lists the exact flags.

**Corrected on December 24, 2026:** this page previously reported +22% and +25% for the kernels alone. That test compared two different generated texts with higher draft acceptance on ours; per forward pass of the 30B model, our build was +4% on one text and -5% on the other.

## How Dio 3.5 was made

1. **Measure quantization error.** `training/unsqueeze_base.py` dequantizes a 2-bit GGUF back into trainable weights. In the most compressed layers, relative error reached 33–39% of weight magnitude, and KL divergence to the full model was 7× larger on 3D/game tasks than on general text.
2. **Repair it.** `training/train.py` (stage 1): distills next-token probabilities from the full model into the quantized copy, cutting held-out KL divergence by 25% (`0.0719 → 0.0539`).
3. **Practice with verification.** `training/train.py` (stage 2): 20 steps × 8 rollouts (`160` tries). `training/verify_sandbox.py` checks every attempt: 3D scenes rendered in headless Chrome, Python against unit tests, shaders and Godot/Roblox/Blender scripts against rules, Rust with `rustc` where present, math against ground truth. The full model reads the exact error and teaches token by token (SDPO), with length penalties for rambling (DAPO).
4. **Extract and transfer only the skill.** `training/keep_the_skill.py`: when a stronger quantized base arrived (`GSQ-RCO`), we subtracted the pre-practice adapter from the post-practice adapter. The delta is 5.9% of the adapter's norm; the top 15–16 singular directions per matrix (312 sites) retain 85.4% of it. AtomicChat's uncensored adapter takes the 16th slot where present.
5. **Tune the engine.** `engine/llama-cpp-rtx30.patch`: six custom `sm_86` CUDA kernels for small-batch 1–3-bit decode.

In the scripts, `v3` refers to Dio before step 4 and `3.5` to Dio after it.

## The files

| Folder | Contents |
|---|---|
| `training/` | `build_corpus.py`, `build_tasks.py`, `unsqueeze_base.py`, `train.py`, `export_adapter.py`, `keep_the_skill.py`, `name_the_file.py`, `verify_sandbox.py` |
| `engine/` | `llama-cpp-rtx30.patch` for `llama.cpp` |
| `benchmarks/` | Scripts for long-context needle recall, LiveCodeBench, and LoRA speed overhead |
| `receipts/` | Full per-problem outputs (`math/`, `contests/`, `games/`, `context/`, `speed/`, `training/`). `before` is the same quantized base without our training. |

The training corpus itself is not published, so the first two scripts document the pipeline without running standalone. `keep_the_skill.py` is reproducible: given the same three input adapters, it reproduces the released adapter within 8-bit rounding (`0.04%`).

## Honest limits

- Every score is a single run. Four more contest problems out of 60 is not proof (`p = 0.29`).
- The initial contest pass capped at 25 tests/problem; we then ran all 2,430 tests. One problem timed out (>6 s) for both models; `receipts/contests/` has the full run.
- 40 HumanEval and 160 MBPP problems appeared in the practice bank, so we report neither.
- Godot, Roblox, Blender, and most shader rollouts during practice were checked by static rules rather than launching those engines. Our logs do not record whether `rustc` was installed during practice.

## Thanks

[Muse Glimmer 1.5](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B) by Meta, [GSQ-RCO](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF) by ISTA's DASLab, the [uncensored adapter](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF) by AtomicChat, Magnitude for the training base, and [llama.cpp](https://github.com/ggml-org/llama.cpp).
