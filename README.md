# tinyinfer

**A from-scratch C++17/Metal inference engine for Qwen2.5-0.5B on Apple Silicon: 192 tokens/s at INT4 on a base M4
(47% of the chip's peak memory bandwidth, 78% of llama.cpp's speed), with output verified token for token against
HuggingFace.**

No ML framework and no BLAS: the safetensors loader, tokenizer, KV cache, quantizer, CPU kernels and GPU kernels are all in
this repository.

![Chat in the terminal, at real speed](docs/figures/demo.gif)

## Results

Apple M4 (10-core GPU, 16 GB), after a 512-token prompt, 128 tokens generated, median of 10 runs.

<!-- table:results -->
| Engine and weights | Decode (tok/s) | Prefill (tok/s) | Peak bandwidth used | Perplexity | Weights (MB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| tinyinfer, Metal, BF16 | 75 | 2072 | 63% | 13.95 | 988 |
| tinyinfer, Metal, INT8 | 133 | 2124 | 60% | 13.95 | 525 |
| tinyinfer, Metal, INT4 | 192 | 2119 | 47% | 16.77 | 278 |
| llama.cpp, Metal, BF16 | 92 | 3788 |  | 13.95 | 988 |
| llama.cpp, Metal, INT8 | 156 | 4015 |  | 13.95 | 525 |
| llama.cpp, Metal, INT4 | 245 | 4056 |  | 16.77 | 278 |
| tinyinfer, CPU, BF16 | 92 | 202 | 77% | 13.95 | 988 |
| tinyinfer, CPU, INT8 | 105 | 196 | 47% | 13.95 | 525 |
| tinyinfer, CPU, INT4 | 100 | 200 | 24% | 16.77 | 278 |
<!-- end table -->

*Peak bandwidth used* = bytes of weights and KV cache read per token × tokens/s ÷ 120 GB/s
([Apple's figure](https://support.apple.com/en-us/121552) for this chip). llama.cpp's cache format differs, so it is not
given there. Perplexity is on the WikiText-2 test set; lower is better.

- **INT8 costs nothing measurable** in perplexity or in accuracy on 1,000 ARC-Easy questions. INT4 raises perplexity by 20%.
- **With BF16 weights, the CPU backend decodes faster than the GPU backend.** The GPU only wins once weights are quantized.
- **Long prompts are the weak spot.** Prompt processing runs at about half of llama.cpp's speed at 512 tokens and a quarter at 2,048;
  INT4 decode falls from 78% of its speed to 62%.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/roofline-dark.png">
  <img src="docs/figures/roofline-light.png" alt="Decode speed of each format against the memory-bandwidth ceiling">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/context-dark.png">
  <img src="docs/figures/context-light.png" alt="Decode speed against context length for three engines">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/speed_quality-dark.png">
  <img src="docs/figures/speed_quality-light.png" alt="Perplexity against decode speed for each format and engine">
</picture>

## Research finding: where INT4 hurts

INT4 costs quality, but not evenly. Quantizing each of the 169 weight matrices alone showed that the **24 value projections,
0.6% of the weights, cause 21% of the loss**. Keeping just those in INT8 recovers 20% of the loss for 1.4 MB, and a ranking by
measured loss per byte recovers 39% for 8.6 MB and 2.5% of the speed. Protecting the first and last layers, a common rule, recovers 14% for 15 MB.
Cheap signals such as rounding error did not predict the sensitive tensors, and accuracy on ARC-Easy did not improve measurably.
[Full study](docs/research.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/pareto-dark.png">
  <img src="docs/figures/pareto-light.png" alt="Perplexity against size and speed for each mixed-precision policy">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/heatmap-dark.png">
  <img src="docs/figures/heatmap-light.png" alt="Loss increase per tensor when only that tensor is INT4" width="480">
</picture>

## How it works

<img src="docs/figures/architecture.svg" alt="Architecture: tokenizer, backend interface, three backends, sampler">

**Decode is limited by memory, not arithmetic.** Each new token reads every weight once, so tokens/s cannot exceed bandwidth ÷
model size: about 120 for BF16 on this chip, and over 400 for INT4. That makes quantization a speed technique, and the share of the
bandwidth reached the right way to judge an engine.

**Quantization.** Each block of 32 weights stores one FP16 scale and 32 small integers. The kernels multiply the integers directly
and apply the scale once per block, so full-size weights never exist in memory. [Formats and quality](docs/quantization.md)

**The GEMV kernel**, through which all weights pass. Four GPU threads share each matrix row, since this model's rows are 28 or 152
blocks long: multiples of 4, but not of the 32 threads in a SIMD group. [Kernels and optimisation log](docs/kernels.md)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/timeline-dark.png">
  <img src="docs/figures/timeline-light.png" alt="Speed after each optimisation step">
</picture>

## Correctness

- Every layer's output matches HuggingFace (FP32, same weights) by relative error and cosine similarity at every position.
- 64 greedily generated tokens are identical on four prompts, on the CPU and on the GPU.
- Over WikiText-2, no window's mean loss differs from HuggingFace by more than 3.1e-6, and all 1,000 ARC-Easy answers are the same.
- The tokenizer matches HuggingFace on 5,667 strings.
- Eight bugs were planted to test the tests: six were caught, and the other two were shown not to matter.

## Hardest bugs

- **The reference failed its own test.** The planned error limit was smaller than HuggingFace's own rounding error.
- **Two strings out of 5,667** were tokenized differently, because of a Unicode version mismatch.
- **Tests that never ran**, noticed only because the test count had not changed.
- **Optimisations that were not**: kernel fusion, a standard trick, made decode 2% slower.

[The full stories](docs/bugs.md)

## Limitations

- One user and one sequence at a time; no batching.
- Apple Silicon only, and only tested on a base M4.
- Only the Qwen2 architecture; only Qwen2.5-0.5B-Instruct has been tested.
- Slower than llama.cpp: 78–86% of its decode speed and 52–55% of its prompt speed at 512 tokens, less at 2,048. Known differences: FP32
  activations and KV cache here, and nine dependent GPU stages per layer, each of which has to fill and drain the GPU.
- The CI workflow runs the tests that need no model weights; tests against HuggingFace need the download and run locally.

## Reproduce

Needs macOS on Apple Silicon, the Xcode command line tools and [uv](https://docs.astral.sh/uv/).

```bash
uv sync --project tools && export PATH="$PWD/tools/.venv/bin:$PATH"
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --local-dir models/Qwen2.5-0.5B-Instruct             # model weights, about 1 GB
cmake -B build -G Ninja && cmake --build build
./build/tinyinfer chat --precision q4

python tools/reference/dump.py && python tools/reference/dump_tokenizer.py
ctest --test-dir build --output-on-failure -j 4          # tests, including those against HuggingFace

tools/bench/setup_llama_cpp.sh                           # llama.cpp at the recorded commit
python tools/bench/run.py                                # speed; also timeline.py, experiments.py
python tools/eval/download.py && python tools/eval/quality.py && python tools/eval/hf_reference.py
python tools/plots/plots.py && python tools/report/tables.py   # every figure and table
```

The study's commands are in [research.md](docs/research.md). Raw measurements are in [results/](results).

## Documents

[The whole project explained](docs/GUIDE.md) · [Report](docs/REPORT.md) ([PDF](docs/REPORT.pdf)) · [Summary](docs/SUMMARY.md) ·
[Model](docs/model.md) · [Design](docs/design.md) · [Quantization](docs/quantization.md) · [Kernels](docs/kernels.md) ·
[Research](docs/research.md) · [Bugs](docs/bugs.md) · [Interview notes](docs/interview-notes.md)

## Acknowledgements

- [llama.cpp](https://github.com/ggml-org/llama.cpp): the signed scale of the INT4 format, the perplexity scheme, and the benchmark to
  measure against.
- [MLX](https://github.com/ml-explore/mlx): the single-pass softmax in the attention kernel.
- Papers: RoPE (Su et al.), GQA (Ainslie et al.), SwiGLU (Shazeer), Roofline (Williams et al.), LLM.int8() (Dettmers et al.), GPTQ
  (Frantar et al.), AWQ (Lin et al.), HAWQ (Dong et al.).

Code: [MIT](LICENSE). The Qwen2.5-0.5B-Instruct weights are not included; they are published by Alibaba Cloud under Apache 2.0.
