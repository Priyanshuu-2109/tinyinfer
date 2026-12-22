# tinyinfer

A from-scratch LLM inference engine for Qwen2.5-0.5B-Instruct on Apple Silicon, in C++17 and Metal.

**Status:** Phase 1 of 8. The engine can load and check the model, but cannot run it yet. See
[docs/model.md](docs/model.md) for the architecture.

## Build and test

Needs Apple's command line tools and [uv](https://docs.astral.sh/uv/), which installs CMake, Ninja and
the Python packages into `tools/.venv`.

```sh
uv sync --project tools
export PATH="$PWD/tools/.venv/bin:$PATH"

# Model weights, about 1 GB
hf download Qwen/Qwen2.5-0.5B-Instruct --revision 7ae557604adf67be50417f59c2c2f167def9a775 \
    --local-dir models/Qwen2.5-0.5B-Instruct

# HuggingFace FP32 reference activations and logits
python tools/reference/dump.py

cmake -S . -B build -G Ninja
cmake --build build
ctest --test-dir build --output-on-failure

./build/tinyinfer info models/Qwen2.5-0.5B-Instruct
```

Tests that need the weights or the reference dump are skipped when those files are missing. For a
sanitizer build, add `-DCMAKE_BUILD_TYPE=Debug -DTINYINFER_SANITIZE=ON`.

The model is distributed by Qwen under Apache-2.0 and is not included here.
