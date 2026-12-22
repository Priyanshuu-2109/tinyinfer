#!/bin/sh
# Build llama.cpp at a fixed commit and convert the same weights to its closest formats:
# BF16, Q8_0 (our Q8) and Q4_0 (our Q4). Run from the repository root.
set -e
COMMIT=477ff0439944ac7c00b34d00c68ec1789b9634e6
DIR=third_party/llama.cpp
MODEL=models/Qwen2.5-0.5B-Instruct
if [ ! -d $DIR ]; then
    git init -q $DIR
    git -C $DIR fetch -q --depth 1 https://github.com/ggml-org/llama.cpp $COMMIT
    git -C $DIR checkout -q FETCH_HEAD
fi
cmake -S $DIR -B $DIR/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DLLAMA_BUILD_TESTS=OFF \
    -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build $DIR/build -j 4 --target llama-bench llama-quantize llama-perplexity
python $DIR/convert_hf_to_gguf.py $MODEL --outtype bf16 --outfile $MODEL/llama-bf16.gguf
# --pure and the explicit types keep every matrix, including the embedding, in the named format.
$DIR/build/bin/llama-quantize --pure --token-embedding-type q8_0 $MODEL/llama-bf16.gguf $MODEL/llama-q8.gguf Q8_0
$DIR/build/bin/llama-quantize --pure --token-embedding-type q4_0 $MODEL/llama-bf16.gguf $MODEL/llama-q4.gguf Q4_0
