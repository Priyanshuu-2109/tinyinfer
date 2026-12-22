#pragma once

#include <map>
#include <memory>
#include <string>

#include "model/model_file.h"
#include "runtime/backend.h"

namespace tinyinfer {

// Runs the model on the GPU. Weights are used in place, wherever ModelFile put them.
std::unique_ptr<Backend> make_metal_backend(std::shared_ptr<const ModelFile> file,
                                            const BackendOptions& options);

// GPU seconds spent in each kernel for one forward pass of `tokens` new tokens after `context`
// cached ones. Every kernel runs alone in its own command buffer, so the total is higher than in
// normal use.
std::map<std::string, double> profile_metal(std::shared_ptr<const ModelFile> file, int64_t context,
                                            int64_t tokens, int64_t repeats);

// The best rate, in bytes per second, at which the GPU can read 1 GB of memory: a practical ceiling
// for decode, below the chip's theoretical one.
double metal_read_bandwidth(std::shared_ptr<const ModelFile> file);

}  // namespace tinyinfer
