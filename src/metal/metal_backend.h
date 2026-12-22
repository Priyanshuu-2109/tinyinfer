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

}  // namespace tinyinfer
