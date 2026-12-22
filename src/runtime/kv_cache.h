#pragma once

#include <cstdint>
#include <vector>

#include "model/config.h"

namespace tinyinfer {

// Keys (after RoPE) and values of every past position, allocated once for a fixed capacity.
// Layout [layer][kv head][position][head_dim]: attention scans one head over consecutive positions,
// so those are contiguous in memory.
class KVCache {
  public:
    KVCache(const ModelConfig& c, int64_t capacity)
        : heads_(c.num_kv_heads),
          dim_(c.head_dim()),
          capacity_(capacity),
          keys_(c.num_layers * heads_ * capacity * dim_),
          values_(keys_.size()) {}

    int64_t length() const { return length_; }
    int64_t capacity() const { return capacity_; }
    // Sets the number of valid positions. Shrinking forgets the later ones; no memory is touched.
    void set_length(int64_t n) { length_ = n; }

    float* key(int64_t layer, int64_t head, int64_t pos) { return &keys_[at(layer, head, pos)]; }
    float* value(int64_t layer, int64_t head, int64_t pos) {
        return &values_[at(layer, head, pos)];
    }

  private:
    int64_t at(int64_t layer, int64_t head, int64_t pos) const {
        return ((layer * heads_ + head) * capacity_ + pos) * dim_;
    }
    int64_t heads_, dim_, capacity_;
    int64_t length_ = 0;
    std::vector<float> keys_, values_;
};

}  // namespace tinyinfer
